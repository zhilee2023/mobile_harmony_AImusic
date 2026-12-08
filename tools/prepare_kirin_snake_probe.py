"""Generate fixed-shape Snake activation probes for OMG and CANN NNRT."""

import argparse
import copy
import math
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from benchmark_kirin_cann import sha, write

DEFAULT_FOLD_POWER = 7


def snake_nodes(variant, source, target, prefix, fold_power=DEFAULT_FOLD_POWER):
    nodes, constants = [], []

    def constant(name, value):
        name = f"{prefix}_{name}"
        constants.append(numpy_helper.from_array(np.array(value, dtype=np.float32), name))
        return name

    def op(kind, name, *inputs, output=None):
        output = output or f"{prefix}_{name}"
        nodes.append(helper.make_node(kind, inputs, [output], name=output))
        return output

    if variant == "sin":
        sine = op("Sin", "sin", source)
        op("Mul", "square", sine, sine, output=target)
    elif variant == "cos":
        doubled = op("Mul", "double", source, constant("two", 2))
        cosine = op("Cos", "cos", doubled)
        diff = op("Sub", "difference", constant("one", 1), cosine)
        op("Mul", "half", diff, constant("half_value", 0.5), output=target)
    else:
        if variant == "fold":
            negative = op("Mul", "negate", source, constant("minus_one", -1))
            positive_abs = op("Relu", "positive", source)
            negative_abs = op("Relu", "negative", negative)
            reduced = op("Add", "absolute", positive_abs, negative_abs)
            two = constant("two", 2)
            for index, power in enumerate(range(fold_power, -2, -1)):
                # Reflect at a multiple of pi/2, preserving sin² on the bounded interval.
                excess = op("Sub", f"excess{index}", reduced, constant(f"pivot{index}", 2 ** power * math.pi))
                positive = op("Relu", f"positive{index}", excess)
                reflected = op("Mul", f"reflect{index}", positive, two)
                reduced = op("Sub", f"fold{index}", reduced, reflected)
        else:
            scaled = op("Mul", "scale", source, constant("inverse_pi", 1 / math.pi))
            shifted = op("Add", "shift", scaled, constant("half", 0.5))
            cycle = op("Floor", "cycle", shifted)
            offset = op("Mul", "offset", cycle, constant("pi", math.pi))
            reduced = op("Sub", "reduced", source, offset)
        square = op("Mul", "reduced_square", reduced, reduced)
        polynomial = constant("c11", -1 / math.factorial(11))
        for degree in (9, 7, 5, 3, 1):
            product = op("Mul", f"mul{degree}", square, polynomial)
            coefficient = (-1) ** ((degree - 1) // 2) / math.factorial(degree)
            polynomial = op("Add", f"sum{degree}", product, constant(f"c{degree}", coefficient))
        sine = op("Mul", "reduced_sine", reduced, polynomial)
        op("Mul", "square", sine, sine, output=target)
    return nodes, constants


def fixtures(directory, variants):
    directory.mkdir(parents=True)
    rng = np.random.default_rng(58141)
    cases = []
    for shape in ((1, 128, 64), (1, 2048, 64), (1, 2048, 1, 64)):
        activation = rng.uniform(-16, 16, size=shape).astype("<f4")
        reference = activation + np.square(np.sin(activation.astype(np.float64)))
        for variant in variants:
            case_id = f"snake-{variant}-{shape[1]}-r{len(shape)}"
            nodes, constants = snake_nodes(variant, "x", "square", case_id)
            nodes.append(helper.make_node("Add", ["x", "square"], ["y"], name="snake_output"))
            graph = helper.make_graph(
                nodes, case_id,
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)],
                constants,
            )
            model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
            model.ir_version = 7
            onnx.checker.check_model(model)
            model_path = directory / f"{case_id}.onnx"
            input_path = directory / f"{case_id}-input.f32"
            reference_path = directory / f"{case_id}-reference.f32"
            onnx.save(model, model_path)
            activation.tofile(input_path)
            reference.astype("<f4").tofile(reference_path)
            cases.append(dict(
                id=case_id, inputName="x", outputName="y", inputShape=shape, outputShape=shape,
                sha256={path.name: sha(path) for path in (model_path, input_path, reference_path)},
            ))
    write(directory / "fixtures.json", dict(
        scope="Synthetic Snake on [-16,16], alpha=beta=1, FP64 CPU reference.",
        cases=cases,
    ))


def rewrite(source, output, variant, fold_power):
    model = onnx.load(source)
    graph = model.graph
    initializer = {tensor.name: tensor for tensor in graph.initializer}
    parents = {name: node for node in graph.node for name in node.output}
    constant_nodes = {
        name: helper.get_attribute_value(attribute)
        for name, node in parents.items()
        if node.op_type == "Constant" and not node.domain
        for attribute in node.attribute
        if attribute.name == "value"
    }
    types = {
        value.name: value.type.tensor_type.elem_type
        for value in (*graph.input, *graph.value_info, *graph.output)
    }
    consumers = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    outputs = {value.name for value in graph.output}
    replacements, removed = {}, set()
    for node in graph.node:
        if node.op_type != "Pow" or node.domain:
            continue
        parent = parents.get(node.input[0])
        exponent = initializer.get(node.input[1], constant_nodes.get(node.input[1]))
        if parent is None or parent.op_type != "Sin" or parent.domain or exponent is None:
            continue
        data = numpy_helper.to_array(exponent)
        if data.size != 1 or data.item() != 2:
            continue
        sine = parent.output[0]
        sine_dtype = types.get(sine, types.get(parent.input[0], TensorProto.UNDEFINED))
        if sine in outputs or len(consumers[sine]) != 1 or sine_dtype != TensorProto.FLOAT:
            continue
        prefix = f"levo_snake_rewrite_{len(replacements)}"
        replacements[node.output[0]], constants = snake_nodes(
            variant, parent.input[0], node.output[0], prefix, fold_power,
        )
        graph.initializer.extend(constants)
        removed.add(sine)

    if not replacements:
        raise ValueError("No exclusive FP32 Sin -> Pow(2) pattern found")
    nodes = []
    for node in graph.node:
        if node.output and node.output[0] in removed:
            continue
        output_name = node.output[0] if node.output else None
        nodes.extend(replacements.get(output_name, [copy.deepcopy(node)]))
    del graph.node[:]
    graph.node.extend(nodes)
    retained_info = [copy.deepcopy(value) for value in graph.value_info if value.name not in removed]
    del graph.value_info[:]
    graph.value_info.extend(retained_info)
    onnx.checker.check_model(model)
    onnx.save(model, output)
    message = f"Rewrote {len(replacements)} Snake activations"
    if variant == "fold":
        message += f"; valid only if |phase| <= {2 ** (fold_power + 1) * math.pi:.6f}"
    print(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="command", required=True)
    create = operations.add_parser("fixtures")
    create.add_argument("directory", type=Path)
    create.add_argument("--variant", action="append", choices=("sin", "cos", "poly", "fold"))
    replace = operations.add_parser("rewrite")
    replace.add_argument("input", type=Path)
    replace.add_argument("output", type=Path)
    replace.add_argument("--variant", choices=("cos", "poly", "fold"), required=True)
    replace.add_argument("--fold-max-power", type=int, choices=range(2, 8), default=DEFAULT_FOLD_POWER)
    args = parser.parse_args()
    if args.command == "fixtures":
        fixtures(args.directory, args.variant or ("sin", "cos", "poly", "fold"))
    else:
        rewrite(args.input, args.output, args.variant, args.fold_max_power)


if __name__ == "__main__":
    main()
