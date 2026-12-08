"""Create the fixed-shape AddCustom migration smoke fixture (not a general kernel test)."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    shape = [1, 1024]
    rng = np.random.default_rng(42)
    x = rng.normal(size=shape).astype('<f4')
    y = rng.normal(size=shape).astype('<f2')
    reference = (x.astype('<f2') + y).astype('<f4')
    graph = helper.make_graph([
        helper.make_node('Cast', ['x'], ['xh'], to=TensorProto.FLOAT16),
        helper.make_node('AddCustom', ['xh', 'y'], ['zh'], bias=0),
        helper.make_node('Cast', ['zh'], ['z'], to=TensorProto.FLOAT),
    ], 'add-reg-9050',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info('z', TensorProto.FLOAT, shape)],
        [numpy_helper.from_array(y, 'y')], value_info=[
            helper.make_tensor_value_info(n, TensorProto.FLOAT16, shape) for n in ['xh', 'zh']])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 11)])
    model.ir_version = 7
    # AddCustom has no standard ONNX schema; its vendor package is required.
    onnx.save(model, args.output/'add.onnx')
    x.tofile(args.output/'input.f32')
    reference.tofile(args.output/'reference.f32')
    manifest = dict(scope='Custom Add register-vector smoke; fixed shape and bias=0; FP16 arithmetic',
        format='omc', cases=[dict(id='add-reg-9050', model='model.omc', input='input.f32',
        reference='reference.f32', inputShape=shape, outputShape=shape, placement='model')])
    manifest['sourceOnnxSha256'] = hashlib.sha256((args.output/'add.onnx').read_bytes()).hexdigest()
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(output=str(args.output), shape=shape, seed=42)))


if __name__ == '__main__':
    main()
