"""Prepare bounded fused-op import probes and checked decomposed controls.

The named RmsNorm/Rope nodes are import experiments, not claims that the ONNX
parser has those schemas. Device execution and numerical checks are required.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


def prepare(directory, channels=1024, positions=17):
    if channels not in (128, 1024) or not 1 <= positions <= 513:
        raise ValueError('Supported widths are 128/1024, positions 1..513')
    directory.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    cases = []
    for kind in ('rms', 'rope'):
        width = channels if kind == 'rms' else 128
        # Match the deployed Conv interface. The custom RMS candidate explicitly
        # transposes to last-channel ND and back, while the checked control uses
        # the known-supported NCHW channel reduction.
        shape = [1, width, 1, positions] if kind == 'rms' else [1,16,positions,width]
        value = rng.normal(0, 0.3, shape).astype('f4')
        params = []
        def c(name, array):
            params.append(numpy_helper.from_array(np.asarray(array), name))
            return name
        if kind == 'rms':
            gamma = rng.uniform(0.5, 1.5, width).astype('f4')
            ref = value / np.sqrt((value*value).mean(1, keepdims=True)+1e-6)*gamma.reshape(1,width,1,1)
            c('gamma', gamma)
            nodes = [
                helper.make_node('Transpose',['inputs'],['last_channel'],perm=[0,2,3,1]),
                helper.make_node('RmsNorm',['last_channel','gamma'],['normalized_last'],name='fusion',epsilon=1e-6),
                helper.make_node('Transpose',['normalized_last'],['outputs'],perm=[0,3,1,2]),
            ]
            control = [
                helper.make_node('Mul', ['inputs','inputs'], ['square']),
                helper.make_node('ReduceMean', ['square'], ['mean'], axes=[1],keepdims=1),
                helper.make_node('Add', ['mean',c('epsilon', np.array(1e-6,dtype='f4'))], ['variance']),
                helper.make_node('Sqrt', ['variance'], ['std']),
                helper.make_node('Div', ['inputs','std'], ['normalized']),
                helper.make_node('Mul', ['normalized',c('gamma_nchw',gamma.reshape(1,width,1,1))], ['outputs']),
            ]
        else:
            phase = np.arange(positions,dtype='f4')[:,None]*10000.0**(-np.arange(0,128,2,dtype='f4')/128)
            phase = np.tile(phase,(1,2))[None,None]
            sine, cosine = np.sin(phase), np.cos(phase)
            ref = value*cosine+np.concatenate([-value[...,64:],value[...,:64]],axis=-1)*sine
            c('sine',sine);c('cosine',cosine)
            nodes = [helper.make_node('Rope', ['inputs','sine','cosine'], ['outputs'], name='fusion')]
            control = [
                helper.make_node('Split',['inputs'],['left','right'],axis=3,split=[64,64]),
                helper.make_node('Neg',['right'],['negative']),
                helper.make_node('Concat',['negative','left'],['rotated'],axis=3),
                helper.make_node('Mul',['inputs','cosine'],['direct']),
                helper.make_node('Mul',['rotated','sine'],['mixed']),
                helper.make_node('Add',['direct','mixed'],['outputs']),
            ]
        value.tofile(directory/f'{kind}-input.f32')
        ref.astype('f4').tofile(directory/f'{kind}-reference.f32')
        for fused, operations in [(True,nodes),(False,control)]:
            name = kind+('-fused' if fused else '-control')
            model = helper.make_model(helper.make_graph(operations, name,
                [helper.make_tensor_value_info('inputs',TensorProto.FLOAT,shape)],
                [helper.make_tensor_value_info('outputs',TensorProto.FLOAT,shape)],params),
                opset_imports=[helper.make_opsetid('',11)],ir_version=7)
            # Unknown standard-domain fused names intentionally exercise import.
            # Checked controls independently validate all fixture semantics.
            if not fused:
                onnx.checker.check_model(model)
                options = ort.SessionOptions(); options.intra_op_num_threads=2
                session = ort.InferenceSession(model.SerializeToString(),options,providers=['CPUExecutionProvider'])
                actual = session.run(None,{'inputs':value})[0]
                if not np.allclose(actual,ref,rtol=1e-5,atol=1e-5):
                    raise ValueError('Control semantic check failed '+name)
            path = directory/f'{name}.onnx'
            onnx.save(model,path)
            cases.append(dict(id=name,model=name+'.om',input=f'{kind}-input.f32',
                reference=f'{kind}-reference.f32',inputShape=shape,outputShape=shape,
                placement='model',fusedImportExperiment=fused,
                onnxSha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (directory/'manifest.json').write_text(json.dumps(dict(
        scope='Seed42 RMSNorm/RoPE fused-import experiments and checked semantic controls; not music generation',
        cases=cases),indent=2)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--channels',type=int,default=1024)
    parser.add_argument('--positions',type=int,default=17)
    args=parser.parse_args()
    prepare(args.directory,args.channels,args.positions)


if __name__=='__main__':
    main()
