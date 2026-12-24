"""Paired synthetic CANN probe for the two D1 shared-input projection rewrites."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

from benchmark_kirin_cann import sha, write


def generate(root):
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    cases = []
    for name, widths in [('qkv', [2048,1024,1024]), ('gateup', [3072,3072])]:
        x = rng.standard_normal((1,1024,1,1),dtype=np.float32)
        w = rng.standard_normal((sum(widths),1024),dtype=np.float32)/32
        parts = np.split(w,np.cumsum(widths)[:-1])
        values = [p @ x.ravel() for p in parts]
        ref = np.concatenate(values) if name=='qkv' else values[0]/(1+np.exp(-values[0]))*values[1]
        for fused in (False,True):
            case = name + ('-joined' if fused else '-separate')
            nodes, params = [], []
            for i,p in enumerate([w] if fused else parts):
                params.append(numpy_helper.from_array(p[:,:,None,None],f'w{i}'))
                nodes.append(helper.make_node('Conv',['x',f'w{i}'],['packed' if fused else f'p{i}'],kernel_shape=[1,1]))
            outputs = [f'p{i}' for i in range(len(parts))]
            if fused:
                start = 0
                for i,width in enumerate(widths):
                    inputs = ['packed']
                    for key,v in [('start',start),('end',start+width),('axis',1)]:
                        inputs.append(f'{key}{i}')
                        params.append(numpy_helper.from_array(np.array([v],np.int64),inputs[-1]))
                    nodes.append(helper.make_node('Slice',inputs,[outputs[i]]))
                    start += width
            if name=='qkv':
                nodes.append(helper.make_node('Concat',outputs,['y'],axis=1))
            else:
                nodes.extend([helper.make_node('Sigmoid',['p0'],['s']),
                              helper.make_node('Mul',['p0','s'],['gate']),
                              helper.make_node('Mul',['gate','p1'],['y'])])
            def desc(key,n):
                return helper.make_tensor_value_info(key,TensorProto.FLOAT,[1,n,1,1])
            graph=helper.make_graph(nodes,case,[desc('x',1024)],[desc('y',ref.size)],params)
            model=helper.make_model(graph,opset_imports=[helper.make_opsetid('',13)],ir_version=8)
            onnx.checker.check_model(model)
            onnx.save(model,root/(case+'.onnx'))
            x.tofile(root/(case+'-input.f32'))
            ref.tofile(root/(case+'-reference.f32'))
            cases.append(dict(id=case,inputShape=list(x.shape),outputShape=[1,ref.size,1,1],
                              sha256={f.name:sha(f) for f in root.glob(case+'*')}))
    write(root/'fixtures.json',dict(scope='Synthetic M1 QKV concat and SwiGLU; no attention or KV',cases=cases))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    generate(parser.parse_args().root)
