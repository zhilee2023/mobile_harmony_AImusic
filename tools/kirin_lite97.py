"""Synthetic Qwen3-0.6B projection probes. No checkpoint or token throughput."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from benchmark_kirin_cann import sha, write


def generate(root, sizes):
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(9050)
    cases = []
    for op, k, n in [('qkv',1024,4096), ('out',2048,1024),
                     ('gateup',1024,6144), ('down',3072,1024)]:
        w = rng.standard_normal((n,k), dtype=np.float32) / np.float32(k**0.5)
        for m in sizes:
            name = f'{op}-m{m}'
            x = rng.standard_normal((m,k), dtype=np.float32)
            y = x @ w.T
            def desc(key, channels):
                return helper.make_tensor_value_info(key, TensorProto.FLOAT, [1,channels,1,m])
            node = helper.make_node('Conv',['x','w'],['y'],kernel_shape=[1,1])
            graph = helper.make_graph([node],name,[desc('x',k)],[desc('y',n)],
                                      [numpy_helper.from_array(w[:,:,None,None],'w')])
            model = helper.make_model(graph,opset_imports=[helper.make_opsetid('',13)],ir_version=8)
            onnx.checker.check_model(model)
            onnx.save(model,root/f'{name}.onnx')
            x.T.tofile(root/f'{name}-input.f32')
            y.T.tofile(root/f'{name}-reference.f32')
            cases.append(dict(id=name,inputShape=[1,k,1,m],outputShape=[1,n,1,m],
                              sha256={f.name:sha(f) for f in root.glob(name+'*') if f.name in
                                      [name+'.onnx',name+'-input.f32',name+'-reference.f32']}))
    write(root/'fixtures.json',dict(scope='Synthetic Qwen3 projections as Conv1x1, FP32 reference',cases=cases))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--m',type=int,nargs='+',default=[1,64])
    args = p.parse_args()
    if min(args.m)<1 or len(set(args.m))!=len(args.m):
        p.error('Use distinct positive M values')
    generate(args.directory,args.m)
