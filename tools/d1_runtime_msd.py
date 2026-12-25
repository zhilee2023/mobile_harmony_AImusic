"""Generate synthetic 9050 runtime byte-LUT controls and MatMulInteger test."""
import numpy as np
import onnx
from onnx import helper as h, TensorProto as T, numpy_helper as nh

rng = np.random.default_rng(42)
x = rng.integers(-128,128,(1,1024,1),dtype=np.int32)
codes = np.arange(256)
table = np.stack([codes % 16, codes // 16], axis=1) - 8
for i in range(2):
    packed = np.random.default_rng(42+i).integers(0,256,(128,512),dtype=np.uint8)
    packed.tofile(f"msbyte{i}.in")
    ref = table[packed].reshape(128,1024) @ x.ravel()
    (ref/32768).astype("f4").tofile(f"ms{i}.ref")
for name in ["msdirect","mssplit","msinteger"]:
    integer = name=="msinteger"
    init = [nh.from_array(np.array([1,128,1024],np.int64),"shape"),
            nh.from_array(table.astype("i1") if integer else (table/256).astype("f4"),"lut")]
    nodes = [
        h.make_node("Cast",["packed"],["floats"],to=T.FLOAT16),
        h.make_node("Cast",["floats"],["indices"],to=T.INT32),
        h.make_node("Gather",["lut","indices"],["pairs"],axis=0),
        h.make_node("Reshape",["pairs","shape"],["weight"])]
    if integer:
        init.extend([nh.from_array(x.astype("i1"),"x"),nh.from_array(np.array(1/32768,"f4"),"s")])
        nodes.extend([h.make_node("MatMulInteger",["weight","x"],["acc"]),
                      h.make_node("Cast",["acc"],["f"],to=T.FLOAT),
                      h.make_node("Mul",["f","s"],["y"])])
    elif name=="msdirect":
        init.append(nh.from_array((x/128).astype("f4"),"x"))
        nodes.append(h.make_node("MatMul",["weight","x"],["y"]))
    else:
        for key,value in [("hi",(x>>4)*16),("lo",(x&15)-8),("bias",np.full_like(x,8))]:
            init.append(nh.from_array((value/128).astype("f4"),key))
            nodes.append(h.make_node("MatMul",["weight",key],[key+"out"]))
        nodes.extend([h.make_node("Add",["hiout","loout"],["sum"]),
                      h.make_node("Add",["sum","biasout"],["y"])])
    graph=h.make_graph(nodes,name,[h.make_tensor_value_info("packed",T.UINT8,[128,512])],
                       [h.make_tensor_value_info("y",T.FLOAT,[1,128,1])],init)
    model=h.make_model(graph,opset_imports=[h.make_opsetid("",13)],ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model,name+".onnx")
