"""Synthetic Gate only. Run in an empty DOPT LM directory with matching OMG.
Use --framework=5 --platform=kirin9050 --compress_conf=NAME_v2, compare
--target=om and --target=omc with distinct output paths. Never benchmark
the exported ONNX without its quantization parameters.
"""
import argparse
import json, torch, onnx
import dopt_lm.do_opt as m

parser = argparse.ArgumentParser()
parser.add_argument("--variant", choices=("default", "silu", "w8"), default="default")
variant = parser.parse_args().variant
torch.manual_seed(42)
name={"default":"ecoInitGate","silu":"ecoSiluGate","w8":"ecoDyn8Gate"}[variant]
def make():
    layers=[torch.nn.Linear(1024,3072,bias=False)]
    if variant=="silu":
        layers.append(torch.nn.SiLU())
    return torch.nn.Sequential(*layers).eval()
t=make()
cfg=name+".json"
m.generate_config_file(t,cfg)
c=json.load(open(cfg))
l=c["layer_strategy"]["0"]
l.update(quant_strategy="Quant_INT8-4_ECO")
if variant=="w8":
    l["weight"]={"bit":8}
params=m.parse_layer_config(l)
print(params,flush=True)
assert params["input"]["input_algo"]=="dyn_s8" and params["weight"]["group_size"]==128
assert params["weight"]["bit"]==(8 if variant=="w8" else 4)
with open(cfg,"w") as f: json.dump(c,f)
t=m.optimize_model(t,cfg)
m.set_quant_state(t,weight_state=True,input_state=True)
x=torch.randn(1,1,1024)
with torch.no_grad():
    m.set_calibrate_state(t,True)
    t(x)
    m.set_calibrate_state(t,False)
    y=t(x)
    q=t[0].quant_op.weight_quantizer
    print(q.s.shape,flush=True)
    print(q.s.min(),q.s.max(),y.abs().max(),flush=True)
    assert torch.isfinite(y).all() and y.abs().max()>0
    x.numpy().tofile(name+".in")
    y.numpy().tofile(name+".ref")
    m.generate_quant_params(t,"./"+name,platform="9050")
    f=m.optimize_model_for_onnx_export(make(),cfg,t.state_dict(),platform="9050")
    torch.onnx.export(f,x,name+".onnx",opset_version=13)
graph=onnx.load(name+".onnx")
for node in graph.graph.node:
    print(node.domain,node.op_type,node.name,flush=True)
    if node.op_type=="MatMul": node.name=node.name.strip("/").rsplit("/",1)[0].replace("/",".")
onnx.checker.check_model(graph)
onnx.save(graph,name+".onnx")
