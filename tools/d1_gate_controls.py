"""Export synthetic matched Gate controls in an empty DOPT working directory."""
import json, torch, onnx
import dopt_lm.do_opt as m
def export():
    torch.manual_seed(42)
    name="fullw8"
    def make():
        return torch.nn.Sequential(torch.nn.Linear(1024,3072,bias=False)).eval()
    t=make()
    import copy
    original=copy.deepcopy(t)
    cfg=name+".json"
    m.generate_config_file(t,cfg)
    c=json.load(open(cfg))
    l=c["layer_strategy"]["0"]
    l.update(quant_strategy="Quant_INT16-8")
    print(m.parse_layer_config(l))
    with open(cfg,"w") as f: json.dump(c,f)
    t=m.optimize_model(t,cfg)
    m.set_quant_state(t,weight_state=True,input_state=True)
    x=torch.randn(1,1,1024)
    with torch.no_grad():
        m.set_calibrate_state(t,True)
        for _ in range(20): t(torch.randn_like(x))
        m.set_calibrate_state(t,False)
        y=t(x)
        a=t[0].quant_op.input_quantizer
        print(type(a),a.s)
        assert a.s.item()>1.01e-5
        assert "Dyn" not in type(a).__name__
        q=t[0].quant_op.weight_quantizer
        print(q.bit)
        assert torch.isfinite(y).all()
        print(q.s.shape)
        x.numpy().tofile("fpcontrol.in")
        original(x).numpy().tofile("fpcontrol.ref")
        torch.onnx.export(original,x,"fpcontrol.onnx",opset_version=13)
        x.numpy().tofile(name+".in")
        y.numpy().tofile(name+".ref")
        m.generate_quant_params(t,"./"+name,platform="9050")
        f=m.optimize_model_for_onnx_export(make(),cfg,t.state_dict(),platform="9050")
        torch.onnx.export(f,x,name+".onnx",opset_version=13)
    graph=onnx.load(name+".onnx")
    for node in graph.graph.node:
        if node.op_type=="MatMul": node.name=node.name.strip("/").rsplit("/",1)[0].replace("/",".")
    onnx.checker.check_model(graph)
    onnx.save(graph,name+".onnx")

if __name__ == "__main__":
    export()
