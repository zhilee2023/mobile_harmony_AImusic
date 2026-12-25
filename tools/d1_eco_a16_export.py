"""Run after d1_gate_controls.py in a fresh DOPT workspace. Kirin9050 only."""
import json, torch, onnx
import dopt_lm.do_opt as m
for unsigned in (False,True):


    torch.manual_seed(42)
    name="eco16unsigned" if unsigned else "eco16matched"
    def make():
        return torch.nn.Sequential(torch.nn.Linear(1024,3072,bias=False)).eval()
    t=make()
    cfg=name+".json"
    m.generate_config_file(t,cfg)
    c=json.load(open(cfg))
    l=c["layer_strategy"]["0"]
    l.update(quant_strategy="Quant_INT8-4_ECO",input={"bit":16,"input_algo":"ema_min_max"})
    if unsigned: l["weight"]={"unsigned_quant":True}
    print(m.parse_layer_config(l))
    with open(cfg,"w") as f: json.dump(c,f)
    t=m.optimize_model(t,cfg)
    m.set_quant_state(t,weight_state=True,input_state=True)
    import numpy as np
    x=torch.from_numpy(np.fromfile("fullw8.in",np.float32).reshape(1,1,1024))
    with torch.no_grad():
        m.set_calibrate_state(t,True)
        for _ in range(20): t(torch.randn_like(x))
        m.set_calibrate_state(t,False)
        y=t(x)
        a=t[0].quant_op.input_quantizer
        print(type(a),a.s,a.bit,flush=True)
        assert a.bit==16
        assert a.s.item()>1.01e-5
        assert "Dyn" not in type(a).__name__
        q=t[0].quant_op.weight_quantizer
        assert q.bit==4 and q.s.numel()==24576
        assert torch.isfinite(y).all()
        print(q.s.shape)
        x.numpy().tofile(name+".in")
        y.numpy().tofile(name+".ref")
        m.generate_quant_params(t,"./"+name,platform="9050")
        f=m.optimize_model_for_onnx_export(make(),cfg,t.state_dict(),platform="9050")
        torch.onnx.export(f,x,name+".onnx",opset_version=13)
    m.process_onnx(name+".onnx")

    graph=onnx.load(name+".onnx",load_external_data=False)
    for n in graph.graph.node:
        if n.op_type=="MatMul":
            assert n.name.startswith("model.0")
            n.name=n.name[len("model."):]
    onnx.save(graph,name+".onnx")
    onnx.checker.check_model(name+".onnx")
