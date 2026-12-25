"""Synthetic DOPT LM 9050 LUT reproducer. Use a fresh private working directory.
Compile each ONNX with --compress_conf=<name>_v2 and verify matched inputs.
The ONNX alone contains lookup indices, not floating-point model weights.
"""
import json, torch, onnx
import dopt_lm.do_opt as m
for name,group,tokens,width in [("lut16a",64,1,3072),("lut128b",128,1,3072),("lutmini1",64,1,128),("lutmini16",64,16,128),("two512",512,1,128),("group1k",1024,1,128)]:
    m.set_npu_lut_dtype("v510",4,"INT8")

    torch.manual_seed(42)

    def make():
        return torch.nn.Sequential(torch.nn.Linear(1024,width,bias=False)).eval()
    t=make()
    cfg=name+".json"
    m.generate_config_file(t,cfg)
    c=json.load(open(cfg))
    l=c["layer_strategy"]["0"]
    l.update(quant_strategy="Quant_INT16-4_Group",weight={"group_size":group,"blocksize":group,"unsigned_quant":False},input={"input_algo":"ema_min_max"})
    print(m.parse_layer_config(l))
    with open(cfg,"w") as f: json.dump(c,f)
    t=m.optimize_model(t,cfg)
    m.set_quant_state(t,weight_state=True,input_state=True)
    x=torch.randn(1,tokens,1024)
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
        if group: assert q.group_size==group and q.s.numel()==width*1024//group
        assert torch.isfinite(y).all()
        print(name,q.s.shape,q.unsigned_quant,q.offset.min(),q.offset.max())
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
