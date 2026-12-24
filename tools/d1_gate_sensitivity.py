"""Local D1 Gate/Up sensitivity on a real 513-position prefix. No device timing."""
import argparse
import json
from pathlib import Path
import numpy as np
from export_kirin_music_lm_decode import LmWeights


def rms(x, eps, gamma):
    return x / np.sqrt(np.mean(x*x, -1, keepdims=True)+eps)*np.asarray(gamma,np.float32)


def gated(z):
    g,u=np.split(z,2,axis=-1)
    return (g/(1+np.exp(-np.clip(g,-80,80))))*u


def compare(x,w):
    # Common grouped signed weight quantization isolates activation effects.
    groups=w.reshape(len(w),-1,128)
    extreme=np.take_along_axis(groups,np.argmax(abs(groups),-1)[...,None],-1)
    scale=extreme/(-8)
    q=np.clip(np.floor(np.divide(groups,scale,out=np.zeros_like(groups),where=scale!=0)+.5),-8,7)
    restored=(q*scale.astype('f2').astype('f4')).reshape(w.shape)
    ref=gated(x@w.T)
    a8=np.maximum(abs(x).max(-1,keepdims=True)/127,1e-12)
    variants={'w4_only':x,'w4a8_dynamic':np.rint(x/a8)*a8,
              's16_scale1024':np.clip(np.rint(x*1024),-32768,32767)/1024}
    result={k:float(np.linalg.norm(gated(v@restored.T)-ref)/np.linalg.norm(ref))
            for k,v in variants.items()}
    for k,v in variants.items():
        if k!="w4_only":
            result["original_"+k]=float(np.linalg.norm(gated(v@w.T)-ref)/np.linalg.norm(ref))
    return result


def run(root):
    model=LmWeights(root/'music-lm-cropped.json',root/'llm-cropped.mnn.weight')
    x=np.fromfile(root/'prefix.f32','<f4').reshape(513,1024)
    freq=np.array(model.params['/rotary/Constant_1_output_0']['float32s'],dtype='f4')
    phase=np.tile(np.arange(len(x),dtype='f4')[:,None]*freq,(1,2))[:,None,:]
    cos,sin=np.cos(phase),np.sin(phase)
    mask=np.triu(np.full((len(x),len(x)),-np.inf,np.float32),1)
    rows=[]
    for layer in range(28):
        scope=f'/layers.{layer}/'
        def weight(name):
            return model.projection(scope+name+'_proj/Linear')[:,:,0,0]
        def norm(name):
            return rms(x,*model.norm(f'/blocks.{layer}/'+name+'_layernorm/Mul_1_output_0'))
        z=norm('input')
        q,k,v=[(z@weight('self_attn/'+key).T).reshape(len(z),-1,128) for key in 'qkv']
        def rope(t,key):
            spec=model.params[scope+'self_attn/FusedRoPE'][key+'_norm']
            t=rms(t,spec['epsilon'],spec['gamma'])
            return (t*cos+np.concatenate((-t[...,64:],t[...,:64]),-1)*sin).transpose(1,0,2)
        scores=rope(q,'q')@rope(k,'k').repeat(2,0).transpose(0,2,1)/np.sqrt(np.float32(128))+mask
        p=np.exp(scores-scores.max(-1,keepdims=True))
        attn=(p/p.sum(-1,keepdims=True))@v.transpose(1,0,2).repeat(2,0)
        x=x+attn.transpose(1,0,2).reshape(len(x),2048)@weight('self_attn/o').T
        a=norm('post_attention')
        w=np.concatenate([weight('mlp/gate'),weight('mlp/up')])
        rows.append(compare(a[-16:],w))
        x=x+gated(a@w.T)@weight('mlp/down').T
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    rows=run(args.root)
    args.out.write_text(json.dumps(rows,indent=2,allow_nan=False))
    for key in rows[0]:
        print(key,np.percentile([r[key] for r in rows],[50,100]))

