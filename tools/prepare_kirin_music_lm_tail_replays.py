"""Reference logits and genuine full-history KV for endpoint Decode comparisons."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from export_kirin_music_lm_decode import HEAD, HIDDEN, LmWeights


def rms(x, eps, weights):
    scale = torch.from_numpy(np.array(weights,dtype='f4',copy=True))
    return x * torch.rsqrt(x.square().mean(-1,keepdim=True)+eps) * scale


def linear(x, weights, name):
    matrix=weights.projection(name)[:,:,0,0]
    return F.linear(x,torch.from_numpy(matrix))


def rotated(x, params, cos, sin):
    x = rms(x,params['epsilon'],params['gamma'])
    left,right = x.chunk(2,dim=-1)
    return x*cos+torch.cat((-right,left),dim=-1)*sin


def targets(text):
    result={}
    for item in text.split(','):
        duration,capacity=map(int,item.split(':'))
        if duration<=0 or capacity<513+25*duration-1:
            raise ValueError('Invalid duration/cache-capacity pair')
        result[duration]=capacity
    return result


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('graph',type=Path)
    parser.add_argument('weights',type=Path)
    parser.add_argument('prefix',type=Path)
    parser.add_argument('audio_table',type=Path)
    parser.add_argument('codes',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--targets',type=targets,default=targets('30:1280,60:2048,90:2816,120:3584,240:6656'))
    parser.add_argument('--full-replay',action='store_true',help='Capture every Decode step starting at the original Prefill boundary')
    parser.add_argument('--last-position',type=int,help='Capture exactly one step ending at this one-based history length')
    parser.add_argument('--threads',type=int,default=10)
    parser.add_argument('--prefill-reference',type=Path,help='Compare position 512 against the captured MNN float logits')
    args=parser.parse_args()
    if args.last_position is not None and (args.full_replay or len(args.targets)!=1):
        parser.error('--last-position requires one target and cannot be used with --full-replay')
    torch.set_num_threads(args.threads)
    total_prompt=513
    prefix=np.fromfile(args.prefix,'<f4').reshape(total_prompt,HIDDEN)
    codes=np.array(json.loads(args.codes.read_text(encoding='utf-8')),dtype='i8')
    table=np.memmap(args.audio_table,mode='r',dtype='<u2',shape=(16384,HIDDEN))
    if args.last_position is not None and not total_prompt<args.last_position<=next(iter(args.targets.values())):
        parser.error('--last-position must follow Prefill and fit in the target bucket')
    count=args.last_position-total_prompt if args.last_position is not None else max(args.targets)*25-1
    if len(codes)<count or np.any(codes[:count]<0) or np.any(codes[:count]>=len(table)):
        raise ValueError('Actual CPU music codes do not cover the requested lengths')
    embeddings=(table[codes[:count]].astype('<u4')<<16).view('<f4')
    entire=np.concatenate((prefix,embeddings))
    weights=LmWeights(args.graph,args.weights)
    freq=np.array(weights.params['/rotary/Constant_1_output_0']['float32s'],dtype='f4')
    phase=np.tile(np.arange(len(entire),dtype='f4')[:,None]*freq,(1,2))
    cos,sin=np.cos(phase),np.sin(phase)
    tcos=torch.from_numpy(cos[:,None,:]); tsin=torch.from_numpy(sin[:,None,:])
    args.output.mkdir(parents=True,exist_ok=False)
    dirs, caches, lengths = {}, {}, {}
    for duration,capacity in args.targets.items():
        stop=args.last_position if args.last_position is not None else total_prompt+25*duration-1
        start=stop-1 if args.last_position is not None else total_prompt if args.full_replay else stop-8
        folder=args.output/f'tail-{duration}'
        folder.mkdir()
        layout=json.loads((args.output.parent/f'decode-{capacity}'/'layout.json').read_text(encoding='utf-8'))
        fixture={**layout,'steps':stop,'prefixSteps':start,'originalPromptPositions':total_prompt,
                 'audioEquivalentSecondsAtEnd':duration if args.last_position is None else (stop-total_prompt+1)/25,
                 'tailFixture':True,'preloadKv':True,'compactKv':True,'halfKv':True}
        payload=np.zeros((stop-start,2,HIDDEN),dtype='<f4')
        payload[:,0]=entire[start:stop]
        payload[:,1,:128]=cos[start:stop]; payload[:,1,128:256]=sin[start:stop]
        payload.tofile(folder/'steps.f32')
        (folder/'fixture.json').write_text(json.dumps(fixture,indent=2)+'\n',encoding='utf-8')
        dirs[duration]=folder
        lengths[duration]=(start,stop)
        caches[duration]=[]
        for group in layout['groups']:
            a,b=group['firstLayer'],group['stopLayer']
            data=np.memmap(folder/f'prefill-{a:02d}-kv.f16',mode='w+',dtype='<f2',shape=(HIDDEN,2*(b-a),start))
            caches[duration].append((a,b,data))

    x=torch.from_numpy(entire)
    for i in range(28):
        scope=f'/layers.{i}/'; block=f'/blocks.{i}/'
        eps,gamma=weights.norm(block+'input_layernorm/Mul_1_output_0')
        y=rms(x,eps,gamma)
        q,k,v=[linear(y,weights,scope+f'self_attn/{key}_proj/Linear').reshape(len(entire),heads,HEAD)
               for key,heads in (('q',16),('k',8),('v',8))]
        rope=weights.params[scope+'self_attn/FusedRoPE']
        q=rotated(q,rope['q_norm'],tcos,tsin)
        k=rotated(k,rope['k_norm'],tcos,tsin)
        flat_k=k.reshape(len(entire),HIDDEN).numpy().T
        flat_v=v.reshape(len(entire),HIDDEN).numpy().T
        for duration,rows in caches.items():
            start=lengths[duration][0]
            for a,b,cache in rows:
                if a<=i<b:
                    cache[:,2*(i-a),:]=flat_k[:,:start]
                    cache[:,2*(i-a)+1,:]=flat_v[:,:start]
                    break
        y=F.scaled_dot_product_attention(q.transpose(0,1)[None],k.repeat_interleave(2,dim=1).transpose(0,1)[None],
                                         v.repeat_interleave(2,dim=1).transpose(0,1)[None],is_causal=True,scale=HEAD**-.5)
        y=y[0].transpose(0,1).reshape(len(entire),2048)
        x=x+linear(y,weights,scope+'self_attn/o_proj/Linear')
        eps,gamma=weights.norm(block+'post_attention_layernorm/Mul_1_output_0')
        y=rms(x,eps,gamma)
        gate=linear(y,weights,scope+'mlp/gate_proj/Linear')
        up=linear(y,weights,scope+'mlp/up_proj/Linear')
        x=x+linear(F.silu(gate)*up,weights,scope+'mlp/down_proj/Linear')
        print(f'{i+1}/28 layers for {len(entire)} positions',flush=True)

    eps,gamma=weights.norm('hidden_states')
    batch=[x[start:stop] for start,stop in lengths.values()]
    batch.append(x[total_prompt-1:total_prompt])
    chosen=torch.cat(batch)
    logits=linear(rms(chosen,eps,gamma),weights,'/lm/lm_head/Linear').numpy()
    if not np.isfinite(logits).all():
        raise ValueError('Non-finite reference logit')
    next_logit=0
    for duration,folder in dirs.items():
        for _,_,cache in caches[duration]:
            cache.flush()
        start,stop=lengths[duration]
        end_logit=next_logit+stop-start
        logits[next_logit:end_logit].astype('<f4').tofile(folder/'logits.f32')
        next_logit=end_logit
    report={'targets':args.targets,'fullReplay':args.full_replay,
            'measuredStepsByDuration':{duration:stop-start for duration,(start,stop) in lengths.items()}}
    if not args.full_replay and args.last_position is None:
        report['measuredTailSteps']=8
    if args.prefill_reference:
        expected=np.fromfile(args.prefill_reference,'<f4').astype('f8')
        error=float(np.linalg.norm(logits[-1]-expected)/np.linalg.norm(expected))
        report['prefillRelativeL2ToMnnFloat']=error
        if error>.001:
            raise ValueError(f'Full history reference disagrees at Prefill: {error}')
    (args.output/'ready.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
