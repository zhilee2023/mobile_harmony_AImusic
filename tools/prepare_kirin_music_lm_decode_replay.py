"""Pack an actual music prompt and actual audio-token embeddings for fixed KV replay."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model_dir',type=Path)
    parser.add_argument('mnn_graph',type=Path)
    parser.add_argument('prefix',type=Path)
    parser.add_argument('audio_embeddings',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--prefix-steps',type=int,required=True)
    args = parser.parse_args()
    geometry = json.loads((args.model_dir/'layout.json').read_text(encoding='utf-8'))
    mnn = json.loads(args.mnn_graph.read_text(encoding='utf-8'))['oplists']
    freq = np.array(next(o['main']['float32s'] for o in mnn if o['name']=='/rotary/Constant_1_output_0'),dtype='f4')
    audio = (np.fromfile(args.audio_embeddings,dtype='<u2').astype('<u4')<<16).view('<f4').reshape(-1,1024)
    prefix = np.fromfile(args.prefix,dtype='<f4').reshape(-1,1024)
    count = args.prefix_steps+len(audio)
    if len(freq)!=64 or not (1<=args.prefix_steps<=len(prefix)) or len(audio)<1 or count>geometry['capacity']:
        raise ValueError('Unexpected RoPE/fixture length or capacity')
    raw = np.zeros((count,2,1024),dtype='<f4')
    raw[:,0] = np.concatenate((prefix[:args.prefix_steps],audio),axis=0)
    for pos in range(count):
        phase = np.tile(freq*pos,2)
        raw[pos,1,:128] = np.cos(phase)
        raw[pos,1,128:256] = np.sin(phase)
        # Last slot is the current K/V; unwritten historical slots are masked.
        if not geometry.get('planePacking',False):
            raw[pos,1,256+pos:256+geometry['capacity']-1] = -10000
    if not np.isfinite(raw).all():
        raise ValueError('Non-finite music input')
    args.output.mkdir(parents=True,exist_ok=False)
    raw.tofile(args.output/'steps.f32')
    geometry.update(prefixSteps=args.prefix_steps,steps=count)
    (args.output/'fixture.json').write_text(json.dumps(geometry,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
