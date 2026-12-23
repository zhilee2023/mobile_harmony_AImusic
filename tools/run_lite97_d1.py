"""Run the existing music D1 OM fixture with a fresh, isolated 513-position KV."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hdc', default='hdc')
    p.add_argument('--probe', type=Path, required=True)
    p.add_argument('--prefill', required=True)
    p.add_argument('--decode', required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    for path in (args.prefill, args.decode):
        if not re.fullmatch(r'/data/local/tmp/[w./-]+', path) or '..' in path:
            p.error('Use an absolute device fixture directory below /data/local/tmp/')
    args.out.mkdir(parents=True, exist_ok=False)

    def hdc(*argv):
        return subprocess.check_output([args.hdc, *argv], encoding='utf8', errors='replace')

    def shell(cmd):
        out = hdc('shell', cmd + ' && echo D1_OK')
        if 'D1_OK' not in out.splitlines():
            raise RuntimeError(out[-500:])
        return out

    root = '/data/local/tmp/d1-' + str(time.time_ns())
    print(root, flush=True)
    pre, dec = args.prefill, args.decode
    shell(f'mkdir {root} && mkdir {root}/pre')
    hdc('file','send',str(args.probe.resolve()),root+'/runner.bin')
    for src, dst in [(pre+'/layout.json','layout.json'),(dec+'/fixture.json','fixture.json')]:
        hdc('file','recv',src,str(args.out/dst))
    layout = json.loads((args.out/'layout.json').read_bytes())
    fixture = json.loads((args.out/'fixture.json').read_bytes())
    if not (layout['positions']==fixture['prefixSteps']==513 and fixture['compactKv']
            and fixture['preloadKv'] and not fixture.get('halfKv') and fixture['autoregressiveGreedy']
            and fixture['musicSampling']=='app-top250' and fixture['suppressEos']):
        raise ValueError('Wrong fixture for the 513-position music Top250 protocol')
    layout.update(saveKv=True,saveLogits=True)
    (args.out/'layout.json').write_text(json.dumps(layout),encoding='utf8')
    hdc('file','send',str((args.out/'layout.json').resolve()),root+'/pre/layout.json')
    shell(f'cd {root} && chmod 755 runner.bin && ln -s {pre}/*.om {pre}/*.f32 pre/ && '
          f'ln -s {dec}/*.om {dec}/fixture.json {dec}/steps.f32 {dec}/logits.f32 .')
    state = shell('hidumper -s PowerManagerService -a -a')
    if 'Current State: AWAKE' not in state:
        raise RuntimeError('Unlock device before benchmarking')
    try:
        shell('power-shell timeout -o 1800000')
        for stage, directory in [('prefill','./pre'),('decode','.')]:
            shell(f'cd {root} && ./runner.bin {directory} ./{stage}.json --music-full-{stage} npu > {stage}.log 2>&1')
            path = args.out/(stage+'.json')
            hdc('file','recv',root+'/'+path.name,str(path))
            d = json.loads(path.read_bytes())
            if not (d['success'] and d['backend']=='npu' and d['modelLayers']==28 and d['fallbackModeReadback']==1):
                raise ValueError('Backend or execution check failed')
            if stage=='prefill':
                if not all(r['top1Matches'] and 0<=r['relativeL2']<=.01 for r in d['rounds']):
                    raise ValueError('Prefill reference mismatch')
                for name in ['logits','00-kv','07-kv','14-kv','21-kv']:
                    shell(f'test -s {root}/prefill-{name}.f32')
            else:
                if d['decodeSteps']!=fixture['steps']-513 or len(d['audioCodes'])!=d['decodeSteps']:
                    raise ValueError('Incomplete decode')
                print('Music decode tok/s',1000/d['decodeWallMsPerToken'])
    finally:
        shell('power-shell timeout -r')


if __name__=='__main__':
    main()
