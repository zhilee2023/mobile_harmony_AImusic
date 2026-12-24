"""Run paired projection probes in alternating order on an existing HDC target."""
import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path


def run(hdc, archive, probe, out):
    out.mkdir(parents=True,exist_ok=False)
    remote = '/data/local/tmp/d1-pair-' + str(time.time_ns())

    def call(*args):
        return subprocess.check_output([hdc,*args],encoding='utf8',errors='replace')

    def shell(cmd):
        result=call('shell',cmd+' && echo OK_PAIR')
        if 'OK_PAIR' not in result.splitlines():
            raise RuntimeError(result[-400:])
        return result.split('OK_PAIR')[0].strip()

    if not probe.startswith('/data/local/tmp/') or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./-' for c in probe):
        raise ValueError('Use a device probe path under /data/local/tmp/')
    print(remote,flush=True)
    shell(f'mkdir {remote}')
    call('file','send',str(archive.resolve()),remote+'/pair.tar')
    shell(f'cd {remote} && tar xf pair.tar')
    device=remote+'/pair-phone'
    manifest=out/'manifest.json'
    call('file','recv',device+'/manifest.json',str(manifest.resolve()))
    data=json.loads(manifest.read_bytes())
    expected={op+'-'+mode for op in ('qkv','gateup') for mode in ('joined','separate')}
    if {c['id'] for c in data['cases']}!=expected or len(data['cases'])!=4:
        raise ValueError('Expected four cases')
    times={key:[] for key in expected}
    rejected=set()
    for i in range(8):
        if 'Current State: AWAKE' not in shell('hidumper -s PowerManagerService -a -a'):
            raise RuntimeError('Screen off')
        temp=int(shell('cat /sys/class/power_supply/Battery/temp'))/10
        if temp>=38:
            raise RuntimeError('Cool down before repeating')
        if i:
            data['cases'].reverse()
            manifest.write_text(json.dumps(data),encoding='utf8')
            call('file','send',str(manifest.resolve()),device+'/manifest.json')
        path=out/f'round-{i}.json'
        shell(f'{probe} {device} {remote}/{path.name} > {remote}/log-{i} 2>&1')
        call('file','recv',remote+'/'+path.name,str(path.resolve()))
        report=json.loads(path.read_bytes())
        if [r['id'] for r in report['cases']]!=[c['id'] for c in data['cases']]:
            raise ValueError('Unexpected case order or validation failure')
        for row in report['cases']:
            if not row['success'] or not 0<=row['relativeL2']<=.01:
                rejected.add(row['id'])
                continue
            warm=[s['runSyncSeconds']*1000 for s in row['runs'] if s['mode']=='warm']
            if len(warm)!=3 or not all(t>0 for t in warm):
                raise ValueError('Invalid samples')
            times[row['id']].append(statistics.median(warm))
        print(i,temp,flush=True)
    print({k:statistics.median(v) for k,v in times.items() if k not in rejected})
    if rejected:
        raise SystemExit('Rejected on validation: '+str(sorted(rejected)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--hdc',default='hdc')
    p.add_argument('--probe',required=True)
    p.add_argument('archive',type=Path)
    p.add_argument('out',type=Path)
    run(**vars(p.parse_args()))
