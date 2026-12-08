"""Compare the complete music DiT export with the original MNN CFG replay."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


def relative_l2(actual, expected):
    if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
        raise ValueError('Non-finite DiT output')
    return float(np.linalg.norm((actual - expected).astype('f8')) / np.linalg.norm(expected.astype('f8')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('capture', type=Path)
    parser.add_argument('fixtures', type=Path)
    parser.add_argument('--precomputed-time', type=Path, metavar='MNN_GRAPH')
    args = parser.parse_args()
    args.fixtures.mkdir(exist_ok=False)
    capture = json.loads((args.capture/'result.json').read_text(encoding='utf-8'))
    if not capture['success'] or capture['seed'] != 42 or capture['cfgScale'] != 1.5 or capture['memoryMode'] != 'normal':
        raise ValueError('Expected successful MNN High Memory Normal, seed 42, CFG 1.5 capture')
    reference = np.fromfile(args.capture/'velocity.f32', dtype='<f4').reshape(2,2,256,64).transpose(0,1,3,2)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 6
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(args.model), sess_options=opts, providers=['CPUExecutionProvider'])
    frequencies = None
    if args.precomputed_time:
        ops = json.loads(args.precomputed_time.read_text(encoding='utf-8'))['oplists']
        frequencies = np.array(next(op['main']['float32s'] for op in ops if op['name']=='_v_7155'), dtype='f4')

    def set_time(payload, t):
        if frequencies is None:
            payload[:,0,0,256] = t
        else:
            angles = frequencies*t
            payload[:,:512,0,256] = np.concatenate((np.cos(angles),np.sin(angles)))

    report = {'relativeL2': []}
    base, latent = None, None
    for i, step in enumerate(capture['firstBlockReplays']):
        raw = np.fromfile(args.capture/step['networkInput']['file'], dtype='<f4').reshape(2,256,1200)
        payload = np.zeros((2,1200,1,257), dtype='<f4')
        payload[:,:,0,:256] = raw.transpose(0,2,1)
        set_time(payload,step['t'])
        actual = session.run(['outputs'], {'inputs': payload})[0][:,:,0,:]
        report['relativeL2'].append(relative_l2(actual, reference[i]))
        payload.tofile(args.fixtures/f'step-{i+1}-input.f32')
        reference[i].tofile(args.fixtures/f'step-{i+1}-reference.f32')
        if base is None:
            base = payload.copy()
            latent = payload[0,-64:,0,:256].copy()
        latent += .5*(reference[i,0]+1.5*(reference[i,1]-reference[i,0]))
    latent.tofile(args.fixtures/'final-latent.f32')
    chained = base[0,-64:,0,:256].copy()
    for i in range(2):
        set_time(base,i*.5)
        base[:,-64:,0,:256] = chained
        actual = session.run(['outputs'], {'inputs': base})[0][:,:,0,:]
        chained += .5*(actual[0]+1.5*(actual[1]-actual[0]))
    report['chainedLatentRelativeL2'] = relative_l2(chained, latent)
    report['success'] = max(*report['relativeL2'],report['chainedLatentRelativeL2']) <= .001
    print(json.dumps(report, indent=2))
    (args.fixtures/'validation.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    return 0 if report['success'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
