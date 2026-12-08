"""Check all layers of the grouped ONNX Decode against captured MNN logits."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model_dir',type=Path)
    parser.add_argument('fixture',type=Path)
    parser.add_argument('reference',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--kv-snapshot',type=Path,help='Save packed CPU KV and manifest just after the prefix')
    args = parser.parse_args()
    info = json.loads((args.fixture/'fixture.json').read_text(encoding='utf-8'))
    capacity, steps, prefix = info['capacity'], info['steps'], info['prefixSteps']
    reference = np.fromfile(args.reference,'<f4').reshape(steps,16385)
    inputs = np.fromfile(args.fixture/'steps.f32','<f4').reshape(steps,2,1024)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    groups = []
    for group in info['groups']:
        session = ort.InferenceSession(str(args.model_dir/group['model']),options,providers=['CPUExecutionProvider'])
        groups.append((group,np.zeros(group['inputShape'],'f4'),session))
    errors, top_matches = [], []
    for step,(embedding,coefficients) in enumerate(inputs):
        hidden = embedding
        for group,cache,session in groups:
            cache[0,:,0,0] = hidden
            cache[0,:,0,1] = coefficients
            value = session.run(None,{'inputs':cache})[0][0,:,0]
            columns = 17 if group['stopLayer']==28 else 1
            hidden = value[:,0]
            if step<capacity-1:
                cache[0,:,0,2+step::capacity-1] = value[:,columns:]
            if columns==17:
                logits = value[:,:17].ravel()[:16385]
        denominator = np.linalg.norm(reference[step].astype('f8'))
        if not np.isfinite(logits).all() or denominator<=0:
            raise ValueError('Invalid reference or ONNX output')
        errors.append(float(np.linalg.norm(logits.astype('f8')-reference[step])/denominator))
        top_matches.append(bool(logits.argmax()==reference[step].argmax()))
        if args.kv_snapshot and step+1==prefix:
            args.kv_snapshot.mkdir(parents=True,exist_ok=False)
            for group,cache,_ in groups:
                cache.tofile(args.kv_snapshot/(Path(group['model']).stem+'-prefix.f32'))
            (args.kv_snapshot/'fixture.json').write_text(json.dumps(info|{'preloadKv':True},indent=2)+'\n',encoding='utf-8')
        if (step+1)%128==0 or step+1==steps:
            print(f'{step+1}/{steps} positions; latest relative L2 {errors[-1]:.6g}',flush=True)
    result = {'relativeL2PerStep':errors,'top1MatchPerStep':top_matches,
              'maxDecodeRelativeL2':max(errors[prefix:]),'decodeTop1Matches':sum(top_matches[prefix:])}
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(f"Decode max relative L2 {result['maxDecodeRelativeL2']:.6g}; top-1 matches {result['decodeTop1Matches']}/{steps-prefix}")


if __name__=='__main__':
    main()
