"""Compile the validated DiT ONNX with the Huawei CANN Kit OMG on Linux."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--toolkit-status', type=Path,
                        default=Path.home()/'cosyvoice-omc/toolkit-status.json')
    parser.add_argument('--input-shape',help='Named shape override for OMG')
    parser.add_argument('--dynamic-dims',help='Semicolon-separated concrete entries for symbolic dimensions')
    args = parser.parse_args()
    if args.dynamic_dims and not args.input_shape:
        parser.error('--dynamic-dims requires --input-shape')
    toolkit = json.loads(args.toolkit_status.read_text(encoding='utf-8'))
    omg = Path(toolkit['omg']).resolve(strict=True)
    model = args.model.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    output = args.output.resolve()
    log = output/'compile.log'
    report = {'success': False, 'compiledWeightPrecisionRequested': 'FP16',
              'toolkitSha256': toolkit.get('toolkitSha256')}
    env = os.environ | {'LD_LIBRARY_PATH': toolkit['libraryPath'], 'OMP_NUM_THREADS': '1'}
    command = [str(omg), '--framework=5', '--target=om', '--model='+str(model),
               '--output='+str(output/'music-dit'), '--weight_data_type=FP16',
               '--input_type=inputs:FP32', '--output_type=outputs:FP32']
    if args.input_shape:
        command.append('--input_shape='+args.input_shape)
    if args.dynamic_dims:
        command.append('--dynamic_dims='+args.dynamic_dims)
    start = time.monotonic()
    with log.open('wb') as sink:
        try:
            result = subprocess.run(command, cwd=omg.parent, env=env, stdout=sink,
                                    stderr=subprocess.STDOUT, timeout=360, check=False)
            report['returnCode'] = result.returncode
        except subprocess.TimeoutExpired:
            report['error'] = 'OMG exceeded the 360 second full graph conversion limit'
    report['wallSeconds'] = time.monotonic()-start
    report['peakChildRssMiB'] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024
    artifact = output/'music-dit.om'
    if report.get('returnCode') == 0 and artifact.is_file() and artifact.stat().st_size > 0:
        with artifact.open('rb') as handle:
            report['sha256'] = hashlib.file_digest(handle,'sha256').hexdigest()
        report['bytes'] = artifact.stat().st_size
        report['success'] = True
    print(json.dumps(report, indent=2))
    (output/'summary.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    return 0 if report['success'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
