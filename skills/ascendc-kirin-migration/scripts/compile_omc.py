"""Run mobile ATC in a bounded systemd user service and retain its evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import uuid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--toolkit', type=Path, required=True, help='Versioned mobile CANN directory containing set_env.sh and bin/atc')
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--soc', required=True)
    parser.add_argument('--python-deps', type=Path, action='append', default=[])
    parser.add_argument('--vendor-env', type=Path, help='Optional isolated vendor set_env.bash, sourced after toolkit environment')
    parser.add_argument('--memory-mib', type=int, default=2200)
    parser.add_argument('--swap-mib', type=int, default=512)
    parser.add_argument('--seconds', type=int, default=300)
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    if min(args.memory_mib, args.seconds, args.jobs) <= 0 or args.swap_mib < 0:
        parser.error('Invalid resource budget')
    toolkit = args.toolkit.resolve(strict=True)
    model = args.model.resolve(strict=True)
    for file in [toolkit/'set_env.sh', toolkit/'bin/atc']:
        if not file.is_file(): parser.error('Missing mobile CANN component '+str(file))
    deps = ':'.join(str(p.resolve(strict=True)) for p in args.python_deps)
    vendor_env = str(args.vendor_env.resolve(strict=True)) if args.vendor_env else ''
    args.output_dir.mkdir(parents=True, exist_ok=False)
    directory = args.output_dir.resolve()
    unit = 'levo-atc-'+uuid.uuid4().hex[:12]
    # Positional arguments carry paths; no user path is interpolated into code.
    shell = ('source "$1" || exit; '
             'if [ -n "$4" ]; then source "$4" || exit; fi; '
             'export PYTHONPATH="$2${PYTHONPATH:+:$PYTHONPATH}"; '
             'export MAX_COMPILE_CORE_NUMBER="$3" CANN_KNOWLEDGE_BANK_PROCESS_NUM="$3" TE_PARALLEL_COMPILER="$3"; '
             'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; '
             'shift 4; exec "$@"')
    atc = [str(toolkit/'bin/atc'), '--model='+str(model), '--framework=5',
           '--target=omc', '--soc_version='+args.soc, '--output='+str(directory/'model')]
    command = ['systemd-run', '--user', '--unit='+unit, '--wait', '--pipe',
               '-p', f'MemoryMax={args.memory_mib}M',
               '-p', f'MemorySwapMax={args.swap_mib}M', '-p', 'TasksMax=96',
               '-p', f'RuntimeMaxSec={args.seconds}',
               '/bin/bash', '-c', shell, 'mobile-atc-env', str(toolkit/'set_env.sh'),
               deps, str(args.jobs), vendor_env, *atc]
    report = dict(success=False, unit=unit, soc=args.soc, command=command,
                  sourceSha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                  memoryLimitMiB=args.memory_mib, swapLimitMiB=args.swap_mib,
                  timeoutSeconds=args.seconds, compilerJobs=args.jobs)
    (directory/'started.json').write_text(json.dumps(report, indent=2)+'\n')
    start = time.monotonic()
    try:
        with (directory/'compile.log').open('wb') as sink:
            process = subprocess.run(command, stdout=sink, stderr=subprocess.STDOUT,
                                     timeout=args.seconds+45, check=False)
        report['returnCode'] = process.returncode
    except subprocess.TimeoutExpired:
        report['error'] = 'Service controller timeout'
    finally:
        report['wallSeconds'] = time.monotonic()-start
        state = subprocess.run(['systemctl','--user','show',unit,
            '--property=Result,ExecMainCode,ExecMainStatus,MemoryPeak,CPUUsageNSec,ControlGroup'],
            capture_output=True,text=True,check=False)
        report['systemdState'] = state.stdout.strip()
        subprocess.run(['systemctl','--user','stop',unit],capture_output=True,check=False)
        subprocess.run(['systemctl','--user','reset-failed',unit],capture_output=True,check=False)
    artifact = directory/'model.omc'
    # systemd may unload a completed transient unit before `show`. Its --wait
    # completion diagnostics remain in compile.log; retain them as evidence.
    log = (directory/'compile.log').read_text(errors='replace')
    report['controllerDiagnostics'] = [line for line in log.splitlines() if line.startswith(
        ('Finished with result:', 'Service runtime:', 'CPU time consumed:', 'Memory peak:', 'Memory swap peak:'))]
    report['graphSplitReportedFailure'] = 'Run custom pass for graph' in log or 'ATC run failed' in log
    report['omgReportedSuccess'] = 'OMG compilation succeeded' in log
    if artifact.is_file():
        report.update(artifact=artifact.name, bytes=artifact.stat().st_size,
                      sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())
        report['success'] = report.get('returnCode') == 0 and artifact.stat().st_size > 0
    (directory/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    return 0 if report['success'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
