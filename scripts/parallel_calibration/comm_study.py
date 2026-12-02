"""Sequential owned communication acquisition with frozen train/validation split."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path('/work/communication-study')
ITERATIONS = 20
WARMUP = 10
SIZES = [256, 1024, 4096, 5120, 10240, 20480, 40960, 81920, 163840, 327680,
         655360, 1310720, 2621440, 5242880, 10485760, 16777216]
GROUPS = [(0,1), (0,4), (0,1,2,3), (4,5,6,7), tuple(range(8)),
          (2,3), (4,5), (6,7), (0,2), (1,3), (1,5), (2,6), (3,7),
          (2,4), (3,5), (4,6), (5,7), (1,2)]


def write(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2)


def fit(raw):
    groups = {}
    for row in raw['samples']:
        groups.setdefault((row['operation'], row['message_bytes']), []).append(row['duration_ms'])
    knots = {}
    for (op, size), times in sorted(groups.items()):
        knots.setdefault(op, []).append(dict(message_bytes=size, mean_ms=statistics.mean(times),
            median_ms=statistics.median(times), min_ms=min(times), max_ms=max(times), n=len(times)))
    return dict(schema_version=1, source='live_hip_rccl', model='piecewise_linear_bytes_no_extrapolation',
                timing_boundary=raw['timing_boundary'], visible_devices=raw['visible_devices'],
                environment=raw['environment'], metadata=[c['metadata'] for c in raw['captures']], knots=knots)


def predict(profile, op, size):
    knots = profile['knots'][op]
    for row in knots:
        if row['message_bytes'] == size:
            return row['mean_ms']
    for left, right in zip(knots, knots[1:]):
        if left['message_bytes'] < size < right['message_bytes']:
            t = (size-left['message_bytes'])/(right['message_bytes']-left['message_bytes'])
            return left['mean_ms']*(1-t)+right['mean_ms']*t
    raise ValueError('Outside calibration byte domain')


def acquire(group, cohort, sizes):
    name = '-'.join(map(str, group))
    out = ROOT / f'{name}-{cohort}.json'
    env = dict(os.environ, HIP_VISIBLE_DEVICES=','.join(map(str,group)), NCCL_DEBUG='INFO', OMP_NUM_THREADS='1')
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={len(group)}',
               '/work/comm_probe.py', '--out', str(out), '--sizes', ','.join(map(str,sizes)),
               '--iterations', str(ITERATIONS), '--warmup', str(WARMUP)]
    with (ROOT/f'{name}-{cohort}.log').open('x') as log:
        subprocess.run(['timeout', '--kill-after=20', '900', *command], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return json.loads(out.read_text())


def main():
    ROOT.mkdir(exist_ok=False)
    write(ROOT/'protocol.json', dict(groups=GROUPS, training_sizes=SIZES, iterations=ITERATIONS, warmup=WARMUP,
        fitting='Mean of every retained training sample; piecewise linear in bytes',
        validation='Fresh worker processes after frozen profile, same and unseen midpoint sizes',
        targets={'mape_percent':15, 'coverage_percent':100}, started=time.time()))
    summaries = []
    for group in GROUPS:
        name = '-'.join(map(str,group))
        print('START', name, flush=True)
        try:
            raw = acquire(group, 'train', SIZES)
            profile = fit(raw)
            train_path = ROOT/f'{name}-train.json'
            profile['training_sha256'] = hashlib.file_digest(train_path.open('rb'),'sha256').hexdigest()
            profile['frozen_at_unix'] = time.time()
            write(ROOT/f'{name}-profile.json', profile)
            alignment = 2*len(group)
            unseen = [((a+b)//(2*alignment))*alignment for a,b in zip(SIZES,SIZES[1:])]
            val = acquire(group, 'validation', sorted(set(SIZES+unseen)))
            rows = []
            for row in val['samples']:
                predicted = predict(profile, row['operation'], row['message_bytes'])
                observed = row['duration_ms']
                rows.append({**row, 'predicted_ms':predicted, 'absolute_error_ms':abs(predicted-observed),
                             'ape_percent':100*abs(predicted-observed)/observed,
                             'unseen_size':row['message_bytes'] not in SIZES})
            metrics = []
            for op in profile['knots']:
                for novel in (False, True):
                    selected = [r for r in rows if r['operation']==op and r['unseen_size']==novel]
                    metrics.append(dict(operation=op, unseen_size=novel, n=len(selected),
                         mape_percent=statistics.mean(r['ape_percent'] for r in selected),
                         mae_ms=statistics.mean(r['absolute_error_ms'] for r in selected)))
            write(ROOT/f'{name}-validation-report.json', dict(metrics=metrics, rows=rows))
            summaries.append(dict(group=group, status='complete', metrics=metrics))
        except Exception as e:
            summaries.append(dict(group=group, status='failed', error=repr(e)))
        (ROOT/'progress.json').write_text(json.dumps(summaries, indent=2))
        print('END', name, summaries[-1]['status'], flush=True)
    write(ROOT/'complete.json', dict(summaries=summaries, completed=time.time()))


if __name__ == '__main__':
    main()
