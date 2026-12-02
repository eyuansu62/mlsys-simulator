"""Standalone HIP/RCCL measurements. Run with torchrun, one device per rank.

Measures maximum participant host-visible completion, with a Gloo control
barrier outside each interval. Keeps all observations, including slow samples.
This is evidence for a placement-specific model, not a native PP dataset.
"""
import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import time


def main():
    import torch
    import torch.distributed as dist
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--sizes', default='256,1024,4096,5120,10240,20480,40960,81920,163840,327680,655360,1310720,2621440,5242880,10485760,16777216')
    p.add_argument('--iterations', type=int, default=20)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--operations', default='allreduce,allgather,p2p')
    args = p.parse_args()
    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    dist.init_process_group('gloo', timeout=timedelta(seconds=180))
    group = dist.new_group(list(range(world)), backend='nccl', timeout=timedelta(seconds=180))
    rows = []
    operations = args.operations.split(',')
    if world != 2:
        operations = [op for op in operations if op != 'p2p']
    sizes = [int(v) for v in args.sizes.split(',')]
    for op in operations:
        for size in sizes:
            if size % (2 * world):
                raise ValueError('Sizes must align to BF16 times world size')
            count = size // 2
            x = torch.empty(count // world if op == 'allgather' else count, dtype=torch.bfloat16, device='cuda')
            y = torch.empty(count, dtype=torch.bfloat16, device='cuda') if op == 'allgather' else None

            def operation():
                if op == 'allreduce':
                    dist.all_reduce(x, group=group)
                elif op == 'allgather':
                    dist.all_gather_into_tensor(y, x, group=group)
                elif rank == 0:
                    dist.isend(x, dst=1, group=group).wait()
                else:
                    dist.irecv(x, src=0, group=group).wait()
                torch.cuda.synchronize()

            for iteration in range(-args.warmup, args.iterations):
                x.fill_(rank + 1)
                torch.cuda.synchronize()
                dist.barrier()
                start = time.perf_counter_ns()
                operation()
                elapsed = (time.perf_counter_ns() - start) / 1e6
                if op == 'allreduce':
                    errors = int(torch.count_nonzero(x != world*(world+1)//2).item())
                elif op == 'allgather':
                    errors = sum(int(torch.count_nonzero(y[j*count//world:(j+1)*count//world] != j+1).item()) for j in range(world))
                else:
                    errors = int(torch.count_nonzero(x != 1).item())
                if errors:
                    raise RuntimeError(f'Incorrect {op}: {errors} elements')
                if iteration >= 0:
                    rows.append(dict(operation=op, message_bytes=size, iteration=iteration, duration_ms=elapsed, correctness_errors=errors))
                dist.barrier()
            if rank == 0:
                print(f'{op} {size} done', flush=True)
    paths = sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if 'librccl' in line and line.split()[-1].startswith('/')})
    libraries = [{'path': v, 'sha256': hashlib.file_digest(open(v, 'rb'), 'sha256').hexdigest()} for v in paths]
    metadata = dict(rank=rank, device=str(torch.cuda.get_device_properties(rank)), torch=torch.__version__, hip=torch.version.hip,
                    rccl_version=list(torch.cuda.nccl.version()), rccl_libraries=libraries,
                    peer_access=[torch.cuda.can_device_access_peer(rank, j) if j != rank else True for j in range(world)],
                    affinity=sorted(os.sched_getaffinity(0)))
    captures = [None] * world
    dist.all_gather_object(captures, dict(metadata=metadata, rows=rows))
    if rank == 0:
        result = dict(schema_version=1, source='live_hip_rccl', timing_boundary='maximum_rank_synchronized_host_completion',
                      visible_devices=os.environ.get('HIP_VISIBLE_DEVICES'),
                      environment={k:v for k,v in os.environ.items() if k.startswith(('NCCL_', 'RCCL_', 'HIP_VISIBLE', 'ROCR_VISIBLE'))},
                      arguments=vars(args), captures=captures, samples=[])
        for i, row in enumerate(rows):
            durations = [cap['rows'][i]['duration_ms'] for cap in captures]
            result['samples'].append({**row, 'duration_ms': max(durations), 'rank_durations_ms': durations})
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open('x') as f:
            json.dump(result, f, indent=2)
    dist.destroy_process_group(group)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
