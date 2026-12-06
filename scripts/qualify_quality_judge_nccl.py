#!/usr/bin/env python3
"""Check single-host eight-GPU collectives before loading the judge weights."""
import argparse
import datetime
import json
import os
import pathlib
import time

import torch
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=pathlib.Path, required=True)
    args = parser.parse_args()
    rank, local_rank = int(os.environ['RANK']), int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE']) == 8
    assert int(os.environ['LOCAL_WORLD_SIZE']) == 8
    torch.cuda.set_device(local_rank)
    dist.init_process_group('nccl', device_id=torch.device('cuda', local_rank),
                            timeout=datetime.timedelta(seconds=90))
    measurements = []
    for size in [4096, 1024**2, 64 * 1024**2]:
        value = torch.full((size // 4,), float(rank + 1), device='cuda')
        dist.all_reduce(value)
        assert bool((value == 36).all().item()), 'Eight-rank payload mismatch'
        value.zero_()
        dist.barrier()
        torch.cuda.synchronize()
        started = time.monotonic()
        for _ in range(10):
            dist.all_reduce(value)
        torch.cuda.synchronize()
        measurements.append({'bytes': size, 'mean_ms': (time.monotonic()-started)*100})
        del value
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f'rank-{rank}.json').open('x') as f:
        json.dump({'rank': rank, 'local_rank': local_rank, 'passed': True,
                   'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                   'torch': torch.__version__, 'nccl': torch.cuda.nccl.version(),
                   'measurements': measurements}, f, indent=2)
    dist.barrier()
    dist.destroy_process_group()
    print(f'Rank {rank}: eight-GPU collective check passed', flush=True)


if __name__ == '__main__':
    main()
