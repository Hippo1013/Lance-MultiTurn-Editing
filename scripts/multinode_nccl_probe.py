#!/usr/bin/env python3
"""Validate four-rank collectives and cross-node pipeline transfers with torchrun."""
import argparse
import datetime
import json
import os
from pathlib import Path
import socket
import time

import torch
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=90), device_id=torch.device("cuda", local_rank))
    assert dist.get_world_size() == 4, "This probe requires two nodes with two GPUs each"
    record = {
        "hostname": socket.gethostname(), "rank": rank, "local_rank": local_rank,
        "world_size": dist.get_world_size(), "pid": os.getpid(),
        "gpu": str(torch.cuda.get_device_properties(local_rank)),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": torch.__version__, "nccl": torch.cuda.nccl.version(),
        "measurements": [],
    }
    for size in [4096, 1024**2, 64 * 1024**2]:
        value = torch.full((size // 4,), float(rank + 1), device="cuda")
        dist.all_reduce(value)
        assert bool((value == 10).all().item()), "Collective payload mismatch"
        value.zero_()
        for _ in range(3):
            dist.all_reduce(value)
        dist.barrier()
        torch.cuda.synchronize()
        started = time.perf_counter()
        iterations = 20
        for _ in range(iterations):
            dist.all_reduce(value)
        torch.cuda.synchronize()
        seconds = (time.perf_counter() - started) / iterations
        record["measurements"].append({
            "operation": "all_reduce", "bytes": size,
            "latency_ms": seconds * 1000,
            "algorithm_GB_s": size / seconds / 1e9,
        })
        del value
    # Pairs 0 -> 2 and 1 -> 3 match TP2 x PP2 pipeline boundaries.
    for size in [1024**2, 16 * 1024**2]:
        payload = torch.full((size // 4,), float(rank + 1), device="cuda")
        peer = rank + 2 if rank < 2 else rank - 2
        for _ in range(3):
            if rank < 2:
                dist.send(payload, peer)
            else:
                dist.recv(payload, peer)
        dist.barrier()
        torch.cuda.synchronize()
        started = time.perf_counter()
        iterations = 20
        for _ in range(iterations):
            if rank < 2:
                dist.send(payload, peer)
            else:
                dist.recv(payload, peer)
        torch.cuda.synchronize()
        seconds = (time.perf_counter() - started) / iterations
        if rank >= 2:
            assert bool((payload == rank - 1).all().item()), "Pipeline payload mismatch"
        record["measurements"].append({
            "operation": "pipeline_send" if rank < 2 else "pipeline_receive",
            "peer": peer, "bytes": size, "latency_ms": seconds * 1000,
            "payload_GB_s": size / seconds / 1e9,
        })
        del payload
    record["passed"] = True
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / f"rank-{rank}.json"
    with target.open("x") as output:
        json.dump(record, output, indent=2)
        output.write("\n")
    print(json.dumps(record), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
