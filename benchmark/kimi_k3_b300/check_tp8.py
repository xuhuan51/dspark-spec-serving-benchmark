"""Verify that eight PyTorch ranks on the serving image can complete NCCL collectives."""
import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist


def main():
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size != 8:
        raise ValueError(f"Expected eight ranks, got {world_size}")

    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    print(f"rank={rank} cuda={local_rank} starting", flush=True)
    dist.init_process_group("nccl", timeout=timedelta(seconds=45), device_id=device)
    try:
        expected = world_size * (world_size + 1) // 2
        for elements in (1, 2 * 1024 * 1024):
            values = torch.full((elements,), rank + 1, device=device, dtype=torch.float32)
            torch.cuda.synchronize(device)
            started = time.monotonic()
            dist.all_reduce(values)
            torch.cuda.synchronize(device)
            elapsed = time.monotonic() - started
            if not torch.all(values == expected).item():
                raise RuntimeError(f"rank {rank}: all-reduce result differs from {expected}")
            print(f"rank={rank} bytes={values.numel() * values.element_size()} "
                  f"elapsed_s={elapsed:.6f} status=ok", flush=True)
        if rank == 0:
            print(f"torch={torch.__version__} cuda={torch.version.cuda} "
                  f"nccl={torch.cuda.nccl.version()}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
