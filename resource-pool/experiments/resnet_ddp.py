import json
import os
import time

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision.models import resnet50


def main():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    local = int(os.environ.get("LOCAL_RANK", rank))
    world = dist.get_world_size()
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)

    model = DDP(resnet50(num_classes=1000).to(dev), device_ids=[local])
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = nn.CrossEntropyLoss()

    bs = int(os.environ.get("BATCH_SIZE", 32))
    steps = int(os.environ.get("STEPS", 30))
    warmup = int(os.environ.get("WARMUP", 5))

    x = torch.randn(bs, 3, 224, 224, device=dev)
    y = torch.randint(0, 1000, (bs,), device=dev)

    times = []
    for i in range(steps):
        torch.cuda.synchronize(); dist.barrier()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss_fn(model(x), y).backward()
        opt.step()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)

    body = times[warmup:]
    body.sort()
    if rank == 0:
        n = len(body)
        res = {
            "world_size": world,
            "batch_size": bs,
            "steps": steps,
            "iter_ms_mean": round(sum(body) / n, 2),
            "iter_ms_median": round(body[n // 2], 2),
            "iter_ms_min": round(body[0], 2),
            "iter_ms_max": round(body[-1], 2),
            "images_per_sec": round(bs * world / (sum(body) / n / 1000), 1),
            "NCCL_P2P_DISABLE": os.environ.get("NCCL_P2P_DISABLE", "0"),
            "NCCL_SHM_DISABLE": os.environ.get("NCCL_SHM_DISABLE", "0"),
            "NUMA_BIND": os.environ.get("NUMA_BIND", "none"),
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        }
        print("RESULT " + json.dumps(res))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
