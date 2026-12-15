"""Single-node data parallelism at SFT optimizer boundaries."""

import logging
import os
import sys
from datetime import timedelta

import torch
import torch.distributed as dist


def launch_workers(gpus, script, arguments, *, log_dir=None):
    """Start one worker per visible GPU when invoked directly."""
    if gpus is None:
        return
    if "LOCAL_RANK" in os.environ:
        if gpus != int(os.environ["WORLD_SIZE"]):
            raise ValueError("--gpus must match the worker count of the existing launcher")
        return
    if gpus == 1:
        return
    visible = torch.cuda.device_count()
    if gpus > visible:
        raise ValueError(f"--gpus {gpus} requested, but only {visible} CUDA devices are visible")
    command = [
        sys.executable, "-m", "torch.distributed.run", "--standalone",
        f"--nproc-per-node={gpus}",
    ]
    if log_dir is not None:
        command.extend(["--log-dir", str(log_dir), "--tee", "3"])
        logging.getLogger(__name__).info("Starting %d workers, with stdout and stderr under %s",
                                         gpus, log_dir)
    os.execv(sys.executable, [*command, str(script), *arguments])


class TrainingProcess:
    def __init__(self, device, rank=0, world_size=1):
        self.device = torch.device(device)
        self.rank = rank
        self.world_size = world_size

    @classmethod
    def from_environment(cls):
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(world_size)))
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if local_world_size != world_size or rank != local_rank:
            raise ValueError("Stage 1 SFT supports single-node torchrun")
        if (not 0 <= rank < world_size or world_size > torch.cuda.device_count()
                or not 0 <= local_rank < torch.cuda.device_count()):
            raise ValueError(f"Stage 1 SFT needs {world_size} visible CUDA devices")
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        if world_size > 1:
            dist.init_process_group("nccl", timeout=timedelta(minutes=30), device_id=device)
        return cls(device, rank, world_size)

    @property
    def primary(self):
        return self.rank == 0

    def close(self):
        if self.world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()

    def primary_call(self, function, *args, **kwargs):
        """Run a serial operation on rank 0 and propagate its result or error."""
        if self.world_size == 1:
            return function(*args, **kwargs)
        original = None
        packet = [None, None]
        if self.primary:
            try:
                packet[0] = function(*args, **kwargs)
            except Exception as exc:
                original = exc
                packet[1] = f"{type(exc).__name__}: {exc}"
        dist.broadcast_object_list(packet, src=0, device=self.device)
        if original is not None:
            raise original
        if packet[1] is not None:
            raise RuntimeError(f"Rank 0 failed: {packet[1]}")
        return packet[0]

    def gather(self, value):
        if self.world_size == 1:
            return [value]
        values = [None] * self.world_size if self.primary else None
        dist.gather_object(value, values, dst=0)
        return values

    def reduce(self, values, op):
        if self.world_size == 1:
            return values
        tensor = torch.tensor(values, dtype=torch.float64, device=self.device)
        dist.all_reduce(tensor, op=op)
        return tensor.tolist()


def local_episodes(batch, rank, world_size):
    """Place longest trajectories first and retain the global order within each rank."""
    if world_size == 1:
        return batch
    loads = [0] * world_size
    local_indices = []
    for index in sorted(range(len(batch)), key=lambda i: (-len(batch[i]), batch[i].uid)):
        worker = min(range(world_size), key=lambda r: (loads[r], r))
        loads[worker] += len(batch[index])
        if worker == rank:
            local_indices.append(index)
    return [batch[i] for i in sorted(local_indices)]


def parameter_buckets(parameters, capacity=25 * 2**20 // 4):
    """Group FP32 trainable parameters in their stable optimizer order."""
    buckets, bucket, count = [], [], 0
    for parameter in parameters:
        if parameter.dtype != torch.float32:
            raise ValueError("Stage 1 gradient synchronization requires FP32 parameters")
        if bucket and count + parameter.numel() > capacity:
            buckets.append(bucket)
            bucket, count = [], 0
        bucket.append(parameter)
        count += parameter.numel()
    if bucket:
        buckets.append(bucket)
    return buckets


@torch.no_grad()
def synchronize_parameters(buckets, *, gradients):
    for bucket in buckets:
        flat = torch.empty(sum(p.numel() for p in bucket), device=bucket[0].device,
                           dtype=torch.float32)
        views = flat.split([p.numel() for p in bucket])
        for parameter, view in zip(bucket, views, strict=True):
            source = parameter.grad if gradients else parameter
            if source is None:
                view.zero_()
            else:
                view.view_as(parameter).copy_(source)
        if gradients:
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        else:
            dist.broadcast(flat, src=0)
        for parameter, view in zip(bucket, views, strict=True):
            if gradients and parameter.grad is None:
                parameter.grad = view.view_as(parameter).clone()
            else:
                target = parameter.grad if gradients else parameter
                target.copy_(view.view_as(parameter))
