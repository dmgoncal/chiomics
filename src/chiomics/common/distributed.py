import logging
import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RuntimeContext:
    device: torch.device
    parallelism: str
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0


def is_distributed_active() -> bool:
    return dist.is_available() and dist.is_initialized()


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def should_use_ddp(parallelism: str, cuda_device_count: int = None) -> bool:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if parallelism == "ddp":
        return True
    if parallelism in {"single", "data_parallel"}:
        return False
    if world_size > 1:
        return True
    if cuda_device_count is None:
        cuda_device_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    return cuda_device_count > 1


def setup_runtime(parallelism: str = "auto", ddp_backend: str = "nccl") -> RuntimeContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1:
        backend = ddp_backend
        if backend == "nccl" and not torch.cuda.is_available():
            backend = "gloo"

        if not dist.is_initialized():
            dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")

        resolved_parallelism = "ddp"
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if parallelism == "data_parallel" and torch.cuda.is_available() and torch.cuda.device_count() > 1:
            resolved_parallelism = "data_parallel"
        else:
            resolved_parallelism = "single"

    return RuntimeContext(
        device=device,
        parallelism=resolved_parallelism,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
    )


def cleanup_runtime() -> None:
    if is_distributed_active():
        dist.destroy_process_group()


def barrier() -> None:
    if is_distributed_active():
        dist.barrier()


def broadcast_object(value, src: int = 0):
    if not is_distributed_active():
        return value

    payload = [value if dist.get_rank() == src else None]
    dist.broadcast_object_list(payload, src=src)
    return payload[0]


def all_reduce_sum(tensor: torch.Tensor) -> torch.Tensor:
    if is_distributed_active():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor