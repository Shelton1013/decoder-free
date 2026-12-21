"""Lightweight, deadlock-free multi-GPU distributed utilities for `torchrun` scaling.

Uses coalesced flat FP32 gradient all-reduce once per optimizer step instead of wrapping
multi-branch models in `DistributedDataParallel(find_unused_parameters=True)`, avoiding
known PyTorch crashes when combining `gradient_checkpointing`, forward hooks, conditional
auxiliary branches (`forward_unlabeled_jepa`, `compute_asr_loss`), and `autograd.grad`.
"""

from __future__ import annotations

import datetime
import os
from dataclasses import dataclass
from typing import Iterable, List, Sequence, TypeVar

import torch
import torch.distributed as dist

T = TypeVar("T")


@dataclass
class DistInfo:
    distributed: bool
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def _nvml_healthy() -> bool:
    """Return False only if Linux `libnvidia-ml.so.1` fails `nvmlInit_v2()` (e.g. un-rebooted driver upgrade)."""
    if os.name != "posix":
        return True
    try:
        import ctypes

        nvml = ctypes.CDLL("libnvidia-ml.so.1")
        rc = int(nvml.nvmlInit_v2())
        return rc == 0
    except OSError:
        return True
    except Exception:
        return True


def init_distributed() -> DistInfo:
    """Initialize NCCL/Gloo process group when launched via `torchrun`, else single-process.

    Defaults to `nccl` on CUDA; automatically falls back to CPU-staged `gloo` (while keeping
    models on CUDA) if `DIST_BACKEND=gloo` or if host NVML reports a driver/library mismatch.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        req_backend = os.environ.get("DIST_BACKEND", "").strip().lower()
        if req_backend in ("nccl", "gloo"):
            backend = req_backend
        elif torch.cuda.is_available():
            if _nvml_healthy():
                backend = "nccl"
            else:
                backend = "gloo"
                if rank == 0:
                    print(
                        "[DIST-WARN] Host NVML driver/library mismatch detected; auto-falling back from NCCL to Gloo-on-CUDA.",
                        flush=True,
                    )
        else:
            backend = "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend=backend,
            timeout=datetime.timedelta(minutes=45),
        )
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}" if world_size > 1 else "cuda")
    else:
        device = torch.device("cpu")
    return DistInfo(
        distributed=(world_size > 1 and dist.is_initialized()),
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
    )


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def dist_barrier(info: DistInfo) -> None:
    if info.distributed:
        if torch.cuda.is_available() and dist.get_backend() == "nccl":
            dist.barrier(device_ids=[info.local_rank])
        else:
            dist.barrier()


@torch.no_grad()
def broadcast_trainable_and_ema(model: torch.nn.Module, info: DistInfo) -> None:
    """Ensure rank-0 trainable parameters and shadow EMA weights match bit-for-bit across ranks."""
    if not info.distributed:
        return
    use_cpu_stage = dist.get_backend() != "nccl"
    for name, p in model.named_parameters():
        if p.requires_grad or name.startswith("ema_") or ".ema." in name:
            if use_cpu_stage and p.is_cuda:
                tmp = p.data.detach().cpu()
                dist.broadcast(tmp, src=0)
                if not info.is_main:
                    p.data.copy_(tmp.to(device=p.device, dtype=p.dtype))
            else:
                dist.broadcast(p.data, src=0)


@torch.no_grad()
def allreduce_trainable_grads(
    params: Sequence[torch.nn.Parameter],
    info: DistInfo,
    bucket_bytes: int = 64 * 1024 * 1024,
) -> None:
    """Coalesced FP32 all-reduce over trainable parameter gradients across all ranks.

    Substitutes zeros on any rank where a conditional branch left `p.grad is None`,
    guaranteeing identical tensor shapes and deadlock-free NCCL collective execution.
    """
    if not info.distributed:
        return

    active = [p for p in params if p.requires_grad]
    if not active:
        return

    max_elems = max(1, bucket_bytes // 4)
    chunk_params: List[torch.nn.Parameter] = []
    chunk_grads: List[torch.Tensor] = []
    cur_elems = 0

    def _flush() -> None:
        nonlocal chunk_params, chunk_grads, cur_elems
        if not chunk_grads:
            return
        flat = torch.cat(chunk_grads, dim=0)
        if dist.get_backend() != "nccl" and flat.is_cuda:
            flat_cpu = flat.cpu()
            dist.all_reduce(flat_cpu, op=dist.ReduceOp.SUM)
            flat = flat_cpu.to(device=flat.device)
        else:
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.mul_(1.0 / float(info.world_size))
        offset = 0
        for p_item in chunk_params:
            n = p_item.numel()
            g_avg = flat[offset : offset + n].view_as(p_item).to(dtype=p_item.dtype)
            p_item.grad = g_avg
            offset += n
        chunk_params = []
        chunk_grads = []
        cur_elems = 0

    for p in active:
        if p.grad is None:
            g_flat = torch.zeros(p.numel(), device=p.device, dtype=torch.float32)
        else:
            g_flat = p.grad.detach().float().reshape(-1)
        if cur_elems > 0 and (cur_elems + g_flat.numel() > max_elems):
            _flush()
        chunk_params.append(p)
        chunk_grads.append(g_flat)
        cur_elems += g_flat.numel()
    _flush()


def gather_list_across_ranks(local_items: List[T], info: DistInfo) -> List[T]:
    """Gather Python lists from all ranks in rank order onto every rank."""
    if not info.distributed:
        return local_items
    gathered: List[List[T]] = [[] for _ in range(info.world_size)]
    dist.all_gather_object(gathered, local_items)
    merged: List[T] = []
    for sub in gathered:
        merged.extend(sub)
    return merged


def shard_batches_for_rank(batches: List[List[int]], rank: int, world_size: int, drop_last: bool = True) -> List[List[int]]:
    """Deterministically shard a list of mini-batches across DDP ranks with equal step count."""
    if world_size <= 1:
        return batches
    if drop_last and len(batches) >= world_size:
        n_even = (len(batches) // world_size) * world_size
        return batches[rank:n_even:world_size]
    # Pad tail by cycling earliest batches so every rank executes the exact same number of steps
    rem = len(batches) % world_size
    padded = list(batches)
    if rem != 0 and padded:
        need = world_size - rem
        for i in range(need):
            padded.append(batches[i % len(batches)])
    return padded[rank::world_size]
