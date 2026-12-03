"""Distributed training, checkpointing, and JSONL logging utilities."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from sts2.model.transformer import strip_state_dict_prefix


def init_distributed() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
            dist.init_process_group(backend=backend, device_id=device)
        else:
            device = torch.device("cpu")
            dist.init_process_group(backend=backend)
        return rank, world, local_rank, device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device


def atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def resolve_resume_path(resume_arg: str, save_dir: Path) -> Path | None:
    arg = resume_arg.strip()
    if not arg or arg.lower() == "none":
        return None
    if arg.lower() == "auto":
        cand = save_dir / "latest.pt"
        return cand if cand.is_file() else None
    cand = Path(arg)
    if not cand.is_file():
        raise FileNotFoundError(f"Explicit --resume checkpoint not found: {cand}")
    return cand


__all__ = [
    "append_jsonl",
    "atomic_torch_save",
    "init_distributed",
    "resolve_resume_path",
    "strip_state_dict_prefix",
]
