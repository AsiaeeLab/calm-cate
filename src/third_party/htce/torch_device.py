from __future__ import annotations

import os

import torch


def resolve_device() -> torch.device:
    """
    Resolve torch device via `MOSAIC_DEVICE`.

    Supported values:
    - cpu
    - cuda
    - cuda:0, cuda:1, ...
    - auto (cuda if available else cpu)

    If `MOSAIC_DEVICE=cuda` and multiple GPUs are available, we choose
    deterministically per-process via `pid % num_gpus` (plays well with
    `ProcessPoolExecutor`).
    """
    device_str = os.environ.get("MOSAIC_DEVICE", "cpu").strip().lower()
    if device_str in ("", "auto"):
        device_str = "cuda" if torch.cuda.is_available() else "cpu"

    if device_str == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")

    if device_str == "cuda":
        num_gpus = int(torch.cuda.device_count())
        device_idx = 0 if num_gpus <= 1 else (int(os.getpid()) % num_gpus)
        return torch.device(f"cuda:{device_idx}")

    return torch.device(device_str)


DEVICE = resolve_device()

if DEVICE.type == "cuda" and DEVICE.index is not None:  # pragma: no cover
    torch.cuda.set_device(DEVICE.index)

