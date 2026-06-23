"""Smoke test for MOSAIC-NN stage-2 gradient flow.

Verifies that gradients from the calibration loss can flow through the frozen
OS heads back into the RCT encoder.

Run:
  python3 code/experiments/smoke_mosaic_nn_grad.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

# Ensure local package imports work when running from repo root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.methods.mosaic_nn import _build_encoder  # noqa: E402


def main() -> None:
    device = torch.device("cpu")
    torch.manual_seed(0)

    phi_r = _build_encoder(input_dim=3, embed_dim=4, hidden_dims=(8,)).to(device)
    head_1 = torch.nn.Linear(4, 1).to(device)
    head_0 = torch.nn.Linear(4, 1).to(device)

    for p in head_1.parameters():
        p.requires_grad_(False)
    for p in head_0.parameters():
        p.requires_grad_(False)

    X = torch.randn(16, 3, device=device)
    A = torch.tensor([1, -1] * 8, dtype=torch.float32, device=device)
    Y = torch.randn(16, device=device)

    h = phi_r(X)
    mu1_os = head_1(h).squeeze(-1)
    mu0_os = head_0(h).squeeze(-1)
    pred = torch.where(A == 1, mu1_os, mu0_os)
    loss = torch.nn.functional.mse_loss(pred, Y)
    loss.backward()

    grad_sums = [float(p.grad.abs().sum().item()) for p in phi_r.parameters() if p.grad is not None]
    assert len(grad_sums) > 0 and max(grad_sums) > 0.0, "No gradient flowed to phi_r"

    print("MOSAIC-NN grad-flow smoke test: OK")


if __name__ == "__main__":
    main()

