"""Numerically stable scalar helpers shared by the SSM core."""

from __future__ import annotations

import torch

__all__ = ["softplus_inv", "safe_beta"]


def softplus_inv(y: torch.Tensor) -> torch.Tensor:
    """Inverse of ``F.softplus``: returns ``x`` such that ``softplus(x) == y``.

    Uses ``log(-expm1(-y))`` rather than the algebraically equivalent
    ``log1p(-exp(-y))``: for small ``y``, ``exp(-y)`` rounds to exactly 1.0
    in float32 (since ``y`` is below machine epsilon), which sends
    ``log1p(-1) = -inf``. ``expm1`` is specifically accurate for small
    arguments and avoids that cancellation.
    """
    eps = 1e-8
    y = torch.clamp(y, min=eps)
    return y + torch.log(-torch.expm1(-y))


def safe_beta(a: torch.Tensor, dt: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Stable discretization coefficient ``beta = (exp(a*dt) - 1) / a``.

    Falls back to ``beta ~= dt`` (the L'Hopital limit) where ``a`` is close to
    zero, avoiding division by a near-zero denominator.
    """
    x = a * dt
    num = torch.expm1(x)
    den = torch.where(torch.abs(a) < eps, torch.ones_like(a), a)
    beta = num / den
    return torch.where(torch.abs(a) < eps, dt, beta)
