"""Detect spiking-gate activity collapse: dead (rate ~ 0) or saturated (rate ~ 1)
LIF neurons in a model's SpikingReadout gates (gin, dt, z_gate, ...).

Either extreme destroys the "selective" property of the model: a dead gate's
SpikingReadout output freezes at a constant (its raw spike is always 0, so
the EMA collapses toward dec.bias regardless of input); a saturated one is
just as input-independent from the other side.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn

from .readout import SpikingReadout

__all__ = ["GateActivity", "measure_gate_activity", "assert_no_collapse"]


@dataclass
class GateActivity:
    """Firing-rate summary for one SpikingReadout gate found in a model."""

    name: str
    firing_rate: float
    num_spikes_observed: int
    is_dead: bool
    is_saturated: bool


def measure_gate_activity(
    model: nn.Module,
    run: Callable[[], object],
    dead_threshold: float = 0.01,
    saturated_threshold: float = 0.99,
) -> list[GateActivity]:
    """Run ``run()`` once and report the firing rate of every ``SpikingReadout``
    gate inside ``model``, at any depth (``gin``, ``dt``, an optional
    ``z_gate``, ... found via ``model.named_modules()``).

    Args:
        model: any module containing one or more ``SpikingReadout`` gates
            (``SelectiveSSMSpiking``, ``SelectiveSSMSpikingWithConv``,
            ``SpikingSSMBlock``, ``StackedSpikingSSM``, or a user model built
            on top of them).
        run: performs exactly one forward pass of ``model``. Takes no
            arguments and its return value is ignored -- this function only
            observes spikes via a forward hook, it doesn't drive the model
            itself, since the right way to invoke a bare ``SelectiveSSMSpiking``
            (``step()`` vs ``forward_vectorized()``) versus a ``StackedSpikingSSM``
            differs, and callers may want to control ``reset_state()``,
            ``torch.no_grad()``, or ``model.eval()`` around the call themselves.
        dead_threshold: a gate firing below this rate is flagged ``is_dead``.
        saturated_threshold: a gate firing above this rate is flagged
            ``is_saturated``.

    Returns:
        One :class:`GateActivity` per gate found, sorted by name. Empty if
        ``model`` contains no ``SpikingReadout`` submodules.
    """
    spikes: dict[str, list[torch.Tensor]] = {}
    handles = []

    def make_hook(name: str) -> Callable[[nn.Module, tuple, torch.Tensor], None]:
        def hook(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
            spikes.setdefault(name, []).append(output.detach())

        return hook

    for name, module in model.named_modules():
        if isinstance(module, SpikingReadout):
            handles.append(module.lif.register_forward_hook(make_hook(name)))

    if not handles:
        return []

    try:
        run()
    finally:
        for handle in handles:
            handle.remove()

    results = []
    for name, tensors in spikes.items():
        all_spikes = torch.cat([t.reshape(-1) for t in tensors])
        rate = all_spikes.mean().item()
        results.append(
            GateActivity(
                name=name,
                firing_rate=rate,
                num_spikes_observed=all_spikes.numel(),
                is_dead=rate < dead_threshold,
                is_saturated=rate > saturated_threshold,
            )
        )
    return sorted(results, key=lambda r: r.name)


def assert_no_collapse(activities: list[GateActivity]) -> None:
    """Raise ``AssertionError`` with a readable report if any gate in
    ``activities`` (from :func:`measure_gate_activity`) is dead or saturated.
    """
    dead = [a.name for a in activities if a.is_dead]
    saturated = [a.name for a in activities if a.is_saturated]
    problems = []
    if dead:
        problems.append(f"dead gates (firing rate < threshold, effectively silent): {dead}")
    if saturated:
        problems.append(
            f"saturated gates (firing rate > threshold, firing every step): {saturated}"
        )
    if problems:
        rates = {a.name: round(a.firing_rate, 4) for a in activities}
        raise AssertionError(
            "Spiking activity collapse detected -- " + "; ".join(problems) + f". Rates: {rates}"
        )
