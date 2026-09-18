"""Spiking readout block used inside the selective SSM's gate networks."""

from __future__ import annotations

import torch
import torch.nn as nn
from spikingjelly.activation_based import functional, neuron
from spikingjelly.activation_based import surrogate as sj_surrogate

__all__ = ["SpikingReadout"]


class SpikingReadout(nn.Module):
    """Linear -> LIF spiking neuron -> linear, decoded through an EMA synapse.

    This is a stateful module: call :meth:`reset` with the batch size before
    the first :meth:`forward` of a new sequence, and after every sequence
    completes.
    """

    def __init__(
        self,
        in_dim: int,
        hidden: int,
        out_dim: int,
        tau: float = 2.0,
        v_threshold: float = 1.0,
        v_reset: float = 0.0,
        syn_alpha: float = 0.8,
    ) -> None:
        super().__init__()
        self.enc = nn.Linear(in_dim, hidden, bias=True)
        self.lif = neuron.LIFNode(
            tau=tau,
            v_threshold=v_threshold,
            v_reset=v_reset,
            surrogate_function=sj_surrogate.Sigmoid(alpha=2.0),
        )
        self.dec = nn.Linear(hidden, out_dim, bias=True)
        self.syn_alpha = syn_alpha
        self.syn_state: torch.Tensor | None = None

    def reset(self, batch_size: int, device: torch.device | str | int | None = None) -> None:
        # `device if ... is not None` (not `device or ...`): device 0 is a normal,
        # common way to name a CUDA device and must not be treated as falsy.
        dev = device if device is not None else next(self.parameters()).device
        functional.reset_net(self.lif)
        self.syn_state = torch.zeros(batch_size, self.dec.out_features, device=dev)

    def _validate_state(self, batch_size: int) -> None:
        if self.syn_state is None:
            raise RuntimeError("syn_state is None. Call reset() before forward().")
        if self.syn_state.size(0) != batch_size:
            raise RuntimeError(
                f"Batch size mismatch: syn_state has {self.syn_state.size(0)} "
                f"but expected {batch_size}. Call reset() with correct batch size."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._validate_state(x.size(0))
        assert self.syn_state is not None
        z = self.enc(x)
        spk = self.lif(z)
        y = self.dec(spk)
        new_syn_state = self.syn_alpha * self.syn_state + (1 - self.syn_alpha) * y
        if torch.is_grad_enabled():
            # Training: must stay a plain reassignment so each timestep's EMA
            # state is a distinct autograd node -- see core.py's identical
            # split for the state-space recurrence for the full rationale.
            self.syn_state = new_syn_state
        else:
            # Inference: in-place so TorchScript tracing can replay this
            # mutation correctly across repeated calls to a traced graph.
            self.syn_state.copy_(new_syn_state)
        return new_syn_state
