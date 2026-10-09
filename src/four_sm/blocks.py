"""Multi-layer stacked selective SSM."""

from __future__ import annotations

from typing import Iterator, cast

import torch
import torch.nn as nn

from .core import SelectiveSSMSpikingWithConv

__all__ = ["SpikingSSMBlock", "StackedSpikingSSM"]


class SpikingSSMBlock(nn.Module):
    """Pre-norm residual wrapper around one :class:`SelectiveSSMSpikingWithConv`.

    Opt-in options (all default to the original behaviour): ``direct_gates`` (gates read the
    normalised input instead of the ``feat_dim`` bottleneck; needs ``feat_dim == d_model``),
    ``unit_gain_state`` (state is a moving average, ``beta = 1 - phi``, instead of a sum), and
    ``residual=False`` (the block returns only the SSM branch, with no bypass of the input).
    """

    def __init__(
        self,
        d_model: int,
        state_dim: int,
        gate_hidden: int = 128,
        dt_min: float = 1e-3,
        dt_max: float = 0.2,
        feat_dim: int = 16,
        syn_alpha: float = 0.8,
        gate_temp: float = 1.0,
        lif_tau: float = 2.0,
        lif_v_threshold: float = 1.0,
        lif_v_reset: float = 0.0,
        c_hidden: int = 64,
        c_rank: int | None = None,
        conv_kernel: int = 4,
        dropout: float = 0.1,
        use_z_gate: bool = False,
        max_seq_len: float = 784.0,
        gate_enc_gain: float = 4.0,
        gate_enc_bias: float = 1.0,
        feature_gain: float = 3.0,
        direct_gates: bool = False,
        unit_gain_state: bool = False,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = SelectiveSSMSpikingWithConv(
            in_dim=d_model,
            state_dim=state_dim,
            gate_hidden=gate_hidden,
            dt_min=dt_min,
            dt_max=dt_max,
            readout_dim=d_model,  # same dim in/out so the residual add is valid
            feat_dim=feat_dim,
            syn_alpha=syn_alpha,
            gate_temp=gate_temp,
            lif_tau=lif_tau,
            lif_v_threshold=lif_v_threshold,
            lif_v_reset=lif_v_reset,
            c_hidden=c_hidden,
            c_rank=c_rank,
            conv_kernel=conv_kernel,
            use_z_gate=use_z_gate,
            max_seq_len=max_seq_len,
            gate_enc_gain=gate_enc_gain,
            gate_enc_bias=gate_enc_bias,
            feature_gain=feature_gain,
            direct_gates=direct_gates,
            unit_gain_state=unit_gain_state,
        )
        self.use_residual = bool(residual)
        self.dropout = nn.Dropout(dropout)

    def reset_state(self, batch_size: int, device: torch.device | str | int | None = None) -> None:
        self.ssm.reset_state(batch_size, device)

    def forward(self, x: torch.Tensor, time_scale: torch.Tensor | None = None) -> torch.Tensor:
        """``x``: ``[T, B, d_model]`` -> ``[T, B, d_model]``. ``time_scale``: optional ``[T, B]`` in ``[0, 1]``
        (event-driven time, see :func:`four_sm.event_time_scale`)."""
        x_ssm = self.dropout(self.ssm.forward_vectorized(self.norm(x), time_scale))
        return x + x_ssm if self.use_residual else x_ssm

    def step(self, x_t: torch.Tensor, time_scale: torch.Tensor | None = None) -> torch.Tensor:
        """``x_t``: ``[B, d_model]`` -> ``[B, d_model]``. ``time_scale``: optional ``[B]`` in ``[0, 1]``. O(1) real-time
        counterpart to :meth:`forward` -- see
        :meth:`SelectiveSSMSpikingWithConv.step`. Call :meth:`reset_state`
        once per episode (not once per tick) before the first call.
        Dropout must be off (``.eval()``) for this to agree with
        ``forward()``: :class:`nn.Dropout` samples an independent mask per
        call, so per-tick calls and one batched call over the same steps
        only match deterministically when dropout is a no-op, same as any
        other eval-vs-train distinction in this codebase."""
        normed_t = self.norm(x_t)
        x_ssm = self.dropout(self.ssm.step(normed_t, normed_t, time_scale))
        return x_t + x_ssm if self.use_residual else x_ssm


class StackedSpikingSSM(nn.Module):
    """Stack of :class:`SpikingSSMBlock` layers with a scalar input projection.

    Maps a scalar sequence (e.g. one pixel per timestep) up to ``d_model``,
    runs it through ``n_layers`` residual SSM blocks, and returns the
    per-timestep ``d_model``-dim hidden sequence (no classification head).
    """

    def __init__(
        self,
        n_layers: int = 4,
        d_model: int = 128,
        state_dim: int = 256,
        gate_hidden: int = 128,
        dt_min: float = 1e-3,
        dt_max: float = 0.2,
        feat_dim: int = 16,
        syn_alpha: float = 0.8,
        gate_temp: float = 1.0,
        lif_tau: float = 2.0,
        lif_v_threshold: float = 1.0,
        lif_v_reset: float = 0.0,
        c_hidden: int = 64,
        c_rank: int | None = None,
        conv_kernel: int = 4,
        dropout: float = 0.1,
        use_z_gate: bool = False,
        max_seq_len: float = 784.0,
        gate_enc_gain: float = 4.0,
        gate_enc_bias: float = 1.0,
        feature_gain: float = 3.0,
        direct_gates: bool = False,
        unit_gain_state: bool = False,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers

        self.input_proj = nn.Linear(1, d_model)
        self.layers = nn.ModuleList(
            [
                SpikingSSMBlock(
                    d_model=d_model,
                    state_dim=state_dim,
                    gate_hidden=gate_hidden,
                    dt_min=dt_min,
                    dt_max=dt_max,
                    feat_dim=feat_dim,
                    syn_alpha=syn_alpha,
                    gate_temp=gate_temp,
                    lif_tau=lif_tau,
                    lif_v_threshold=lif_v_threshold,
                    lif_v_reset=lif_v_reset,
                    c_hidden=c_hidden,
                    c_rank=c_rank,
                    conv_kernel=conv_kernel,
                    dropout=dropout,
                    use_z_gate=use_z_gate,
                    max_seq_len=max_seq_len,
                    gate_enc_gain=gate_enc_gain,
                    gate_enc_bias=gate_enc_bias,
                    feature_gain=feature_gain,
                    direct_gates=direct_gates,
                    unit_gain_state=unit_gain_state,
                    residual=residual,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)

    def _typed_layers(self) -> Iterator[SpikingSSMBlock]:
        # nn.ModuleList iterates as plain nn.Module for the type checker;
        # every element is actually a SpikingSSMBlock (built above).
        return cast(Iterator[SpikingSSMBlock], iter(self.layers))

    def reset_state(self, batch_size: int, device: torch.device | str | int | None = None) -> None:
        for layer in self._typed_layers():
            layer.reset_state(batch_size, device)

    def forward_vectorized(
        self, seq: torch.Tensor, time_scale: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``seq``: ``[T, B, 1]`` raw scalar sequence -> ``[T, B, d_model]``. ``time_scale``: optional ``[T, B]``
        in ``[0, 1]``, applied to every layer."""
        x = self.input_proj(seq)
        for layer in self._typed_layers():
            x = layer(x, time_scale)
        return self.final_norm(x)
