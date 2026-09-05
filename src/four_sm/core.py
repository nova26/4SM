"""Selective diagonal SSM core with spiking gates.

``SelectiveSSMSpiking`` is a Mamba-style *selective* state space model: the
timestep (Delta t), input scaling B(x), and low-rank readout C(x) are all
input-dependent, and the gates producing them are implemented as spiking
(LIF) neurons rather than plain MLPs.

``SelectiveSSMSpikingWithConv`` adds a causal depthwise temporal convolution
ahead of the gates (so gating decisions see a local window instead of a
single timestep) and an optional Mamba-style output gate.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .functional import safe_beta, softplus_inv
from .readout import SpikingReadout

__all__ = ["SelectiveSSMSpiking", "SelectiveSSMSpikingWithConv"]


class SelectiveSSMSpiking(nn.Module):
    """Selective diagonal SSM core.

    Recurrence (see the project README for the full derivation)::

        s_t = phi(dt) * s_{t-1} + beta(dt) * (B(x_t) * (W_u u_t))
        y_t = C(x_t) @ s_t

    The diagonal state matrix A is parameterized as ``A = -exp(logA)`` so its
    eigenvalues are always strictly negative (stable).
    """

    def __init__(
        self,
        in_dim: int,
        state_dim: int,
        gate_hidden: int = 128,
        dt_min: float = 1e-3,
        dt_max: float = 0.2,
        readout_dim: int = 64,
        feat_dim: int = 16,
        syn_alpha: float = 0.8,
        gate_temp: float = 1.0,
        lif_tau: float = 2.0,
        lif_v_threshold: float = 1.0,
        lif_v_reset: float = 0.0,
        c_hidden: int = 64,
        c_rank: int | None = None,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.N = state_dim
        self.dt_min, self.dt_max = dt_min, dt_max
        self.readout_dim = readout_dim
        self.gate_temp = gate_temp
        self.feat_dim = feat_dim

        self._init_state_matrix()
        self._init_selective_b(feat_dim)
        self._init_selective_c(feat_dim, c_hidden, c_rank)

        self.feat = nn.Sequential(
            nn.Linear(in_dim, feat_dim),
            nn.SiLU(),
            nn.Linear(feat_dim, feat_dim),
            nn.SiLU(),
        )
        self.x_proj = nn.Linear(feat_dim, feat_dim, bias=True)

        self.gin = SpikingReadout(
            feat_dim,
            gate_hidden,
            1,
            tau=lif_tau,
            v_threshold=lif_v_threshold,
            v_reset=lif_v_reset,
            syn_alpha=syn_alpha,
        )
        self.dt = SpikingReadout(
            feat_dim,
            gate_hidden,
            self.N,
            tau=lif_tau,
            v_threshold=lif_v_threshold,
            v_reset=lif_v_reset,
            syn_alpha=syn_alpha,
        )
        dt_target = float((dt_min + dt_max) / 2.0)
        self.dt_bias = nn.Parameter(softplus_inv(torch.tensor(dt_target)).repeat(self.N))

        self.u_proj = nn.Linear(in_dim, self.N, bias=True)

        with torch.no_grad():
            nn.init.constant_(self.gin.dec.bias, 0.0)
            nn.init.constant_(self.dt.dec.bias, 0.0)

        # Recurrent state. Not persistent: it is batch-size dependent and must
        # be (re)created by reset_state() before use, not restored from a checkpoint.
        self.s: torch.Tensor
        self.register_buffer("s", torch.zeros(1, self.N), persistent=False)

    def _init_state_matrix(self) -> None:
        taus = torch.logspace(
            start=torch.log10(torch.tensor(1.0)),
            end=torch.log10(torch.tensor(784.0)),
            steps=self.N,
        )
        lambdas = torch.clamp(-1.0 / taus, max=-1e-4)
        a_mag = torch.clamp(-lambdas, min=1e-6)
        self.logA = nn.Parameter(torch.log(a_mag))

    def _init_selective_b(self, feat_dim: int) -> None:
        self.b = nn.Parameter(torch.ones(self.N))
        self.b_in = nn.Linear(feat_dim, self.N, bias=True)
        with torch.no_grad():
            nn.init.zeros_(self.b_in.weight)
            # softplus(bias) ~= 1.0 so B(x) starts as a no-op scale factor.
            nn.init.constant_(self.b_in.bias, float(softplus_inv(torch.tensor(1.0))))

    def _init_selective_c(self, feat_dim: int, c_hidden: int, c_rank: int | None) -> None:
        self.c_rank = c_rank if c_rank is not None else min(128, self.N // 2)
        self.c_network = nn.Sequential(
            nn.Linear(feat_dim, c_hidden, bias=True),
            nn.LayerNorm(c_hidden),
            nn.SiLU(),
            nn.Linear(c_hidden, self.c_rank, bias=True),
            nn.Tanh(),
        )
        self.c_proj_left = nn.Parameter(torch.randn(self.N, self.c_rank) * 0.1)
        self.c_proj_right = nn.Parameter(torch.randn(self.c_rank, self.readout_dim) * 0.1)
        with torch.no_grad():
            last_linear = self.c_network[3]
            assert isinstance(last_linear, nn.Linear)
            nn.init.normal_(last_linear.weight, std=1.0 / math.sqrt(self.c_rank))
            nn.init.zeros_(last_linear.bias)

    def reset_state(self, batch_size: int, device: torch.device | str | None = None) -> None:
        self.s = torch.zeros(batch_size, self.N, device=device or self.s.device)
        self.gin.reset(batch_size, device)
        self.dt.reset(batch_size, device)

    def _discretize(self, a: torch.Tensor, dt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        phi = torch.exp(a * dt).clamp(max=1 - 1e-6)
        beta = safe_beta(a, dt)
        return phi, beta

    def _compute_gates(
        self, xmix: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Shared gate computation for a batch of (already feature-mixed) inputs."""
        gin = torch.sigmoid(self.gin(xmix) / self.gate_temp)
        dt_raw = self.dt(xmix)
        dt = F.softplus(dt_raw + self.dt_bias).clamp(min=self.dt_min, max=self.dt_max)
        b_sel = F.softplus(self.b_in(xmix))
        c_low_rank = self.c_network(xmix)
        return gin, dt, b_sel, c_low_rank

    def step(self, x_t: torch.Tensor, u_t: torch.Tensor) -> torch.Tensor:
        """One recurrent update. ``x_t``/``u_t``: ``[B, in_dim]`` -> ``[B, readout_dim]``."""
        a = -torch.exp(self.logA)
        f = self.feat(x_t)
        xmix = torch.tanh(self.x_proj(f))

        gin, dt, b_sel, c_low_rank = self._compute_gates(xmix)
        phi, beta = self._discretize(a, dt)

        u_vec = self.u_proj(u_t)
        b = self.b.unsqueeze(0).expand_as(beta)
        Bx = b * b_sel * gin
        inj = beta * (Bx * u_vec)

        self.s = phi * self.s + inj
        return torch.matmul(torch.matmul(self.s, self.c_proj_left) * c_low_rank, self.c_proj_right)

    def forward_vectorized(self, seq: torch.Tensor) -> torch.Tensor:
        """Vectorized forward pass for a whole sequence.

        Args:
            seq: ``[T, B, in_dim]`` input sequence.
        Returns:
            ``[T, B, readout_dim]`` output sequence.
        """
        T, B, D = seq.shape
        device = seq.device
        seq_flat = seq.reshape(-1, D)

        with torch.autocast(device_type=device.type, enabled=False):
            f_all = self.feat(seq_flat.float())
            xmix_all = torch.tanh(self.x_proj(f_all))

            self.gin.reset(T * B, device)
            self.dt.reset(T * B, device)
            gin_all, dt_all, b_sel_all, c_low_rank_all = self._compute_gates(xmix_all)
            gin_all = gin_all.reshape(T, B, 1)
            dt_all = dt_all.reshape(T, B, self.N)
            b_sel_all = b_sel_all.reshape(T, B, self.N)
            c_low_rank_all = c_low_rank_all.reshape(T, B, self.c_rank)

        a = -torch.exp(self.logA)
        phi_all, beta_all = self._discretize(a.view(1, 1, -1), dt_all)

        u_vec_all = self.u_proj(seq_flat).reshape(T, B, self.N)
        b = self.b.view(1, 1, -1)
        Bx_all = b * b_sel_all * gin_all
        inj_all = beta_all * (Bx_all * u_vec_all)

        outputs = torch.empty(T, B, self.readout_dim, device=device, dtype=seq.dtype)
        for t in range(T):
            self.s = phi_all[t] * self.s + inj_all[t]
            c_intermediate = torch.matmul(self.s, self.c_proj_left)
            outputs[t] = torch.matmul(c_intermediate * c_low_rank_all[t], self.c_proj_right)
        return outputs


class SelectiveSSMSpikingWithConv(SelectiveSSMSpiking):
    """``SelectiveSSMSpiking`` with a causal depthwise conv ahead of the gates,
    plus an optional Mamba-style output (z) gate.

    This is the block used inside :class:`~four_sm.blocks.StackedSpikingSSM`.
    """

    def __init__(
        self,
        in_dim: int,
        state_dim: int,
        gate_hidden: int = 128,
        dt_min: float = 1e-3,
        dt_max: float = 0.2,
        readout_dim: int = 64,
        feat_dim: int = 16,
        syn_alpha: float = 0.8,
        gate_temp: float = 1.0,
        lif_tau: float = 2.0,
        lif_v_threshold: float = 1.0,
        lif_v_reset: float = 0.0,
        c_hidden: int = 64,
        c_rank: int | None = None,
        conv_kernel: int = 4,
        use_z_gate: bool = False,
    ) -> None:
        super().__init__(
            in_dim=in_dim,
            state_dim=state_dim,
            gate_hidden=gate_hidden,
            dt_min=dt_min,
            dt_max=dt_max,
            readout_dim=readout_dim,
            feat_dim=feat_dim,
            syn_alpha=syn_alpha,
            gate_temp=gate_temp,
            lif_tau=lif_tau,
            lif_v_threshold=lif_v_threshold,
            lif_v_reset=lif_v_reset,
            c_hidden=c_hidden,
            c_rank=c_rank,
        )
        self.conv_kernel = conv_kernel
        self.use_z_gate = use_z_gate
        self.conv1d = nn.Conv1d(
            in_channels=in_dim,
            out_channels=in_dim,
            kernel_size=conv_kernel,
            groups=in_dim,
            padding=conv_kernel - 1,  # causal: trim the trailing overhang after conv
            bias=True,
        )
        if self.use_z_gate:
            self.z_gate = SpikingReadout(
                feat_dim,
                gate_hidden,
                readout_dim,
                tau=lif_tau,
                v_threshold=lif_v_threshold,
                v_reset=lif_v_reset,
                syn_alpha=syn_alpha,
            )
            with torch.no_grad():
                nn.init.constant_(self.z_gate.dec.bias, 0.0)

    def reset_state(self, batch_size: int, device: torch.device | str | None = None) -> None:
        super().reset_state(batch_size, device)
        if self.use_z_gate:
            self.z_gate.reset(batch_size, device)

    def step(self, x_t: torch.Tensor, u_t: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "SelectiveSSMSpikingWithConv requires a temporal window for its causal "
            "conv and only supports forward_vectorized(); use SelectiveSSMSpiking "
            "for single-step recurrent inference."
        )

    def forward_vectorized(self, seq: torch.Tensor) -> torch.Tensor:
        """
        Args:
            seq: ``[T, B, in_dim]`` input sequence.
        Returns:
            ``[T, B, readout_dim]`` output sequence.
        """
        T, B, D = seq.shape
        device = seq.device

        seq_for_conv = seq.permute(1, 2, 0)  # [B, in_dim, T]
        seq_conv = self.conv1d(seq_for_conv)[:, :, :T].permute(2, 0, 1)  # [T, B, in_dim]
        seq_flat = seq_conv.reshape(-1, D)

        with torch.autocast(device_type=device.type, enabled=False):
            f_all = self.feat(seq_flat.float())
            xmix_all = torch.tanh(self.x_proj(f_all))

            self.gin.reset(T * B, device)
            self.dt.reset(T * B, device)
            gin_all, dt_all, b_sel_all, c_low_rank_all = self._compute_gates(xmix_all)
            gin_all = gin_all.reshape(T, B, 1)
            dt_all = dt_all.reshape(T, B, self.N)
            b_sel_all = b_sel_all.reshape(T, B, self.N)
            c_low_rank_all = c_low_rank_all.reshape(T, B, self.c_rank)

            if self.use_z_gate:
                self.z_gate.reset(T * B, device)
                z_all = torch.sigmoid(
                    self.z_gate(xmix_all).reshape(T, B, self.readout_dim) / self.gate_temp
                )

        a = -torch.exp(self.logA)
        phi_all, beta_all = self._discretize(a.view(1, 1, -1), dt_all)

        # Injection uses the *original* (non-convolved) sequence; the conv only
        # shapes what the gates see.
        u_vec_all = self.u_proj(seq.reshape(-1, D)).reshape(T, B, self.N)
        b = self.b.view(1, 1, -1)
        Bx_all = b * b_sel_all * gin_all
        inj_all = beta_all * (Bx_all * u_vec_all)

        outputs = torch.empty(T, B, self.readout_dim, device=device, dtype=seq.dtype)
        for t in range(T):
            self.s = phi_all[t] * self.s + inj_all[t]
            c_intermediate = torch.matmul(self.s, self.c_proj_left)
            y_t = torch.matmul(c_intermediate * c_low_rank_all[t], self.c_proj_right)
            if self.use_z_gate:
                y_t = y_t * z_all[t]
            outputs[t] = y_t
        return outputs
