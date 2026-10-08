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


def event_time_scale(
    activity: torch.Tensor, lo: float, hi: float, power: float = 1.0
) -> torch.Tensor:
    """Map a non-negative per-step input activity to a time scale in ``[0, 1]`` for ``time_scale=``.

    ``clip((activity - lo) / (hi - lo), 0, 1) ** power``: 0 at or below ``lo`` (no events, no time passes),
    1 at or above ``hi`` (full time step). For an event camera ``activity`` is typically the summed absolute
    feature of the window; choose ``lo``/``hi`` from the distribution of that sum over still and moving windows.
    """
    if not hi > lo:
        raise ValueError(f"need hi > lo, got lo={lo}, hi={hi}")
    return ((activity - lo) / (hi - lo)).clamp(0.0, 1.0) ** power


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
        max_seq_len: float = 784.0,
        gate_enc_gain: float = 4.0,
        gate_enc_bias: float = 1.0,
        feature_gain: float = 3.0,
        direct_gates: bool = False,
        unit_gain_state: bool = False,
    ) -> None:
        super().__init__()
        if direct_gates and feat_dim != in_dim:
            raise ValueError(
                f"direct_gates=True makes the gates read the input itself, so feat_dim must equal "
                f"in_dim ({in_dim}); got feat_dim={feat_dim}."
            )
        self.direct_gates = bool(direct_gates)
        self.unit_gain_state = bool(unit_gain_state)
        self.in_dim = in_dim
        self.N = state_dim
        self.dt_min, self.dt_max = dt_min, dt_max
        self.readout_dim = readout_dim
        self.gate_temp = gate_temp
        self.feat_dim = feat_dim

        self._init_state_matrix(max_seq_len)
        self._init_selective_b(feat_dim)
        self._init_selective_c(feat_dim, c_hidden, c_rank)

        if self.direct_gates:
            # Gates read tanh(input) with no learned bottleneck in between. The default
            # path squeezes the input through `feat_dim` numbers, which loses the
            # information the gates need when the input is high-dimensional (see README,
            # "High-dimensional inputs"). The input is expected to be normalised already
            # (SpikingSSMBlock applies a LayerNorm), so tanh keeps xmix in (-1, 1).
            self.feat = nn.Identity()
            self.x_proj = nn.Identity()
        else:
            self.feat = nn.Sequential(
                nn.Linear(in_dim, feat_dim),
                nn.SiLU(),
                nn.Linear(feat_dim, feat_dim),
                nn.SiLU(),
            )
            self.x_proj = nn.Linear(feat_dim, feat_dim, bias=True)
            with torch.no_grad():
                # PyTorch's default Linear init, compounded through feat's two
                # layers, leaves `xmix = tanh(x_proj(feat(x)))` with std ~0.2 and
                # essentially never engaging tanh's nonlinearity (measured: 0% of
                # values exceed |x|=0.9). Every downstream selective mechanism
                # (gin, dt, b_in, c_network) reads xmix, so this is the shared
                # root of why they all start with a weak signal. Scaling x_proj
                # (the last linear layer before tanh) raises xmix's std to ~0.5
                # with negligible saturation, chosen by sweeping across seeds --
                # see the README.
                self.x_proj.weight.mul_(feature_gain)
                self.x_proj.bias.mul_(feature_gain)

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
            self._warm_start_gate(self.gin, gate_enc_gain, gate_enc_bias)
            self._warm_start_gate(self.dt, gate_enc_gain, gate_enc_bias)

        # Recurrent state. Not persistent: it is batch-size dependent and must
        # be (re)created by reset_state() before use, not restored from a checkpoint.
        self.s: torch.Tensor
        self.register_buffer("s", torch.zeros(1, self.N), persistent=False)

    def _init_state_matrix(self, max_seq_len: float) -> None:
        """Log-spaced initial time constants from 1 step up to ``max_seq_len``
        steps, so the state dimensions start out covering timescales relevant
        to sequences of roughly this length. Defaults to 784 (28x28 pixels,
        the original pMNIST use case) for backward compatibility; pass the
        actual sequence length for other tasks.
        """
        taus = torch.logspace(
            start=torch.log10(torch.tensor(1.0)),
            end=torch.log10(torch.tensor(float(max_seq_len))),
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
        self.c_rank = c_rank if c_rank is not None else max(1, min(128, self.N // 2))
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

    @staticmethod
    def _warm_start_gate(readout: SpikingReadout, gain: float, bias: float) -> None:
        """Scale and shift a gate's encoder so its LIF neuron starts with a
        healthy (nonzero, non-saturated) firing rate instead of a
        guaranteed-dead one.

        PyTorch's default ``nn.Linear`` init leaves the encoder's pre-threshold
        output (std ~0.2, given this model's actual tanh-bounded feature
        scale) far below what's needed to ever cross ``v_threshold`` from a
        fresh membrane -- verified with ``four_sm.diagnostics``: a plain
        default-initialized gate fires at *exactly* 0.0 across every input,
        and different gates in the same model then escape that dead state at
        very different, slow (500-1000+ training step) rates purely through
        the surrogate gradient's off-threshold slope, since ``dec.weight``'s
        gradient is exactly zero for as long as the neuron has never spiked
        even once. ``gain``/``bias`` were chosen by sweeping across seeds to
        land reliably in a ~10-40% firing rate band (see the project README).
        """
        readout.enc.weight.mul_(gain)
        readout.enc.bias.add_(bias)

    def reset_state(self, batch_size: int, device: torch.device | str | int | None = None) -> None:
        # `device if ... is not None` (not `device or ...`): device 0 is a normal,
        # common way to name a CUDA device and must not be treated as falsy.
        dev = device if device is not None else self.s.device
        self.s = torch.zeros(batch_size, self.N, device=dev)
        self.gin.reset(batch_size, device)
        self.dt.reset(batch_size, device)

    def _discretize(self, a: torch.Tensor, dt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        phi = torch.exp(a * dt).clamp(max=1 - 1e-6)
        # Default beta = (exp(a*dt) - 1) / a ~ dt is a *sum*: at steady state the state
        # is about 1/(1 - phi) times the input, hundreds of times for slow channels.
        # unit_gain_state uses beta = 1 - phi instead, an exponential moving average
        # with unit steady-state gain.
        beta = (1.0 - phi) if self.unit_gain_state else safe_beta(a, dt)
        return phi, beta

    @staticmethod
    def _scale_dt(dt: torch.Tensor, time_scale: torch.Tensor | None) -> torch.Tensor:
        """Event-driven time: ``dt * time_scale`` with ``time_scale`` of shape ``[B]`` (or ``[B, 1]``) in ``[0, 1]``.
        ``None`` (default) leaves ``dt`` unchanged. At scale 0, ``phi = 1`` and ``beta = 0``: the state is held.
        """
        if time_scale is None:
            return dt
        return dt * time_scale.reshape(-1, 1)

    def _compute_stateless_gates(self, xmix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """B(x) and C(x): pure functions of ``xmix`` with no recurrent memory.

        Safe to evaluate for every timestep in one batched call.
        """
        b_sel = F.softplus(self.b_in(xmix))
        c_low_rank = self.c_network(xmix)
        return b_sel, c_low_rank

    def _compute_dynamic_gates(self, xmix_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """gin and dt for *one* timestep.

        ``self.gin``/``self.dt`` are stateful (``SpikingReadout`` carries LIF
        membrane potential and an EMA across calls), so this must be called
        once per timestep, in order, for the recurrence to be meaningful --
        never on a batch of timesteps flattened together.
        """
        gin = torch.sigmoid(self.gin(xmix_t) / self.gate_temp)
        dt_raw = self.dt(xmix_t)
        dt = F.softplus(dt_raw + self.dt_bias).clamp(min=self.dt_min, max=self.dt_max)
        return gin, dt

    def _step_from_precomputed(
        self,
        xmix_t: torch.Tensor,
        u_vec_t: torch.Tensor,
        b_sel_t: torch.Tensor,
        c_low_rank_t: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        time_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One recurrent update given this timestep's already-batched,
        memoryless quantities (``u_vec_t``, ``b_sel_t``, ``c_low_rank_t``,
        the shared ``a``/``b``). Used by :meth:`forward_vectorized`'s loop;
        split out mainly so it's a small, fixed-shape function callers can
        wrap in ``torch.compile`` for a large speedup -- profiling shows
        forward_vectorized spends >99% of its time in this loop (the
        stateful gates can't be batched across time), and compiling just
        this method (not the whole loop -- torch.compile unrolling hundreds
        of iterations is impractically slow to trace) measured a ~3.6x
        speedup at T=784 with negligible one-time compile cost. See the
        README for a usage example.
        """
        gin_t, dt_t = self._compute_dynamic_gates(xmix_t)
        phi_t, beta_t = self._discretize(a, self._scale_dt(dt_t, time_scale))
        Bx_t = b * b_sel_t * gin_t
        inj_t = beta_t * (Bx_t * u_vec_t)
        new_s = phi_t * self.s + inj_t
        if torch.is_grad_enabled():
            # Training (forward_vectorized's BPTT loop): each timestep's
            # state must stay a distinct autograd node, so this has to
            # remain a plain reassignment -- an in-place buffer write here
            # would corrupt the saved-tensor graph earlier timesteps'
            # gradients depend on. Unchanged from before this method grew a
            # real-time step() caller.
            self.s = new_s
        else:
            # Inference (this class's step(), always called under
            # torch.no_grad()): write into the registered buffer in place
            # instead, so TorchScript tracing can see this as a genuine
            # buffer mutation rather than a Python-level rebind it can't
            # reliably replay across repeated calls to a traced graph --
            # verified against forward_vectorized/step() disagreeing by
            # ~2e-3 and growing before this fix; see
            # tests/test_core.py::test_conv_step_is_traceable_and_correct.
            self.s.copy_(new_s)
        c_intermediate = torch.matmul(new_s, self.c_proj_left)
        return torch.matmul(c_intermediate * c_low_rank_t, self.c_proj_right)

    def step(
        self, x_t: torch.Tensor, u_t: torch.Tensor, time_scale: torch.Tensor | None = None
    ) -> torch.Tensor:
        """One recurrent update. ``x_t``/``u_t``: ``[B, in_dim]`` -> ``[B, readout_dim]``.

        ``time_scale`` (optional, ``[B]`` in ``[0, 1]``): fraction of a time step that elapses; see
        :func:`event_time_scale`. ``None`` keeps the previous behaviour."""
        a = -torch.exp(self.logA)
        f = self.feat(x_t)
        xmix = torch.tanh(self.x_proj(f))

        gin, dt = self._compute_dynamic_gates(xmix)
        b_sel, c_low_rank = self._compute_stateless_gates(xmix)
        phi, beta = self._discretize(a, self._scale_dt(dt, time_scale))

        u_vec = self.u_proj(u_t)
        b = self.b.unsqueeze(0).expand_as(beta)
        Bx = b * b_sel * gin
        inj = beta * (Bx * u_vec)

        new_s = phi * self.s + inj
        if torch.is_grad_enabled():
            # Training: plain reassignment, each timestep a distinct
            # autograd node -- see _step_from_precomputed's identical split
            # for the full rationale (this method predates that one and
            # duplicates its recurrence for the no-conv case).
            self.s = new_s
        else:
            # Inference: in-place buffer write, trace-replay-safe.
            self.s.copy_(new_s)
        return torch.matmul(torch.matmul(new_s, self.c_proj_left) * c_low_rank, self.c_proj_right)

    def forward_vectorized(
        self, seq: torch.Tensor, time_scale: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Whole-sequence forward pass, equivalent to calling :meth:`step` ``T`` times.

        The memoryless parts (feature extraction, B(x), C(x)) are evaluated
        for the whole sequence in one batched call. The spiking gates
        (``gin``, ``dt``) carry state across time, so they are advanced one
        timestep at a time -- exactly as :meth:`step` does -- which is what
        makes the two methods numerically equivalent. Call :meth:`reset_state`
        with this sequence's batch size before calling this method, same as
        for :meth:`step`.

        Args:
            seq: ``[T, B, in_dim]`` input sequence.
            time_scale: optional ``[T, B]`` in ``[0, 1]``, per-step fraction of a time step (see
                :func:`event_time_scale`).
        Returns:
            ``[T, B, readout_dim]`` output sequence.
        """
        T, B, D = seq.shape
        device = seq.device
        seq_flat = seq.reshape(-1, D)

        with torch.autocast(device_type=device.type, enabled=False):
            f_all = self.feat(seq_flat.float())
            xmix_all = torch.tanh(self.x_proj(f_all)).reshape(T, B, self.feat_dim)
            b_sel_all, c_low_rank_all = self._compute_stateless_gates(
                xmix_all.reshape(-1, self.feat_dim)
            )
            b_sel_all = b_sel_all.reshape(T, B, self.N)
            c_low_rank_all = c_low_rank_all.reshape(T, B, self.c_rank)

        a = -torch.exp(self.logA)
        u_vec_all = self.u_proj(seq_flat).reshape(T, B, self.N)
        b = self.b.view(1, -1)

        outputs = torch.empty(T, B, self.readout_dim, device=device, dtype=seq.dtype)
        for t in range(T):
            outputs[t] = self._step_from_precomputed(
                xmix_all[t],
                u_vec_all[t],
                b_sel_all[t],
                c_low_rank_all[t],
                a,
                b,
                None if time_scale is None else time_scale[t],
            )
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
        max_seq_len: float = 784.0,
        gate_enc_gain: float = 4.0,
        gate_enc_bias: float = 1.0,
        feature_gain: float = 3.0,
        direct_gates: bool = False,
        unit_gain_state: bool = False,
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
            max_seq_len=max_seq_len,
            gate_enc_gain=gate_enc_gain,
            gate_enc_bias=gate_enc_bias,
            feature_gain=feature_gain,
            direct_gates=direct_gates,
            unit_gain_state=unit_gain_state,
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
                self._warm_start_gate(self.z_gate, gate_enc_gain, gate_enc_bias)

        # Registered (not just a plain attribute) so step()'s in-place
        # updates are genuine buffer mutations, not Python-level rebinds --
        # see step()'s docstring. Placeholder shape/device; reset_state()
        # replaces it wholesale each episode (batch size varies call to
        # call, same as the base class already does for self.s), so this
        # initial values never actually get read.
        self.register_buffer("_conv_buf", torch.zeros(1, in_dim, conv_kernel), persistent=False)

    def reset_state(self, batch_size: int, device: torch.device | str | int | None = None) -> None:
        super().reset_state(batch_size, device)
        if self.use_z_gate:
            self.z_gate.reset(batch_size, device)
        dev = device if device is not None else self.s.device
        # Rolling buffer for the causal conv's receptive field: the last
        # `conv_kernel` raw inputs, oldest first. Zero-initialized so the
        # first real tick sees the same left-zero-padding forward_vectorized
        # uses for t < conv_kernel - 1. [B, in_dim, conv_kernel] layout
        # matches conv1d's expected (B, C, L) input directly.
        self._conv_buf = torch.zeros(batch_size, self.in_dim, self.conv_kernel, device=dev)

    def step(
        self, x_t: torch.Tensor, u_t: torch.Tensor, time_scale: torch.Tensor | None = None
    ) -> torch.Tensor:
        """One real-time recurrent update. ``x_t``/``u_t``: ``[B, in_dim]`` ->
        ``[B, readout_dim]``. O(1) in wall-clock cost regardless of how much
        history has already been seen -- unlike :meth:`forward_vectorized`,
        which recomputes the whole window on every call. Call
        :meth:`reset_state` once per episode (not once per tick) before the
        first call.

        Maintains a small rolling buffer of the last ``conv_kernel`` raw
        inputs instead of forward_vectorized's whole-sequence conv, so this
        method needs the same O(1)-per-tick property that made this class's
        step() unimplemented before: the conv's causal receptive field is
        bounded (``conv_kernel`` steps), not the whole history, so it doesn't
        actually require a growing window -- only forward_vectorized's
        batched-training convenience made it look that way. Verified to match
        forward_vectorized exactly (not an approximation): see
        ``tests/test_core.py::test_conv_step_matches_forward_vectorized*``.

        As in :meth:`forward_vectorized`, ``u_t`` (the injection signal) is
        read directly, un-convolved -- only ``x_t`` (what the gates see)
        goes through the conv.
        """
        # step() is inference-only (never called from forward_vectorized's
        # training loop), so this buffer's update can always be in-place --
        # no grad-mode conditional needed here, unlike self.s/syn_state.
        new_conv_buf = torch.cat([self._conv_buf[:, :, 1:], x_t.unsqueeze(-1)], dim=-1)
        self._conv_buf.copy_(new_conv_buf)
        # Valid (unpadded) conv over the exact conv_kernel-length window --
        # mathematically identical to one output position of
        # forward_vectorized's padded-then-truncated batch conv (see the
        # module docstring in the changelog for the derivation), just
        # computed from a maintained window instead of the whole sequence.
        x_conv_t = F.conv1d(
            new_conv_buf, self.conv1d.weight, self.conv1d.bias, groups=self.in_dim
        ).squeeze(-1)  # [B, in_dim]

        f_t = self.feat(x_conv_t)
        xmix_t = torch.tanh(self.x_proj(f_t))
        b_sel_t, c_low_rank_t = self._compute_stateless_gates(xmix_t)
        a = -torch.exp(self.logA)
        u_vec_t = self.u_proj(u_t)
        b = self.b.view(1, -1)
        return self._step_from_precomputed(xmix_t, u_vec_t, b_sel_t, c_low_rank_t, a, b, time_scale)

    def forward_vectorized(
        self, seq: torch.Tensor, time_scale: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Whole-sequence forward pass; see :meth:`SelectiveSSMSpiking.forward_vectorized`
        for why the spiking gates are advanced one timestep at a time.

        Args:
            seq: ``[T, B, in_dim]`` input sequence.
            time_scale: optional ``[T, B]`` in ``[0, 1]``; see :func:`event_time_scale`.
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
            xmix_all = torch.tanh(self.x_proj(f_all)).reshape(T, B, self.feat_dim)
            b_sel_all, c_low_rank_all = self._compute_stateless_gates(
                xmix_all.reshape(-1, self.feat_dim)
            )
            b_sel_all = b_sel_all.reshape(T, B, self.N)
            c_low_rank_all = c_low_rank_all.reshape(T, B, self.c_rank)

        a = -torch.exp(self.logA)
        # Injection uses the *original* (non-convolved) sequence; the conv only
        # shapes what the gates see.
        u_vec_all = self.u_proj(seq.reshape(-1, D)).reshape(T, B, self.N)
        b = self.b.view(1, -1)

        outputs = torch.empty(T, B, self.readout_dim, device=device, dtype=seq.dtype)
        for t in range(T):
            outputs[t] = self._step_from_precomputed(
                xmix_all[t],
                u_vec_all[t],
                b_sel_all[t],
                c_low_rank_all[t],
                a,
                b,
                None if time_scale is None else time_scale[t],
            )
        return outputs

    def _step_from_precomputed(
        self,
        xmix_t: torch.Tensor,
        u_vec_t: torch.Tensor,
        b_sel_t: torch.Tensor,
        c_low_rank_t: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        time_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        y_t = super()._step_from_precomputed(
            xmix_t, u_vec_t, b_sel_t, c_low_rank_t, a, b, time_scale
        )
        if self.use_z_gate:
            z_t = torch.sigmoid(self.z_gate(xmix_t) / self.gate_temp)
            y_t = y_t * z_t
        return y_t
