"""S4M (canonical four_sm, github.com/nova26/4SM) vs LSTM vs MLP on the TU
Delft real-flight attitude-estimation task. Same shared-front-end discipline
as event-ssm-edge: matched d_model/param budget across learned arms, only the
temporal core differs. No image encoder needed here -- the observation is
already a plain 6-vector (gyro xyz + acc xyz), so this mirrors event-ssm-
edge's original pose-input filter_heads.py, not filter_heads_event.py, but
uses four_sm directly (the canonical package) rather than the old ad-hoc
local SpikingSSMBlock copy filter_heads.py still imports.

All three take obs_hist -> pred_attitude:
    obs_hist: (B, H, 6)  scaled [gyro.xyz, acc.xyz]
    returns:  (B, 2)     estimated [pitch, roll] at the window's last step

MLPFilter only reads the most recent observation, regardless of H -- the
no-memory control, flat vs. context length by construction.
"""
from __future__ import annotations

import torch
import torch.nn as nn

import four_sm


class MLPFilter(nn.Module):
    def __init__(self, obs_dim: int = 6, out_dim: int = 2,
                 d_model: int = 64, mlp_hidden: int = 224, dropout: float = 0.1):
        super().__init__()
        self.obs_proj = nn.Linear(obs_dim, d_model)
        self.core = nn.Sequential(
            nn.Linear(d_model, mlp_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mlp_hidden, d_model), nn.GELU(),
        )
        self.head = nn.Linear(d_model, out_dim)

    def forward(self, obs_hist: torch.Tensor) -> torch.Tensor:
        tok = self.obs_proj(obs_hist[:, -1])  # (B, d_model) -- last step only
        return self.head(self.core(tok))


class LSTMFilter(nn.Module):
    def __init__(self, obs_dim: int = 6, out_dim: int = 2,
                 d_model: int = 64, lstm_hidden: int = 90, n_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.obs_proj = nn.Linear(obs_dim, d_model)
        self.lstm = nn.LSTM(input_size=d_model, hidden_size=lstm_hidden, num_layers=n_layers,
                             dropout=dropout if n_layers > 1 else 0.0)
        self.head = nn.Linear(lstm_hidden, out_dim)

    def forward(self, obs_hist: torch.Tensor) -> torch.Tensor:
        tok = self.obs_proj(obs_hist)              # (B, H, d_model)
        tok = tok.permute(1, 0, 2).contiguous()      # (H, B, d_model)
        out, _ = self.lstm(tok)
        return self.head(out[-1])


class S4MFilter(nn.Module):
    def __init__(self, obs_dim: int = 6, out_dim: int = 2,
                 n_layers: int = 2, d_model: int = 64, state_dim: int = 128,
                 gate_hidden: int = 32, feat_dim: int = 16, c_hidden: int = 32, c_rank: int = 32,
                 conv_kernel: int = 4, dt_min: float = 1e-3, dt_max: float = 0.2,
                 syn_alpha: float = 0.85, gate_temp: float = 1.0, lif_tau: float = 2.0,
                 dropout: float = 0.1, max_seq_len: float = 200.0, use_z_gate: bool = True):
        super().__init__()
        self.obs_proj = nn.Linear(obs_dim, d_model)
        self.layers = nn.ModuleList([
            four_sm.SpikingSSMBlock(
                d_model=d_model, state_dim=state_dim, gate_hidden=gate_hidden, dt_min=dt_min, dt_max=dt_max,
                feat_dim=feat_dim, syn_alpha=syn_alpha, gate_temp=gate_temp, lif_tau=lif_tau,
                c_hidden=c_hidden, c_rank=c_rank, conv_kernel=conv_kernel, dropout=dropout,
                use_z_gate=use_z_gate, max_seq_len=max_seq_len,
            )
            for _ in range(n_layers)
        ])
        # NOT compiling _step_from_precomputed here, despite four_sm's own
        # README documenting a real 1.9x speedup from doing exactly that --
        # tried it (3 attempts: plain compile, dynamic=True, then the dynamo
        # warning's own suggested torch._dynamo.config.force_parameter_static_
        # shapes=False fix) and it never worked for this config. Root cause:
        # with use_z_gate=True (our config) and d_model(64) != state_dim(128),
        # _step_from_precomputed calls two SpikingReadout instances with
        # different out_dim (dt: 128, z_gate: 64) inside the compiled region.
        # dynamo's parameter-shape guard oscillates between them every call
        # and never stabilizes, hitting recompile_limit repeatedly and
        # stalling (10+ min, zero training progress) instead of speeding
        # anything up. The README's own benchmark used use_z_gate=False by
        # default, so it never hit this. Not pursued further (a surgical fix
        # -- compiling only the z_gate-free base step and applying z_gate
        # outside the compiled region -- is untested and more invasive).
        self.post_ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_dim)

    def reset_state(self, B: int, device):
        for layer in self.layers:
            layer.reset_state(B, device)

    def forward(self, obs_hist: torch.Tensor) -> torch.Tensor:
        B = obs_hist.shape[0]
        self.reset_state(B, obs_hist.device)
        tok = self.obs_proj(obs_hist)               # (B, H, d_model)
        tok = tok.permute(1, 0, 2).contiguous()        # (H, B, d_model)
        for layer in self.layers:
            tok = layer(tok)
        tok = self.post_ln(tok)
        return self.head(tok[-1])

    def step(self, obs_t: torch.Tensor) -> torch.Tensor:
        """One real-time decision. ``obs_t``: ``(B, obs_dim)`` -> ``(B, out_dim)``.
        O(1) regardless of how many ticks have already been seen -- unlike
        forward(), which resets state and reprocesses the whole H-length
        window from scratch on every call (fine for offline batch training/
        eval, unusable for a real control loop). Call reset_state() once per
        episode, not once per tick, before the first call. Requires each
        four_sm.SpikingSSMBlock layer's new step() method (adds real-time
        inference support -- see that method's docstring for the rolling
        causal-conv buffer this relies on)."""
        tok = self.obs_proj(obs_t)                  # (B, d_model)
        for layer in self.layers:
            tok = layer.step(tok)
        tok = self.post_ln(tok)
        return self.head(tok)


FILTER_BUILDERS = {"s4m": S4MFilter, "lstm": LSTMFilter, "mlp": MLPFilter}
