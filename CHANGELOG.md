# Changelog

## 0.2.0

Extracted from `selectivespiking` at `ffd935f`, then substantially debugged.
Parameter names and shapes are unchanged from `0.1.0` -- a checkpoint trained
under `0.1.0` loads fine here. The fixes below change what a *freshly
initialized* model looks like (its starting weights), not its architecture.

### Tried and reverted

- `gin` (the input gate) was briefly made per-state-dimension
  (`SpikingReadout(..., out_dim=N)` instead of a single scalar shared across
  every channel), matching the granularity `dt`/`B(x)` already had, and
  `use_z_gate` (the Mamba-style output gate in `SelectiveSSMSpikingWithConv`,
  `SpikingSSMBlock`, `StackedSpikingSSM`) was briefly defaulted to `True`
  instead of `False`. Verified the `gin` change was a real, non-degenerate
  capacity increase (genuine cross-channel spread in the decoded values) --
  **not** verified to improve task performance. A synthetic ablation was
  inconclusive (the task turned out to be confounded). A real permuted-MNIST
  comparison (actual MNIST images, single seed, 600 training steps) showed
  the *old* architecture reaching 39.5% test accuracy versus 36.2% for the
  new one, and running ~15% faster per step. Combined with this repo being
  the reference implementation for the paper it's named after -- so an
  unproven architecture change is a reproducibility cost, not just a
  capacity/performance tradeoff -- both changes were reverted before this
  version's release. See the README's "Tried and reverted" section for the
  full account; the per-channel code existed and was tested at commit
  `8af8f47` if you want to revisit it with more rigorous evidence.

### Fixed

- **Gate collapse**: every spiking gate (`gin`, `dt`) fired at exactly 0% at
  default init, for every seed -- `enc`/`dec` biases zeroed and default
  `nn.Linear` init kept `enc` weights too small to ever reach
  `v_threshold=1.0` given this model's actual tanh-bounded feature scale.
  Different gates then escaped that dead state at very different, slow
  (500-1000+ step) rates once training started, purely through the
  surrogate gradient's off-threshold slope. Fixed at two levels: a
  calibrated per-gate encoder warm-start (`gate_enc_gain`/`gate_enc_bias`,
  default `4.0`/`1.0`), and at the shared root cause (`feature_gain`,
  default `3.0`, scales `x_proj` so the upstream `xmix` signal actually
  engages `tanh`'s range instead of sitting at std ~0.2).
- **`step()`/`forward_vectorized()` divergence**: the vectorized path used
  to compute the spiking gates for the whole sequence in one batched call,
  silently dropping their LIF/EMA memory across time. Diverged from the
  (correct) sequential `step()` path by up to ~70% once the gates actually
  fired. Fixed by advancing the stateful gates one timestep at a time inside
  `forward_vectorized`'s loop, same order `step()` uses, while still
  batching the memoryless parts (feature extraction, `B(x)`, `C(x)`).
- **`softplus_inv(y)` returned `-inf`** for small `y` (`exp(-y)` rounds to
  exactly `1.0` in float32 below machine epsilon, so `log1p(-1) = -inf`).
  Fixed with `log(-expm1(-y))`, accurate for small arguments.
- **`state_dim=1` crashed** with `ZeroDivisionError` at construction
  (`c_rank` defaulted to `state_dim // 2 = 0`, then `1/sqrt(0)`). Floored at
  rank 1.
- **`device=0` was silently ignored**: `device or fallback` treats Python's
  int `0` as falsy, so passing `device=0` (an ordinary way to name the first
  CUDA device) silently placed state on the wrong device with no error.
- Hardcoded time-constant range (`784`, i.e. 28x28 pMNIST) in the state
  matrix init is now a `max_seq_len` constructor parameter (default `784`
  preserves prior behavior).

### Added

- `four_sm.diagnostics`: `measure_gate_activity`/`assert_no_collapse` (dead
  or saturated spiking gates) and `measure_dt_saturation`/
  `assert_no_dt_saturation` (dt sitting at its clamp bounds, where the
  gradient is exactly zero). Both hook any model at any depth.
- `_step_from_precomputed`: `forward_vectorized`'s per-timestep loop body,
  exposed as its own method specifically so it can be wrapped in
  `torch.compile` (the whole loop is impractical to compile -- dynamo
  unrolls it). Measured ~2.5x speedup at T=784 with ~1.6s one-time compile
  cost; see the README's Performance section.
- Expanded test suite from 15 to 59 tests: causality, batch independence,
  determinism under `eval()`, gradient flow, `state_dict()` key stability,
  and the regressions above.

## 0.1.0

Initial extraction of the `SelectiveSSMSpiking` core model from
`selectivespiking` into a standalone package.
