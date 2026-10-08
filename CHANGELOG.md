# Changelog

## Unreleased

### Added (opt-in; defaults unchanged, checkpoints and existing results unaffected)

Three flags for inputs that are high-dimensional, plus an event-driven clock (below), found while using the block on a regression task
whose input is a 256-d learned feature vector (event-camera arm/head pose; details in the README section
"High-dimensional inputs"). All default to the previous behaviour, parameter names and shapes are unchanged,
and the 65 pre-existing tests pass unmodified.

- `direct_gates=True` (`SelectiveSSMSpiking`, `SelectiveSSMSpikingWithConv`, `SpikingSSMBlock`,
  `StackedSpikingSSM`): the gates (`gin`, `dt`, `B(x)`, `C(x)`, `z`) read `tanh` of the (already normalised)
  input instead of `xmix`, which squeezes the input through `feat_dim` numbers. Requires `feat_dim == in_dim`
  (`feat_dim == d_model` in the block); raises `ValueError` otherwise.
- `unit_gain_state=True`: `beta = 1 - phi` instead of `beta ~ dt`, so the state is an exponential moving
  average with unit steady-state gain rather than a sum with gain `~1/(1-phi)` (hundreds for slow channels).
- `residual=False` (`SpikingSSMBlock`, `StackedSpikingSSM`): the block returns only the SSM branch, with no
  bypass of the input.
- 10 new tests: defaults reproduce the old numerics, `beta = 1 - phi` gives unit steady-state gain,
  `direct_gates` validation, and `step()` still matches `forward_vectorized()` under every combination
  with the gates forced to spike.

- `time_scale` (optional argument of `step()`, `forward_vectorized()`, `SpikingSSMBlock.forward/step`,
  `StackedSpikingSSM.forward_vectorized`; default `None` = unchanged) and the helper
  `event_time_scale(activity, lo, hi, power)`: event-driven time. `dt` is multiplied by a per-step scale in
  `[0, 1]`, so with no input activity the state is held instead of decaying (`phi = 1`, `beta = 0`). Fixes a
  measured leak on event-camera input: the state's half-life in silence was 1.55 s (LSTMs of the same size
  held for more than 8 s). 8 new tests (defaults reproduce the old numerics; scale 0 holds the state while the
  default leaks; `step()` matches `forward_vectorized()` with random scales and a zero stretch; block/stack
  plumbing; gradients; helper mapping and validation). The suite is now 83 tests.

Not changed, but worth knowing when choosing settings: `syn_alpha` (default 0.8) is an exponential
moving average on every gate output, i.e. a ~5-step low-pass. It is already a constructor argument; for fast
signals sampled at a fine step it delays the gates noticeably (see README).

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
  **not** verified to improve task performance. Tested against three tasks:
  a synthetic ablation (inconclusive -- the task turned out to be
  confounded), real permuted MNIST (old architecture: 39.5% test accuracy at
  step 600 vs. 36.2% for the new one, ~15% faster per step), and Selective
  Copying -- the actual benchmark the Mamba paper used to demonstrate the
  value of selectivity, specifically chosen because it should reward extra
  selectivity mechanisms if anything would (old architecture ahead at every
  checkpoint: 65% vs. 56% exact-match accuracy at step 600, 99% vs. 94% at
  step 900, reaching 100% ~300 steps sooner, again faster per step). Two
  independent real tasks agreeing in the same direction, including the one
  mechanistically designed to detect a selectivity benefit, is real evidence
  against the change, not just an absence of evidence for it.

  Running the two changes separately isolates the cause: **`z_gate` accounts
  for the entire regression** and all of the runtime cost, while
  **per-channel `gin` shows no detectable effect**. The `gin` arm was then
  re-run with 4 seeds per condition, because the single-seed read was not
  trustworthy: seed-to-seed spread (+/-0.15 accuracy at step 600) completely
  swamps the between-arm difference (0.018), and the single-seed run's
  apparent "per-channel ahead at step 600" was noise. Accuracy and runtime
  are indistinguishable across 4 seeds; the experiment bounds the effect at
  roughly +/-0.15 rather than proving it zero.

  Three follow-ups then tried to explain *why* `z_gate` costs convergence
  (ruling out attenuation and surrogate-gradient noise, landing on the
  multiplicative `y_t * z_t` structure by elimination) -- **but that whole
  investigation turns out to rest on an effect that doesn't replicate.**
  Every step in that chain, like the original `gin` reading, was single-seed.
  Re-run at 3 seeds under the current default init: `z_off` 0.514 vs `z_on`
  0.552 at step 600 (std ~0.14), `z_off` 0.923+/-0.056 vs `z_on`
  0.952+/-0.003 at step 1000 -- no reliable difference, if anything a small
  positive. The "0.654 vs 0.444, `z_gate` accounts for the entire regression"
  reading does not hold up, and the mechanism investigation built on top of
  it should be read as an investigation of noise, not a validated finding.

  One thing from a further check does look real, though not resolved at 3
  seeds: `z_gate`'s effect depends on which init it's paired with. Under the
  *old, broken* init it looks harmful (`z_off` 0.848 vs `z_on` 0.743 at step
  1000); under the *current, fixed* init it doesn't (0.923 vs 0.952). Likely
  reading: `z_gate` goes through the same warm-start calibration as
  `gin`/`dt`, so under the old init it was a third gate starting dead,
  compounding the collapse rather than compensating for it -- once all three
  gates start alive, the interaction disappears.

  Bottom line: **no evidence `z_gate` needs to be avoided after the fixes in
  this repo.** It also was never vestigial upstream -- it's the standard
  configuration there (48 of 67 job scripts pass `--z-gate`, including both
  current pMNIST jobs and the run behind
  `final_model_stacked_zgate_best95.58_ep168.pt`, at `d_model=640`,
  `state_dim=1280`, `n_layers=6`, 1200 epochs -- vs. `d_model=64`,
  `state_dim=128`, `n_layers=2`, ~1000-1500 steps measured here). Reverting
  the default to `False` restores the original constructor signature and
  matches the published architecture; it is not a recommendation to train
  without it. See the README for the full tables and the corrected account.

  Combined with this repo being the reference implementation for
  the paper it's named after -- so an unproven architecture change is a
  reproducibility cost, not just a capacity/performance tradeoff -- both
  changes were reverted before this version's release. See the README's
  "Tried and reverted" section for the full account; the per-channel code
  existed and was tested at commit `8af8f47` if you want to revisit it.

- `dt_bias` (the initial operating point for each state channel's timestep,
  currently a single scalar target repeated across all `N` channels) was
  tested against a per-channel log-uniform spread across `[dt_min, dt_max]`,
  matching how Mamba initializes its analogous bias, on the theory that
  `dt`'s content-dependence is already per-channel but its *starting point*
  isn't. Selective Copying, 4 seeds per arm: uniform ahead at all five
  checkpoints (300 through 1500), e.g. 0.991+/-0.005 vs. 0.984+/-0.007 at
  step 1500 -- most of the gap sits inside the noise band at n=4, so not
  fully resolved as a real effect, but a consistent direction with no
  reversal anywhere. No benefit found; not adopted. See the README's "Tried
  and reverted: per-channel `dt_bias` init" section for the full table.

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
  unrolls it). Measured ~2.5x forward-only speedup at T=784 with ~1.6s
  one-time compile cost; a full training step (forward + backward + `Adam`)
  measures 1.90x (3832ms -> 2013ms/step at batch 64) since backward and the
  optimizer step aren't compiled. Larger batch sizes add further throughput
  on top (overhead-bound loop, so batching amortizes it). `bf16` autocast
  was tried and measured *slower* on this project's Turing GPU (no native
  bf16 tensor cores); `torch.compile(mode="reduce-overhead")` (CUDA graphs)
  was tried and fails both in eval mode (even with
  `cudagraph_mark_step_begin()`, contrary to the error message's own
  suggested fix) and in training mode (opaque `AssertionError`) -- would
  need a real redesign of `self.s`/`syn_state` to static buffers, not
  attempted given the correctness risk to the model's recurrent state for
  an unclear payoff on top of what compiling already buys. See the
  README's Performance section for all the numbers and hardware caveats.
- Expanded test suite from 15 to 59 tests: causality, batch independence,
  determinism under `eval()`, gradient flow, `state_dict()` key stability,
  and the regressions above.

## 0.1.0

Initial extraction of the `SelectiveSSMSpiking` core model from
`selectivespiking` into a standalone package.
