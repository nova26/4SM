# 4SM

A selective diagonal state-space model (SSM) with spiking (LIF) gates —
a Mamba-style selective SSM where the gates that produce the per-step
timestep, input scaling, and readout are implemented as spiking neurons
instead of plain MLPs.

This repo packages the core model architecture only (no training loop,
dataset loaders, or experiment scripts) — extracted and cleaned up from the
`selectivespiking` research codebase for standalone reuse.

Reference implementation for:

> Hazan, Avi, Shlomo Greenberg, and Elishai Ezra Tsur. "4SM: Selective
> Spiking State Space Models for Neuromorphic Sequence Learning."
> *Proceedings of the International Conference on Neuromorphic Systems.* 2026.

```bibtex
@inproceedings{hazan20264sm,
  title     = {4SM: Selective Spiking State Space Models for Neuromorphic Sequence Learning},
  author    = {Hazan, Avi and Greenberg, Shlomo and Ezra Tsur, Elishai},
  booktitle = {Proceedings of the International Conference on Neuromorphic Systems},
  year      = {2026}
}
```

## Install

```bash
pip install -e ".[dev]"
```

Requires Python >= 3.10, PyTorch >= 2.3 (BSD-3-Clause), and
[SpikingJelly](https://github.com/fangwei123456/spikingjelly) >= 0.0.0.0.14.

**Note on SpikingJelly's license**: it ships under the "Open-Intelligence
Open Source License V1.0," not a standard permissive license (pip/PyPI
classify it as "Other/Proprietary License") -- it includes a commercial-use
disclosure clause and a patent-licensing framework tied to a third-party
standards body. This package (4SM) is MIT and only depends on SpikingJelly
via pip rather than vendoring its code, but if you build a commercial
product on top of 4SM you inherit SpikingJelly's terms transitively --
read them before you do.

## Model

The recurrence for a single `SelectiveSSMSpiking` layer:

```
s_t = phi(dt) * s_{t-1} + beta(dt) * (B(x_t) * (W_u u_t))
y_t = C(x_t) @ s_t
```

- The diagonal state matrix is parameterized as `A = -exp(logA)`, keeping
  its eigenvalues strictly negative (stable) throughout training.
- `dt`, `B(x)`, and the low-rank `C(x)` are all *selective*: functions of the
  current input, computed through spiking (LIF) gate networks
  (`SpikingReadout`) rather than plain linear/MLP gates.

Classes:

| Class | Description |
|---|---|
| `SelectiveSSMSpiking` | Single selective SSM layer. Supports both a `step()` (single-timestep, recurrent) and `forward_vectorized()` (whole-sequence, parallel) API. |
| `SelectiveSSMSpikingWithConv` | Adds a causal depthwise conv ahead of the gates (so gating sees a local window) and an optional Mamba-style output gate. `forward_vectorized()` only. |
| `SpikingSSMBlock` | Pre-norm residual wrapper around `SelectiveSSMSpikingWithConv`. |
| `StackedSpikingSSM` | `n_layers` stacked `SpikingSSMBlock`s with a scalar input projection — the multi-layer core. |

### Usage

```python
import torch
from four_sm import StackedSpikingSSM

core = StackedSpikingSSM(n_layers=4, d_model=128, state_dim=256)

seq = torch.rand(784, 32, 1)  # [T, B, 1] e.g. a flattened, permuted image
core.reset_state(batch_size=32)
hidden = core.forward_vectorized(seq)  # [T, B, d_model]
```

See [`examples/classify_sequence.py`](examples/classify_sequence.py) for a
full example that adds a classification head on top of the core.

`max_seq_len` (default `784`, i.e. 28x28 pMNIST) sets the range of initial
state time constants (log-spaced from 1 to `max_seq_len` steps). Pass your
actual sequence length for other tasks -- e.g.
`StackedSpikingSSM(..., max_seq_len=16000)` for a 1-second audio stream at
16kHz -- rather than leaving it at the pMNIST default.

### Tried and reverted: per-channel input gate, output gate on by default

Two of the model's three selective mechanisms (`dt`, `B(x)` via `b_in`) are
per-state-dimension -- each of the `N` state channels gets its own
input-dependent value. The input gate `gin` isn't: it's a single scalar
(`SpikingReadout(..., out_dim=1)`) shared across every channel, the least
selective piece of the model by construction.

This was briefly changed to `SpikingReadout(..., out_dim=N)` (matching
`dt`/`b_in`'s granularity) and `use_z_gate` was briefly defaulted to `True`,
on the theory that more per-channel capacity plus output-side gating would
help. Verified real capacity increase (the decoded per-channel `gin` values
showed genuine, non-degenerate cross-channel spread for real input), but
capacity isn't the same as benefit, and two actual tests of that benefit
didn't support it:

1. A synthetic ablation (per-channel vs. scalar `gin`, same seeds, a task
   built to need independent per-channel gating) showed no measurable
   difference -- but the task turned out to be confounded (one sub-signal
   solved cleanly in both configs, the other never rose above chance in
   either), so it had no discriminating power either way.
2. **Real permuted MNIST** (actual MNIST images, a fixed pixel permutation,
   single seed, `StackedSpikingSSM` classifier, 600 training steps): the
   *old* architecture (scalar `gin`, `z_gate` off) reached 39.5% test
   accuracy versus 36.2% for the new one, and ran ~15% faster per step.
3. **Selective Copying** -- the actual benchmark the Mamba paper (Gu & Dao
   2023) used to demonstrate why a *selective* SSM beats a non-selective
   one: a sequence of mostly-blank tokens with a few real tokens at random
   positions, reproduce just the real ones, in order, at the end. Solving it
   requires distinguishing "this position matters" from "this is noise" by
   content, not position -- exactly what more selectivity mechanisms should
   help with, if they help with anything. Both architectures solve it
   (~99-100% exact-match accuracy by step 1500 -- confirming the *existing*
   per-channel `dt`/`B(x)` already provide working selectivity), but the old
   architecture is ahead at every single checkpoint along the way (65% vs.
   56% at step 600, 99% vs. 94% at step 900, reaching 100% ~300 steps sooner)
   and again ran noticeably faster per step.

Two independent real tasks, including one specifically designed to reward
extra selectivity, both point the same direction. Still only one seed per
task, so not airtight, but no longer "unproven either way" -- two for two
against the change, in the mechanistically right kind of test to find a
benefit if one existed.

#### Which change was responsible, and why

Running the two changes separately on Selective Copying isolates it (single
seed, exact-match accuracy):

| step | baseline | `gin` per-channel only | `z_gate` only | both |
|---|---|---|---|---|
| 300 | 0.272 | 0.224 | 0.128 | 0.228 |
| 600 | 0.654 | 0.712 | 0.444 | 0.558 |
| 900 | 0.992 | 0.976 | 0.890 | 0.944 |
| 1500 | 1.000 | 1.000 | 0.996 | 0.992 |
| runtime | 232s | 222s | 278s | 282s |

`z_gate` accounts for essentially the entire regression and all of the ~20%
runtime cost. But **do not read the `gin` column as a finding** -- a follow-up
with 4 seeds per arm (`z_gate` off in both, larger 2000-sample eval) shows the
seed-to-seed spread completely swamps it:

| step | scalar `gin` | per-channel `gin` | diff |
|---|---|---|---|
| 300 | 0.184 +/- 0.064 | 0.184 +/- 0.053 | +0.001 |
| 600 | 0.506 +/- 0.146 | 0.488 +/- 0.104 | -0.018 |
| 900 | 0.887 +/- 0.106 | 0.847 +/- 0.103 | -0.040 |
| 1200 | 0.979 +/- 0.021 | 0.971 +/- 0.020 | -0.009 |
| 1500 | 0.991 +/- 0.005 | 0.991 +/- 0.006 | -0.000 |
| runtime | 229s +/- 3 | 229s +/- 1 | ~0 |

At step 600 the standard deviation is +/-0.15 while the two arms differ by
0.018; scalar alone ranges from 0.361 to 0.651 across seeds. So the
single-seed table's apparent "per-channel ahead at step 600" (0.712 vs 0.654)
was noise, as was its apparent runtime advantage. The honest statement is
**no detectable accuracy or runtime difference from per-channel `gin`** --
though with n=4 and this much variance, only effects larger than roughly
+/-0.15 accuracy at mid-training would have been detectable, so this bounds
the effect rather than proving it zero.

(A methodological trap worth recording: `make_batch` draws from the global
RNG and `evaluate()` consumes draws from it too, so changing the eval size
shifts the *training* data stream from the first checkpoint onward. "Same
seed" across two differently-configured scripts is not the same run -- seed 0
gives 0.712 in the single-seed script and 0.640 in the multi-seed one for
this reason. Only within-script comparisons are meaningful.)

Three attempts followed to pin down *why* `z_gate` costs convergence
(attenuation? surrogate-gradient noise? the multiplicative structure?),
landing on the multiplicative-structure explanation by elimination. **That
whole investigation turned out to rest on an effect that doesn't replicate.**
Every step in the chain above -- the isolation table, and all three follow-up
tests -- was single-seed. When the `gin` reading was re-run at 4 seeds
earlier in this file, its apparent effect (0.712 vs 0.654) turned out to be
within noise. The same check applied to `z_gate`:

| | z_off | z_on | delta |
|---|---|---|---|
| step 600 | 0.514 | 0.552 (std 0.14) | +0.038 |
| step 1000 | 0.923 (std 0.056) | 0.952 (std 0.003) | +0.029 |

Under the *current default init* (the fixes earlier in this file), 3 seeds
show **no reliable difference from `z_gate`** -- the delta is smaller than the
seed spread, and if anything slightly positive. The original "0.654 vs
0.444, `z_gate` accounts for the entire regression" reading does not hold up.
Explaining an effect is worthless if the effect wasn't real; the attenuation
test, the smooth-gate test, and the `C(x)`-redundancy reasoning above should
all be read as **an investigation of something that turned out to be noise**,
kept here for the methodology rather than as a validated mechanism.

One thing from a further check *does* look real, though not fully resolved
at 3 seeds: `z_gate`'s effect depends on which init it's paired with.

| | z_off | z_on | delta |
|---|---|---|---|
| pre-fix (broken) init | 0.848 (std 0.171) | 0.743 (std 0.141) | -0.105 |
| current (fixed) init | 0.923 (std 0.056) | 0.952 (std 0.003) | +0.029 |

Under the old, broken init, `z_gate` looks harmful; under the current fixed
init, it doesn't. That's the opposite of what I'd originally guessed (that
`z_gate` was compensating for dead `gin`/`dt`) -- the more likely reading is
that `z_gate` goes through the same warm-start calibration as `gin`/`dt`, so
under the old init it was a *third* gate starting dead, compounding the
collapse rather than offsetting it. Once all three gates start alive, the
interaction disappears. Still just 3 seeds per cell, so treat this as a
plausible reading, not a settled one.

#### So: is `z_gate` needed after the fixes in this repo?

**No evidence that it needs to be avoided.** The claim that it hurts was
premature -- built on one seed, then explained without re-checking the
premise. Under the current default init, 3 seeds show no reliable cost.

It also was never vestigial upstream. It was added to `selectivespiking` on
2025-12-24 as "Mamba-style output gating" and became the standard
configuration there: **48 of 67** job scripts pass `--z-gate`, including both
current pMNIST jobs, the pMNIST baseline run ("Stacked + Z-gate"), and
checkpoints named `final_model_stacked_zgate_best95.58_ep168.pt`. This
package's `use_z_gate=False` default is a library default matching the
architecture as published, not a claim about what to use in training --
those scripts always override it. All measurements here are also at a small
fraction of real scale and training length (`d_model=64`/`state_dim=128`/
`n_layers=2`/~1000-1500 steps here vs. `d_model=640`/`state_dim=1280`/
`n_layers=6`/1200 epochs upstream), so none of this either confirms or rules
out its value where it's actually used. If you're running real training,
there's no finding here that argues against `--z-gate`.

Combined with the fact that this repo is the reference implementation for
[the paper](#4sm) -- so an unproven architecture change is also a
reproducibility cost, not just a capacity/performance tradeoff -- both
changes were reverted. `gin` is back to `out_dim=1` and `use_z_gate` back to
`False`. See `CHANGELOG.md` for the full sequence; the per-channel code path
existed and was tested (commit `8af8f47`) if you want to revisit it.

### Tried and reverted: per-channel `dt_bias` init

`dt`/`B(x)` are already per-state-dimension in their *content-dependence*
(the spiking gate reads the same input but decodes to `N` separate values via
each channel's own decoder weights), but their *initial operating point*
(`dt_bias`) is a single scalar target repeated across all `N` channels --
every channel starts aimed at the same midpoint of `[dt_min, dt_max]`, and
per-channel diversity only comes from the log-spaced init of `A` (see
"Model" above). Mamba instead spreads its analogous `dt` bias log-uniformly
across `[dt_min, dt_max]` per channel at init. Tested whether adopting that
here helps, on the theory that giving `dt` its own diversity (not just `A`)
might let it start closer to whatever timescale a given channel needs.

Selective Copying, 4 seeds per arm, `z_gate` off, everything else identical:

| step | uniform `dt_bias` (current) | per-channel `dt_bias` | diff |
|---|---|---|---|
| 300 | 0.184 +/- 0.064 | 0.140 +/- 0.060 | -0.044 |
| 600 | 0.506 +/- 0.146 | 0.481 +/- 0.078 | -0.025 |
| 900 | 0.887 +/- 0.106 | 0.833 +/- 0.121 | -0.055 |
| 1200 | 0.979 +/- 0.021 | 0.963 +/- 0.023 | -0.016 |
| 1500 | 0.991 +/- 0.005 | 0.984 +/- 0.007 | -0.007 |
| runtime | 227s +/- 4 | 225s +/- 1 | ~0 |

Uniform `dt_bias` is ahead at all five checkpoints, though most of the gaps
sit inside or right at the noise band (n=4), so this isn't fully resolved as
a real effect -- but it's a consistent direction with no hint of reversal
anywhere, unlike the `gin` result above. No benefit was found from
per-channel `dt_bias`, and it mildly, consistently trends worse, plausibly
because `A`'s log-spacing already spans the full timescale range, so giving
`dt` its own per-channel spread adds optimizer degrees of freedom without
adding real diversity. Not adopted; `dt_bias` stays a single shared target.

### High-dimensional inputs: `direct_gates`, `unit_gain_state`, `residual`

**Status of the evidence: one regression task (below). The diagnosis tables are single-seed A/B tests; the
final comparison against an LSTM is 4 seeds. None of it has been checked on this repo's own benchmarks (pMNIST,
Selective Copying, TU Delft attitude), where the defaults are known to work. The options are opt-in for that
reason.**

The defaults assume a low-dimensional input (a pixel, a handful of IMU channels). Every gate (`gin`, `dt`,
`B(x)`, `C(x)`, `z`) reads `xmix = tanh(x_proj(feat(x)))`, a vector of only `feat_dim` numbers (2-16 in the
shipped configs). With a 6-channel IMU input that loses nothing, which is consistent with the TU Delft result.
With a 256-d learned feature vector as input it does.

Where this was found: regressing the waist angle of a robot arm (a continuous scalar) from event-camera
features, where a plain LSTM of the same size reached about 3.4-4.7 deg validation MAE and the 4SM about
8-9 deg. A re-implementation of the block's selective recurrence (same `phi = exp(a*dt)` parameterisation,
scalar `gin` x softplus `B(x)`, low-rank `C(x)`, `z` gate, spiking gate readouts, `syn_alpha=0`) that reads
the gates from the full input reached LSTM level, so the bottleneck was varied directly *in that
re-implementation* (everything else fixed; validation MAE in degrees, deployed-reset / continuous):

| gates read | MAE |
|---|---|
| the normalised input (256-d) | 4.84 / 4.87 |
| `xmix` with 256 numbers | 5.67 / 4.80 |
| `xmix` with 64 numbers | 7.23 / 6.69 |
| `xmix` with 16 numbers | 8.11 / 7.05 |

Other factors measured on the same task, smaller than the bottleneck: removing the residual bypass
(about 1.5 deg, so the head cannot lean on the input path while the SSM learns slowly), and the state scale
(`beta ~ dt` made the mean absolute state 12-60 against inputs of order 1; `unit_gain_state` brought it to
about 1, worth about 0.8 deg on its own). Spiking versus continuous gates cost 0.5-1 deg at most once the
smoothing below was off. Things ruled out: gates dead or saturated (firing rates 13-38%), a train/eval
mismatch from the gate state resetting at chunk boundaries (error identical for chunk sizes 16-1200), and
chunked versus continuous state hand-off.

With `direct_gates`, `unit_gain_state` and `syn_alpha=0` together (spiking gates, `state_dim=16`), the real
block went from 8.8 / 8.0 to 5.5 / 4.5 deg on that task (single seed, 500 steps; the baseline in that
comparison had `state_dim=8`, so part of the gain is the larger state).

**Where it ended up (arm waist angle from event-camera features, held-out test sequences, mean absolute error in
degrees, mean +- std over 4 seeds, 2000 training steps, about 40k parameters in the recurrent core).**
"Continuous" runs one long stream; "deployed" resets the state every 192 windows (the real-time setting).

| model | continuous | deployed |
|---|---|---|
| LSTM, hidden 32 (37k) | 1.41 +- 0.09 | 2.35 +- 0.05 |
| 4SM, original defaults | 1.81 +- 0.05 | 2.46 +- 0.08 |
| 4SM, `direct_gates` + `unit_gain_state` + `residual=False` + `syn_alpha=0` + event-driven time (below), smooth gates | 1.49 +- 0.14 | 2.49 +- 0.06 |
| same, spiking (LIF) gates | 1.49 +- 0.04 | 2.46 +- 0.04 |

Configuration of the last two rows: one block, `state_dim=32`, `feat_dim=256` (= input width), `gate_hidden=8`,
`dt_max=1.0`, `max_seq_len=100` (time-constant initialisation), selective `dt`, 2000 steps; the arm task's
training script patches these in rather than using the constructor defaults, so a different task may want
different values. The LSTM and the original-defaults row were tuned with the same random-search budget.

So on this task the 4SM with these options is at the matched-size LSTM's level within seed noise
(continuous +0.08, deployed +0.14 deg for the smooth-gate variant; the stds overlap), and the spiking gates cost
nothing measurable. It is **not** better than the LSTM here, and with a longer budget the LSTM pulls ahead
(4 seeds each, 4000 steps, same test set, continuous / deployed): 4SM 1.44 +- 0.08 / 2.33 +- 0.02 against LSTM
h32 1.27 +- 0.08 / 2.02 +- 0.03 (an LSTM h64 at 2000 steps: 1.38 +- 0.07 / 2.22 +- 0.08, 3 seeds; a 4SM with
`state_dim=64` at 2000 steps: 1.46 +- 0.07 / 2.51 +- 0.09). A hyper-parameter search with an equal budget for both
families, selected on validation, also gave the LSTM the better best trial (validation MAE 2.42 vs 2.83 at about
55k parameters). So the claim this README supports is "the options close most of the gap to a matched LSTM at
2000 steps", not "the 4SM matches or beats an LSTM". On noisier input (dim lighting) and with more output joints the
LSTM was ahead by a larger margin in follow-up experiments that are not part of this repository.

`syn_alpha`: every gate output is smoothed by `new = alpha * old + (1 - alpha) * y`, a time constant of
`1/(1 - alpha)` steps (5 at the default). On a task where the gates must react within a step or two it
blurred the gates enough to cost about 4 deg in a stripped-down model. It did not by itself change the real
block's result, so treat it as a setting to check, not a fix.

### Event-driven time: `time_scale`

**Problem (measured).** The state decays by `phi = exp(a * dt)` every step, and `dt >= dt_min` always, so the
state forgets even when nothing is happening. For inputs where "nothing" is a legitimate signal (an event
camera looking at a motionless scene, so the feature vector is all zeros) that is a leak: after a pose was
reached and the arm held still, the 4SM's output drifted back with a half-life of 1.55 s, while LSTMs of the same
size held for more than 8 s (zero-feature windows, 10 ms steps). Drill-down on that task, each intervention on
its own: removing the decay alone fixes it (no-decay holds for >8 s); holding the gates open does not (the
live gates already close the write in silence); weight decay on `logA`/`dt_bias` is not the cause (half-life
1.87 s / 1.37 s with it off); a pure-integrator channel with the summing update drifts instead (5-9 deg).

**Fix.** Let the caller supply the clock. `step(x, u, time_scale=s)` and `forward_vectorized(seq, time_scale=S)`
(also `SpikingSSMBlock.forward/step` and `StackedSpikingSSM.forward_vectorized`) multiply `dt` by `s` in
`[0, 1]`. At `s = 0`, `phi = 1` and `beta = 0`: no decay and no write, the state is held (up to the
`1 - 1e-6` clamp on `phi`). `event_time_scale(activity, lo, hi, power)` is a helper that maps a per-step input
activity (for the arm: the summed absolute feature of the window) to `s`; `lo`/`hi` come from the activity
distribution of still and moving windows (there: medians 10.5 and 29.8, `lo=6`, `hi=20`). The default
`time_scale=None` changes nothing. In the arm task this gave a half-life of more than 8 s and is included in the
last two rows of the table above.

Caveats: the scale must come from the input (or something else the caller trusts), it is not learned; the
activity statistics are task-specific; and `time_scale` is applied to `dt` after the `dt_min` clamp, so a model
trained with it expects it at inference.

Usage::

    SpikingSSMBlock(d_model=256, state_dim=32, feat_dim=256,   # feat_dim == d_model for direct_gates
                    direct_gates=True, unit_gain_state=True, residual=False, syn_alpha=0.0)
    # event-driven time, activity = summed |feature| per window, seq: [T, B, d_model]
    ts = event_time_scale(raw_features.abs().sum(-1), lo=6.0, hi=20.0)   # [T, B]
    out = block(x, ts)            # whole sequence
    y_t = block.step(x_t, ts[t])  # real time

### Known rough edges

- `state_dim=1` is now handled (`c_rank` floors at 1 instead of dividing by
  zero at init), but a state dimension that small has no real representational
  capacity; it's a degenerate-input guard, not a usable configuration.
- `reset_state(..., device=0)` and `SpikingReadout.reset(..., device=0)`
  correctly treat device index `0` as "cuda:0", not as "no device given".

### `step()` vs `forward_vectorized()`

`SelectiveSSMSpiking.step()` (single timestep) and `forward_vectorized()`
(whole sequence) are numerically equivalent: `forward_vectorized()` batches
only the memoryless parts of the model (feature extraction, the selective
`B(x)` and `C(x)` networks) across the whole sequence, but advances the
spiking gates (`gin`, `dt`) one timestep at a time internally -- exactly the
order `step()` uses -- so their `SpikingReadout` LIF/EMA memory carries over
identically in both paths. `SelectiveSSMSpikingWithConv` has no `step()`
(its causal conv needs a temporal window), so it only exposes
`forward_vectorized()`.

Earlier versions of this model computed the gates for the whole sequence in
one batched call, which silently dropped the gates' memory across time and
made `forward_vectorized()` diverge from `step()` by up to ~70% once the
gates actually fired. That was fixed here; `tests/test_core.py` has a
regression test (with the gates forced to spike, since at default init they
output a constant and would agree by coincidence either way) that fails if
this regresses.

## Diagnostics: detecting spiking-activity collapse

Because `gin`/`dt`/an optional `z_gate` are spiking (LIF) neurons rather than
plain MLPs, they can collapse in either direction: dead (firing rate ~0,
frozen at a constant, no input-selectivity) or saturated (firing rate ~1,
just as input-independent from the other side). `four_sm.diagnostics`
measures this directly from real spikes, at any depth in a model:

```python
from four_sm.diagnostics import measure_gate_activity, assert_no_collapse

def run():
    model.reset_state(batch_size)
    model.forward_vectorized(seq)

activities = measure_gate_activity(model, run)
for a in activities:
    print(a.name, a.firing_rate)

assert_no_collapse(activities)  # raises with a readable report if any gate collapsed
```

### Fixed: gates used to start fully collapsed

Using this tool on the repo's own default initialization surfaced a real
bug: every `SpikingReadout` gate (`gin`, `dt`, in every layer) fired at
**exactly 0%** until training moved the weights. `enc`/`dec` biases were
zeroed and PyTorch's default `Linear` init kept `enc` weights small (std
~0.2 against this model's actual tanh-bounded feature scale), so the
pre-threshold membrane input never reached `v_threshold=1.0` -- the forward
spike was a hard 0 everywhere at init, for every seed.

The sigmoid surrogate gradient is nonzero even when a neuron isn't spiking,
so this didn't block training outright -- but it wasn't harmless either.
Training a tiny model on a toy task and watching firing rate the whole time
showed the two gates escaping the dead state at very different rates: `gin`
woke up by step 250, while `dt` was still firing at 0% at step 100 and only
6% by step 2000, *despite the model already being at 100% accuracy*. Root
cause: `dec.weight`'s gradient is `dL/dy` outer-producted with the raw spike
value -- if a gate's LIF neuron has never fired even once, that gradient is
*exactly* zero (not just small), so `dec.weight` cannot update at all until
the encoder's surrogate-gradient random walk happens to land on a firing
input by chance. `dt`'s walk took roughly 4x longer than `gin`'s here. The
practical takeaway: **training accuracy alone doesn't prove a gate's
spiking-selective mechanism is actually contributing** -- it can look
solved while a gate's `dec.weight` hasn't received a single real gradient
update.

Fixed with `SelectiveSSMSpiking._warm_start_gate`: each gate's encoder
weight/bias is scaled and shifted right after construction (`gate_enc_gain`
and `gate_enc_bias` constructor params, default `4.0`/`1.0`, threaded through
every class) so it starts with a healthy, non-collapsed firing rate instead
of a guaranteed-dead one -- chosen by sweeping gain/bias combinations across
8 random seeds and picking one that reliably lands every gate, at every
depth, in roughly a 10-40% firing rate band with no zeros and no saturation.
This only changes fresh-model initialization, not `state_dict` keys or
shapes, so it doesn't affect loading existing trained checkpoints.
`tests/test_diagnostics.py::test_default_initialization_avoids_collapse*`
lock this in across seeds, for both a bare layer and a full
`StackedSpikingSSM`.

### The same audit, extended to every other parameter

Patching each gate's own encoder treats a symptom, not the root cause: all
four selective mechanisms (`gin`, `dt`, `b_in`, `c_network`) read the same
upstream signal, `xmix = tanh(x_proj(feat(x)))`. Auditing it directly (mean,
std, and saturation fraction of every intermediate tensor at default init)
found that `feat`/`x_proj` use plain, uncalibrated `nn.Linear` init and
produce `xmix` with std ~0.2 -- 0% of values ever exceed `|x|=0.9`, so `tanh`
is barely engaged at all. That's the shared reason `gin`/`dt` were starved in
the first place.

Nothing *else* audited showed the same hard-collapse pathology, though --
and the reason is structural: `logA` (log-spaced, standard HiPPO/S4/Mamba-
style init), `b_in`/`dt_bias` (already hand-calibrated by the original
authors via `softplus_inv`), and `c_network`'s `SiLU`/`LayerNorm` layers
(0.03% dead units) all use *smooth* nonlinearities with gradients that are
small-but-nonzero everywhere, even when "saturated." Only the LIF neuron's
hard spiking threshold creates the exact-zero-forever gradient trap that made
`gin`/`dt` special -- a soft under-scaled signal elsewhere is a slower-training
concern, not a permanently-stuck one.

Fixed at the source with a `feature_gain` constructor param (default `3.0`,
same threading as the params above): scales `x_proj`'s weight/bias so `xmix`'s
std roughly doubles (to ~0.5, chosen the same way -- sweeping seeds until
saturation stayed negligible) instead of patching only the gates that happened
to be the most visibly broken consumer of a weak shared signal.
`tests/test_core.py::test_feature_gain_engages_tanh_range_without_saturating`
locks this in.

### A further audit: dt clamp saturation, long-range gradients, and depth

Three more things worth knowing, found by actually measuring rather than
guessing:

**dt saturation is real and was likely masked by the collapse bug.**
`dt = softplus(dt_raw + dt_bias).clamp(dt_min, dt_max)` -- once a state
dimension's dt sits at either clamp boundary, `.clamp()`'s gradient there is
*exactly* zero with respect to `dt_raw`, so that dimension stops responding
to input (loses its selective timestep) for as long as it stays saturated.
Training a small model for 500 steps on a toy task showed 3-15% of dt values
already sitting at `dt_max` -- and this was probably invisible before the
gate-collapse fix, since a permanently dead `dt` gate never moves far enough
to reach the clamp in the first place. `four_sm.diagnostics` now also ships
`measure_dt_saturation`/`assert_no_dt_saturation`, the same shape as the
gate-collapse tools:

```python
from four_sm.diagnostics import measure_dt_saturation, assert_no_dt_saturation

reports = measure_dt_saturation(model, run)  # same `run` callback convention
assert_no_dt_saturation(reports)  # raises with a readable report if any module saturated
```

This one isn't auto-fixed (unlike the gate collapse and feature scale
issues): widening `dt_min`/`dt_max` is a real option if you see saturation
in your own training runs, but doing that by default wasn't something this
audit had evidence to justify -- use the diagnostic and decide for your task.

**Long-range gradients survive 784 steps.** Backpropagating from the last
timestep's output through a full pMNIST-length (T=784) sequence, gradient
reaching `t=0` was small but not vanished (~0.09, vs. ~4.7 at the last
timestep) and roughly flat across most of the sequence rather than decaying
exponentially with distance -- the log-spaced multi-timescale `logA` init is
doing its job here; no fix needed.

**Per-parameter gradient scale spans ~2 orders of magnitude** (`logA` at the
low end, `gin`'s encoder at the high end) at a typical training step. This is
mentioned only because per-parameter-group learning rates are common practice
in the S4/Mamba literature for exactly this reason -- but the spread here
wasn't extreme, and Adam's per-parameter adaptive scaling already absorbs
most of the practical impact of a raw gradient-magnitude mismatch. Not
enough evidence to justify shipping a custom optimizer/param-group utility
for this on its own.

## Performance: forward_vectorized is loop-bound -- and compilable

Profiling `forward_vectorized` at real pMNIST scale (T=784, batch 64, on a
GPU, inference-mode timing under `torch.no_grad()` throughout this section,
all numbers from one consistent measurement pass) found that **99.7% of its
time is spent in the per-timestep loop** (561ms of a 563ms total forward
call) -- unavoidable in eager mode, since the spiking gates carry state
across time and can't be batched the way the memoryless parts (`feat`,
`x_proj`, `b_in`, `c_network`) are. At ~715 microseconds per step for what
should be microseconds of actual GPU compute, this is overhead-bound: dozens
of tiny CUDA kernel launches per step, 784 times.

`torch.compile`-ing the *whole* loop is impractical -- dynamo unrolls it,
so tracing a 784-iteration graph didn't finish in a reasonable time. But the
loop body is exposed as its own method, `_step_from_precomputed`, precisely
so you can compile *that* instead (a small, fixed-shape function, not the
loop around it):

```python
core = StackedSpikingSSM(...)  # or SelectiveSSMSpiking / SelectiveSSMSpikingWithConv
for layer in core.layers:  # or just `core._step_from_precomputed` for a bare layer
    layer.ssm._step_from_precomputed = torch.compile(layer.ssm._step_from_precomputed)
```

Measured on the actual shipped method (not a rewrite) at T=784, batch 64,
same run as above: **563ms -> 228ms per forward call (2.47x), ~1.6s
one-time compile cost**, with output matching eager to `~8e-5` (expected
floating-point difference from kernel fusion, not a correctness issue --
`tests/test_core.py::test_step_from_precomputed_is_compilable_and_matches_eager`
checks this holds, skipped when no GPU is available). These are single-GPU,
single-run numbers from one machine, not a multi-seed benchmark suite --
treat the ~2.5x as directional, not a guarantee for your hardware/shapes.

### What actually speeds up training (not just the forward pass)

The 2.47x above is forward-only, under `torch.no_grad()`. What matters for
training is the full step -- forward, backward, optimizer -- which dilutes
that win somewhat: measured on `StackedSpikingSSM` (2 layers, `d_model=64`,
`state_dim=128`, T=784, batch 64, `Adam`, one consistent GPU), **eager
3832ms/step (17 samples/s) vs. `torch.compile`-default 2013ms/step (32
samples/s), a 1.90x real training-step speedup** -- smaller than 2.47x
(backward and the optimizer step aren't compiled here, only the forward
loop body is), but still close to double throughput for one `torch.compile`
call.

Two more levers, same setup:

- **Batch size.** The per-step loop is overhead-bound (see above), so a
  bigger batch amortizes that overhead per sample: eager throughput goes
  16 -> 30 -> 38 samples/s from batch 64 -> 128 -> 256 (wall time per step
  grows much slower than the batch size does). Compiled: 32 -> 40 -> 46
  samples/s over the same range -- a smaller relative gain, because
  compiling already removed most of the per-step overhead batching would
  otherwise amortize. Free throughput if your training recipe tolerates a
  larger batch; whether accuracy-per-epoch holds at a bigger batch without
  retuning the learning rate is a separate question this didn't test.
- **`bf16` autocast: measured *slower*, not faster, on this GPU** (RTX 2080
  Super / Turing) -- eager+bf16 4336ms/step vs. eager-fp32 3832ms/step;
  compiled+bf16 4599ms/step vs. compiled-fp32 2013ms/step, over **2x
  slower** than plain compiled fp32, with inductor printing "does not
  support bfloat16 compilation natively, skipping" for every kernel. Turing
  has no native bf16 tensor cores, so autocast only adds cast overhead here
  with nothing to buy it back. This is a hardware fact, not a model fact --
  on Ampere or newer (native bf16 tensor cores: A100, RTX 30/40-series,
  H100) this would plausibly flip to a real win, but that's untested; don't
  carry the "bf16 is slower" conclusion to different hardware.

### CUDA graphs: tried, doesn't work out of the box, not worth pursuing yet

`torch.compile(..., mode="reduce-overhead")` goes further via CUDA graphs,
and was tried, not just flagged as an idea. As documented, it conflicts
with this model's stateful `self.s`/`syn_state` reassignment pattern
(`RuntimeError: accessing tensor output of CUDAGraphs that has been
overwritten...`). The error message's own suggested fix --
`torch.compiler.cudagraph_mark_step_begin()` before each step -- was tried
and **did not resolve it**, even in eval mode with no gradients involved;
the same error persists, because the hazard isn't about missing step
boundaries, it's that `self.syn_state`/`self.s` are ordinary Python
attributes carrying a graph-owned output tensor across iterations as the
*next* iteration's input, which `mark_step_begin()` alone doesn't fix.
Wrapping a training step (forward + `loss.backward()`) with `reduce-overhead`
active fails outright with an unhelpful `AssertionError` before even getting
to the tensor-overwrite question.

The real fix -- switching `self.s` and `SpikingReadout.syn_state` to static
buffers updated via `.copy_()` instead of reassigned each step -- is a
recurrent-state redesign, not a flag flip, and it touches the exact state
this model's selectivity flows and gradients depend on: getting it subtly
wrong would be a correctness bug in the part of the codebase that matters
most, for a payoff that's unclear on top of what `torch.compile`-default
already buys (the per-step loop body is already down to ~2ms at batch 64
after compiling). Given the `torch.compile`-default + larger-batch combination
above gets real, verified wins with no correctness risk, that's the
recommended path; CUDA graphs stay a documented option for someone with a
specific reason to push further, not a default recommendation.

## Testing

```bash
pytest
```

Tests cover output shapes, gradient flow through every parameter, numerical
stability of the state matrix, the stateful `SpikingReadout` contract, and
the `step()`/`forward_vectorized()` equivalence documented above.

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for the version history, including which
changes are breaking (parameter shapes, checkpoint compatibility) versus
purely additive.

## License

MIT — see [LICENSE](LICENSE).
