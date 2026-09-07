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
- `dt`, the input gate, `B(x)`, and the low-rank `C(x)` are all *selective*:
  per-state-dimension functions of the current input, computed through
  spiking (LIF) gate networks (`SpikingReadout`) rather than plain linear/MLP
  gates.

Classes:

| Class | Description |
|---|---|
| `SelectiveSSMSpiking` | Single selective SSM layer. Supports both a `step()` (single-timestep, recurrent) and `forward_vectorized()` (whole-sequence, parallel) API. |
| `SelectiveSSMSpikingWithConv` | Adds a causal depthwise conv ahead of the gates (so gating sees a local window) and a Mamba-style output gate (`use_z_gate`, on by default). `forward_vectorized()` only. |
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

### Per-channel input gate, output gate on by default -- capacity, not proven benefit

Two of the model's three selective mechanisms (`dt`, `B(x)` via `b_in`) were
already per-state-dimension -- each of the `N` state channels gets its own
input-dependent value. The input gate `gin` wasn't: it was a single scalar
(`SpikingReadout(..., out_dim=1)`) shared across every channel, the least
selective piece of the model by construction. It's now
`SpikingReadout(..., out_dim=N)`, matching `dt`/`b_in`'s granularity, so each
state dimension *can* independently decide whether to let input in.

Be precise about what's actually verified here versus what's just plausible.
Verified: this is a real capacity increase, not merely a shape change -- for
a real input sequence, the decoded per-channel values show genuine
cross-channel spread (std ~0.05 across channels at default init, versus
exactly zero by construction before, since a scalar literally cannot vary
across channels; `tests/test_core.py::test_gin_is_per_channel_not_a_global_scalar`
checks this). **Not verified**: that this capacity translates into better
task performance. A controlled ablation (per-channel vs. scalar `gin`, same
seeds, on a task built specifically to need independent per-channel gating --
two independent signals injected at well-separated timesteps, predicted at
the end) showed no measurable difference between the two architectures across
3 seeds. That ablation turned out to be confounded, though, not a clean
negative result: the signal injected into a fresh, zero state solved cleanly
in every run and every config, while the signal injected into a state that
already had 30 steps of accumulated noise in it never rose above chance in
*either* config -- an asymmetry in the recurrence itself, unrelated to `gin`,
that left no discriminating signal for the ablation to actually measure. So
the honest state of the evidence is: architecturally principled (matches how
`dt`/`b_in` already work, and how per-channel selectivity works in Mamba),
doesn't hurt on what limited testing exists, benefit unconfirmed. Treat it as
a plausible improvement to validate on your actual task, not a proven one.

This does change `gin`'s parameter shapes (`gin.dec.weight`:
`[1, gate_hidden]` -> `[N, gate_hidden]`), so it isn't checkpoint-compatible
with models trained under the previous shape.

`use_z_gate` (the Mamba-style output gate in `SelectiveSSMSpikingWithConv`,
`SpikingSSMBlock`, and `StackedSpikingSSM`) was already implemented and
tested but defaulted to `False`; it now defaults to `True`, so the standard
pipeline includes output-side selectivity by default instead of requiring
users to know to turn it on. It goes through the same `_warm_start_gate`
calibration as `gin`/`dt`, so it starts in the same healthy, non-collapsed
firing regime (verified across seeds by
`tests/test_diagnostics.py::test_default_initialization_avoids_collapse_when_stacked`,
which now checks 9 gates per 3-layer stack -- gin, dt, and z_gate per layer
-- instead of 6).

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

`torch.compile(..., mode="reduce-overhead")` would go further via CUDA
graphs, but conflicts out of the box with this model's stateful
`self.s`/`syn_state` reassignment pattern (`RuntimeError: accessing tensor
output of CUDAGraphs that has been overwritten...`) -- fixable, but it needs
`torch.compiler.cudagraph_mark_step_begin()` calls and/or switching those
attributes to static buffers updated via `.copy_()`, which wasn't attempted
here. The original `selectivespiking` research codebase this was extracted
from has a documented `--enable-cudagraphs` training flag, so a full CUDA
graph capture of this exact bottleneck is known to be worth pursuing if
`torch.compile` alone isn't enough for your use case.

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
