# 4SM

A selective diagonal state-space model (SSM) with spiking (LIF) gates —
a Mamba-style selective SSM where the gates that produce the per-step
timestep, input scaling, and readout are implemented as spiking neurons
instead of plain MLPs.

This repo packages the core model architecture only (no training loop,
dataset loaders, or experiment scripts) — extracted and cleaned up from the
`selectivespiking` research codebase for standalone reuse.

## Install

```bash
pip install -e ".[dev]"
```

Requires Python >= 3.10, PyTorch >= 2.3, and [SpikingJelly](https://github.com/fangwei123456/spikingjelly) >= 0.0.0.0.14.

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

## Testing

```bash
pytest
```

Tests cover output shapes, gradient flow through every parameter, numerical
stability of the state matrix, the stateful `SpikingReadout` contract, and
the `step()`/`forward_vectorized()` equivalence documented above.

## License

MIT — see [LICENSE](LICENSE).
