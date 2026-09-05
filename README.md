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

### A note on `step()` vs `forward_vectorized()`

`SelectiveSSMSpiking.step()` (single timestep) and `forward_vectorized()`
(whole sequence) are **not numerically identical**, by design of the
upstream research code: `forward_vectorized()` computes the spiking gates
for every timestep in one batched call for training throughput, so the
gates' own internal state (`SpikingReadout`'s LIF/EMA memory) does not
accumulate across time the way it does when `step()` is called once per
timestep. The main SSM recurrent state (`s`) itself is identical in both
paths. If you need gate behavior that is faithful to true sequential
(online) inference, drive the model with `step()`.

## Testing

```bash
pytest
```

Tests cover output shapes, gradient flow through every parameter, numerical
stability of the state matrix, the stateful `SpikingReadout` contract, and
the `step()`/`forward_vectorized()` relationship documented above.

## License

MIT — see [LICENSE](LICENSE).
