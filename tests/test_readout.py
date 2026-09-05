import pytest
import torch

from four_sm import SpikingReadout


def test_forward_before_reset_raises():
    readout = SpikingReadout(in_dim=8, hidden=16, out_dim=4)
    with pytest.raises(RuntimeError, match="Call reset"):
        readout(torch.randn(2, 8))


def test_batch_size_mismatch_raises():
    readout = SpikingReadout(in_dim=8, hidden=16, out_dim=4)
    readout.reset(batch_size=2)
    with pytest.raises(RuntimeError, match="Batch size mismatch"):
        readout(torch.randn(3, 8))


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA device to exercise device=0"
)
def test_reset_accepts_int_device_zero():
    """device=0 is an ordinary way to name the first CUDA device. A prior
    `device or next(self.parameters()).device` implementation treated int 0
    as falsy and silently placed syn_state on the wrong device."""
    readout = SpikingReadout(in_dim=4, hidden=8, out_dim=2)
    readout.reset(batch_size=3, device=0)
    assert readout.syn_state.device.type == "cuda"


def test_output_shape_and_finite():
    readout = SpikingReadout(in_dim=8, hidden=16, out_dim=4)
    readout.reset(batch_size=5)
    out = readout(torch.randn(5, 8))
    assert out.shape == (5, 4)
    assert torch.isfinite(out).all()


def test_forward_is_deterministic():
    """No dropout/sampling in the readout path -- same input, same output."""
    torch.manual_seed(0)
    readout = SpikingReadout(in_dim=8, hidden=16, out_dim=4)
    x = torch.randn(3, 8)

    readout.reset(batch_size=3)
    out1 = readout(x)
    readout.reset(batch_size=3)
    out2 = readout(x)

    torch.testing.assert_close(out1, out2)


def test_reset_gives_the_same_trajectory_as_a_fresh_instance():
    """reset() must fully clear both the LIF membrane and the EMA synapse state,
    not just syn_state -- otherwise a reused module drifts from a fresh one."""
    torch.manual_seed(0)
    readout = SpikingReadout(in_dim=6, hidden=12, out_dim=3)
    fresh = SpikingReadout(in_dim=6, hidden=12, out_dim=3)
    fresh.load_state_dict(readout.state_dict())

    xs = [torch.randn(2, 6) for _ in range(5)]

    readout.reset(batch_size=2)
    for x in xs:
        readout(x)

    # Reuse the same (now "dirty") module for an unrelated sequence.
    readout.reset(batch_size=2)
    out_reused = readout(xs[0])

    fresh.reset(batch_size=2)
    out_fresh = fresh(xs[0])

    torch.testing.assert_close(out_reused, out_fresh)


def test_ema_alpha_zero_syn_state_equals_current_readout():
    """syn_state = alpha * syn_state_prev + (1 - alpha) * y. At alpha=0 this
    collapses to syn_state == y, regardless of prior syn_state -- verified
    directly against the pre-EMA output of self.dec, not just inferred.

    Note this only nixes the *synaptic EMA's* memory: the LIF neuron's own
    membrane potential still carries over between calls independently of
    syn_alpha, so this does not make the module fully history-independent.
    """
    torch.manual_seed(0)
    readout = SpikingReadout(in_dim=4, hidden=8, out_dim=2, syn_alpha=0.0)
    captured = {}
    handle = readout.dec.register_forward_hook(
        lambda m, i, o: captured.setdefault("y", o.detach().clone())
    )

    readout.reset(batch_size=2)
    readout(torch.randn(2, 4))  # unrelated history; must have zero influence below
    out = readout(torch.randn(2, 4))
    handle.remove()

    torch.testing.assert_close(out, captured["y"])


def test_ema_alpha_one_freezes_syn_state_at_zero():
    """At alpha=1, syn_state = 1 * syn_state_prev + 0 * y never leaves its
    zero initial value, no matter what the input is."""
    torch.manual_seed(0)
    readout = SpikingReadout(in_dim=4, hidden=8, out_dim=2, syn_alpha=1.0)
    readout.reset(batch_size=2)
    out = None
    for _ in range(5):
        out = readout(torch.randn(2, 4))
    torch.testing.assert_close(out, torch.zeros_like(out))
