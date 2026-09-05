import pytest
import torch

from four_sm import SelectiveSSMSpiking, SelectiveSSMSpikingWithConv


@pytest.fixture
def core():
    return SelectiveSSMSpiking(in_dim=1, state_dim=32, gate_hidden=16, readout_dim=8, feat_dim=8)


def test_forward_vectorized_shape_and_finite(core):
    T, B = 20, 4
    seq = torch.rand(T, B, 1)
    core.reset_state(B)
    out = core.forward_vectorized(seq)
    assert out.shape == (T, B, 8)
    assert torch.isfinite(out).all()


def test_step_matches_forward_vectorized_at_first_timestep(core):
    """Both paths start from a freshly-reset gate state, so t=0 must agree exactly."""
    T, B = 12, 3
    seq = torch.rand(T, B, 1)

    core.reset_state(B)
    vectorized = core.forward_vectorized(seq)

    core.reset_state(B)
    first_step = core.step(seq[0], seq[0])

    torch.testing.assert_close(vectorized[0], first_step, atol=1e-5, rtol=1e-4)


def test_step_and_forward_vectorized_diverge_once_gates_fire(core):
    """Documents a real, load-bearing property of the upstream model (see README):

    forward_vectorized() computes every timestep's spiking gates in a single
    batched call, so the gates' own LIF/EMA memory does not carry over between
    timesteps the way it does when step() is called once per timestep. The two
    paths are therefore only guaranteed to agree at t=0 (see the test above).
    This test forces the gates to actually spike (at default init they output a
    constant, which would make the two paths agree by coincidence, not design)
    and asserts they diverge by t=1 as expected -- so a future change that
    accidentally makes them agree (or a spikingjelly upgrade that changes LIF
    statefulness) gets caught here rather than silently changing model behavior.
    """
    with torch.no_grad():
        core.gin.enc.weight.mul_(20.0)
        core.gin.dec.bias.add_(0.5)
        core.dt.enc.weight.mul_(20.0)
        core.dt.dec.bias.add_(0.5)

    T, B = 5, 3
    seq = torch.rand(T, B, 1)

    core.reset_state(B)
    vectorized = core.forward_vectorized(seq)

    core.reset_state(B)
    stepwise = torch.stack([core.step(seq[t], seq[t]) for t in range(T)], dim=0)

    torch.testing.assert_close(vectorized[0], stepwise[0], atol=1e-5, rtol=1e-4)
    assert (vectorized[1] - stepwise[1]).abs().max() > 1e-3


def test_state_matrix_eigenvalues_are_negative(core):
    a = -torch.exp(core.logA)
    assert torch.all(a < 0)


def test_gradients_flow_to_all_parameters(core):
    B = 4
    seq = torch.rand(6, B, 1)
    core.reset_state(B)
    out = core.forward_vectorized(seq)
    out.sum().backward()
    missing = [name for name, p in core.named_parameters() if p.grad is None]
    assert not missing, f"parameters with no gradient: {missing}"


def test_reset_state_clears_recurrent_state(core):
    B = 4
    core.reset_state(B)
    core.forward_vectorized(torch.rand(5, B, 1))
    assert torch.any(core.s != 0)
    core.reset_state(B)
    assert torch.all(core.s == 0)


def test_with_conv_variant_output_shape():
    conv_core = SelectiveSSMSpikingWithConv(
        in_dim=4,
        state_dim=16,
        gate_hidden=8,
        readout_dim=4,
        feat_dim=8,
        conv_kernel=3,
        use_z_gate=True,
    )
    T, B = 10, 2
    seq = torch.rand(T, B, 4)
    conv_core.reset_state(B)
    out = conv_core.forward_vectorized(seq)
    assert out.shape == (T, B, 4)
    assert torch.isfinite(out).all()


def test_with_conv_variant_step_not_supported():
    conv_core = SelectiveSSMSpikingWithConv(in_dim=1, state_dim=8, feat_dim=4, readout_dim=4)
    with pytest.raises(NotImplementedError):
        conv_core.step(torch.zeros(1, 1), torch.zeros(1, 1))
