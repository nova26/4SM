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


def test_step_matches_forward_vectorized(core):
    """The stepwise recurrence and the vectorized batch path must agree exactly.

    forward_vectorized() only batches the memoryless parts of the model
    (feature extraction, B(x), C(x)); the spiking gates (gin, dt) are
    advanced one timestep at a time internally, same as calling step() in a
    loop, so their LIF/EMA memory carries over identically in both paths.
    """
    T, B = 12, 3
    seq = torch.rand(T, B, 1)

    core.reset_state(B)
    vectorized = core.forward_vectorized(seq)

    core.reset_state(B)
    stepwise = torch.stack([core.step(seq[t], seq[t]) for t in range(T)], dim=0)

    torch.testing.assert_close(vectorized, stepwise, atol=1e-5, rtol=1e-4)


def test_step_matches_forward_vectorized_when_gates_actually_fire(core):
    """Same as above, but with the gates forced to spike.

    At default init the spiking gates never cross threshold and output a
    constant, which would make the two paths agree by coincidence even if
    their recurrent state handling were wrong. Forcing real spiking activity
    here means an agreement failure can only be caused by an actual
    step()/forward_vectorized() state-handling bug.
    """
    with torch.no_grad():
        core.gin.enc.weight.mul_(20.0)
        core.gin.dec.bias.add_(0.5)
        core.dt.enc.weight.mul_(20.0)
        core.dt.dec.bias.add_(0.5)

    T, B = 8, 3
    seq = torch.rand(T, B, 1)

    core.reset_state(B)
    vectorized = core.forward_vectorized(seq)

    core.reset_state(B)
    stepwise = torch.stack([core.step(seq[t], seq[t]) for t in range(T)], dim=0)

    torch.testing.assert_close(vectorized, stepwise, atol=1e-5, rtol=1e-4)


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
