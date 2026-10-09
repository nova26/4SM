import pytest
import torch

from four_sm import SelectiveSSMSpiking, SelectiveSSMSpikingWithConv
from four_sm.functional import safe_beta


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


def test_conv_step_matches_forward_vectorized():
    """step() maintains a bounded rolling buffer for the causal conv instead
    of forward_vectorized()'s whole-window recompute -- this is the O(1)
    real-time inference path (see step()'s docstring). Must agree with
    forward_vectorized() exactly, the same property test_step_matches_
    forward_vectorized checks for the no-conv base class."""
    conv_core = SelectiveSSMSpikingWithConv(
        in_dim=3, state_dim=16, gate_hidden=8, readout_dim=4, feat_dim=8, conv_kernel=4
    )
    T, B = 15, 3
    seq = torch.rand(T, B, 3)

    conv_core.reset_state(B)
    vectorized = conv_core.forward_vectorized(seq)

    conv_core.reset_state(B)
    stepwise = torch.stack([conv_core.step(seq[t], seq[t]) for t in range(T)], dim=0)

    torch.testing.assert_close(vectorized, stepwise, atol=1e-5, rtol=1e-4)


def test_conv_step_matches_forward_vectorized_when_gates_actually_fire():
    """Same as above, with the gates (and z_gate) forced to spike so
    agreement can't be a coincidence of a constant, never-firing gate."""
    conv_core = SelectiveSSMSpikingWithConv(
        in_dim=3, state_dim=16, gate_hidden=8, readout_dim=4, feat_dim=8,
        conv_kernel=4, use_z_gate=True,
    )
    with torch.no_grad():
        conv_core.gin.enc.weight.mul_(20.0)
        conv_core.gin.dec.bias.add_(0.5)
        conv_core.dt.enc.weight.mul_(20.0)
        conv_core.dt.dec.bias.add_(0.5)
        conv_core.z_gate.enc.weight.mul_(20.0)
        conv_core.z_gate.dec.bias.add_(0.5)

    T, B = 10, 3
    seq = torch.rand(T, B, 3)

    conv_core.reset_state(B)
    vectorized = conv_core.forward_vectorized(seq)

    conv_core.reset_state(B)
    stepwise = torch.stack([conv_core.step(seq[t], seq[t]) for t in range(T)], dim=0)

    torch.testing.assert_close(vectorized, stepwise, atol=1e-5, rtol=1e-4)


def test_conv_step_matches_forward_vectorized_at_kernel_boundary():
    """T shorter than, equal to, and one more than conv_kernel all exercise
    different amounts of the zero-padded region of the rolling buffer --
    check each explicitly rather than trusting one T to cover all of them."""
    conv_core = SelectiveSSMSpikingWithConv(
        in_dim=2, state_dim=8, gate_hidden=4, readout_dim=4, feat_dim=4, conv_kernel=4
    )
    B = 2
    for T in (1, 3, 4, 5):
        seq = torch.rand(T, B, 2)
        conv_core.reset_state(B)
        vectorized = conv_core.forward_vectorized(seq)
        conv_core.reset_state(B)
        stepwise = torch.stack([conv_core.step(seq[t], seq[t]) for t in range(T)], dim=0)
        torch.testing.assert_close(vectorized, stepwise, atol=1e-5, rtol=1e-4)


def test_conv_step_is_o1_buffer_not_growing():
    """The whole point: the rolling buffer must stay conv_kernel-sized no
    matter how many ticks have been stepped, not grow with history."""
    conv_core = SelectiveSSMSpikingWithConv(
        in_dim=1, state_dim=8, feat_dim=4, readout_dim=4, conv_kernel=4
    )
    B = 2
    conv_core.reset_state(B)
    for _ in range(50):
        conv_core.step(torch.rand(B, 1), torch.rand(B, 1))
    assert conv_core._conv_buf.shape == (B, 1, 4)


def test_with_conv_gradients_flow_to_all_parameters():
    conv_core = SelectiveSSMSpikingWithConv(
        in_dim=1, state_dim=16, gate_hidden=8, readout_dim=4, feat_dim=8, use_z_gate=True
    )
    B = 3
    seq = torch.rand(7, B, 1)
    conv_core.reset_state(B)
    out = conv_core.forward_vectorized(seq)
    out.sum().backward()
    missing = [name for name, p in conv_core.named_parameters() if p.grad is None]
    assert not missing, f"parameters with no gradient: {missing}"


def test_batch_independence(core):
    """No batch-mixing operation (e.g. batchnorm) should exist in this model:
    stacking two sequences into one batch must give the same per-sequence
    output as running them one at a time."""
    T = 9
    seq_a = torch.rand(T, 1, 1)
    seq_b = torch.rand(T, 1, 1)
    batched = torch.cat([seq_a, seq_b], dim=1)  # [T, 2, 1]

    core.reset_state(2)
    out_batched = core.forward_vectorized(batched)

    core.reset_state(1)
    out_a = core.forward_vectorized(seq_a)
    core.reset_state(1)
    out_b = core.forward_vectorized(seq_b)

    torch.testing.assert_close(out_batched[:, 0], out_a[:, 0], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(out_batched[:, 1], out_b[:, 0], atol=1e-5, rtol=1e-4)


def test_with_conv_variant_is_causal():
    """Output at timestep t must not depend on inputs at t' > t: changing only
    the last timestep of the sequence must leave every earlier output alone."""
    conv_core = SelectiveSSMSpikingWithConv(
        in_dim=1, state_dim=16, gate_hidden=8, readout_dim=4, feat_dim=8, conv_kernel=4
    )
    T, B = 10, 2
    seq = torch.rand(T, B, 1)
    seq_changed_future = seq.clone()
    seq_changed_future[-1] = torch.rand(B, 1)  # perturb only the final timestep

    conv_core.reset_state(B)
    out_a = conv_core.forward_vectorized(seq)
    conv_core.reset_state(B)
    out_b = conv_core.forward_vectorized(seq_changed_future)

    torch.testing.assert_close(out_a[:-1], out_b[:-1])


def test_single_timestep_sequence(core):
    """T=1 is a degenerate but valid sequence length."""
    B = 2
    core.reset_state(B)
    out = core.forward_vectorized(torch.rand(1, B, 1))
    assert out.shape == (1, B, 8)
    assert torch.isfinite(out).all()


def test_c_rank_override_changes_low_rank_projection_shape():
    core = SelectiveSSMSpiking(in_dim=1, state_dim=32, feat_dim=8, readout_dim=8, c_rank=5)
    assert core.c_rank == 5
    assert core.c_proj_left.shape == (32, 5)
    assert core.c_proj_right.shape == (5, 8)


def test_max_seq_len_changes_initial_time_constants():
    """logA's initial log-spaced time constants span [1, max_seq_len] steps;
    changing max_seq_len must actually change that initialization, not be
    silently ignored."""
    torch.manual_seed(0)
    default = SelectiveSSMSpiking(in_dim=1, state_dim=16, feat_dim=4, readout_dim=4)
    torch.manual_seed(0)
    custom = SelectiveSSMSpiking(
        in_dim=1, state_dim=16, feat_dim=4, readout_dim=4, max_seq_len=100.0
    )
    assert not torch.allclose(default.logA, custom.logA)


def test_feature_gain_engages_tanh_range_without_saturating():
    """xmix = tanh(x_proj(feat(x))) used to have std ~0.2 with PyTorch's
    default Linear init (0% of values ever exceeding |x|=0.9), starving every
    downstream selective mechanism (gin, dt, b_in, c_network) of signal --
    the shared root cause behind the gate-collapse fix in _warm_start_gate.
    feature_gain scales x_proj so xmix's std roughly doubles, without
    pushing meaningfully into tanh's saturated region."""
    seq = torch.rand(50, 8, 1)
    for seed in range(5):
        torch.manual_seed(seed)
        default_gain = SelectiveSSMSpiking(
            in_dim=1, state_dim=32, feat_dim=8, readout_dim=8, feature_gain=1.0
        )
        torch.manual_seed(seed)
        core = SelectiveSSMSpiking(in_dim=1, state_dim=32, feat_dim=8, readout_dim=8)

        with torch.no_grad():
            seq_flat = seq.reshape(-1, 1)
            xmix_weak = torch.tanh(default_gain.x_proj(default_gain.feat(seq_flat)))
            xmix = torch.tanh(core.x_proj(core.feat(seq_flat)))

        assert xmix.std() > 1.5 * xmix_weak.std(), f"seed={seed}: gain didn't meaningfully help"
        assert (xmix.abs() > 0.95).float().mean() < 0.1, f"seed={seed}: over-saturated"


def test_tiny_state_dim_does_not_crash():
    """c_rank defaults to min(128, state_dim // 2), which used to divide by
    zero at init (1.0 / sqrt(c_rank)) for state_dim in {0, 1}. It must fall
    back to at least rank 1 instead."""
    core = SelectiveSSMSpiking(in_dim=1, state_dim=1, feat_dim=4, readout_dim=4)
    assert core.c_rank == 1
    core.reset_state(2)
    out = core.forward_vectorized(torch.rand(5, 2, 1))
    assert torch.isfinite(out).all()


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA device to exercise device=0"
)
def test_reset_state_accepts_int_device_zero(core):
    """device=0 is an ordinary way to name the first CUDA device. A prior
    `device or self.s.device` implementation treated int 0 as falsy and
    silently placed state on the wrong device instead of cuda:0."""
    core.reset_state(2, device=0)
    assert core.s.device.type == "cuda"
    assert core.gin.syn_state.device.type == "cuda"
    assert core.dt.syn_state.device.type == "cuda"


def test_state_dict_keys_are_stable(core):
    """Guards checkpoint compatibility: a refactor that silently renames a
    parameter/buffer would otherwise only be noticed when loading old weights.
    Note "s" (the recurrent state) is intentionally absent: it's registered
    with persistent=False since it's batch-size dependent, not a learned weight.
    """
    expected = {
        "logA",
        "b",
        "b_in.weight",
        "b_in.bias",
        "c_network.0.weight",
        "c_network.0.bias",
        "c_network.1.weight",
        "c_network.1.bias",
        "c_network.3.weight",
        "c_network.3.bias",
        "c_proj_left",
        "c_proj_right",
        "feat.0.weight",
        "feat.0.bias",
        "feat.2.weight",
        "feat.2.bias",
        "x_proj.weight",
        "x_proj.bias",
        "gin.enc.weight",
        "gin.enc.bias",
        "gin.dec.weight",
        "gin.dec.bias",
        "dt.enc.weight",
        "dt.enc.bias",
        "dt.dec.weight",
        "dt.dec.bias",
        "dt_bias",
        "u_proj.weight",
        "u_proj.bias",
    }
    assert set(core.state_dict().keys()) == expected
    assert "s" not in core.state_dict()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="torch.compile perf path is GPU-oriented")
def test_step_from_precomputed_is_compilable_and_matches_eager(core):
    """_step_from_precomputed exists specifically to be torch.compile-able:
    forward_vectorized spends >99% of its time in this per-timestep loop
    (profiled at T=784), and compiling just this method (not the whole
    unrolled loop, which is impractically slow to trace) measured a ~2.5x
    speedup with negligible one-time compile cost. This isn't a timing
    assertion (unreliable across CI hardware) -- just confirms compiling it
    doesn't break and stays numerically close to eager."""
    device = torch.device("cuda")
    core = core.to(device)
    compiled = SelectiveSSMSpiking(
        in_dim=1, state_dim=32, gate_hidden=16, readout_dim=8, feat_dim=8
    ).to(device)
    compiled.load_state_dict(core.state_dict())
    compiled._step_from_precomputed = torch.compile(compiled._step_from_precomputed)

    T, B = 20, 4
    seq = torch.rand(T, B, 1, device=device)

    core.reset_state(B, device=device)
    compiled.reset_state(B, device=device)
    with torch.no_grad():
        out_eager = core.forward_vectorized(seq)
        out_compiled = compiled.forward_vectorized(seq)

    torch.testing.assert_close(out_eager, out_compiled, atol=1e-3, rtol=1e-3)


def test_gin_is_a_global_scalar(core):
    """gin was briefly made per-channel (SpikingReadout(..., out_dim=N)),
    matching dt/b_sel's granularity, on the theory that it would add useful
    selectivity. A real pMNIST comparison (same seed, real data, per-channel
    vs. scalar gin) showed no accuracy benefit and ~15% slower steps, so it
    was reverted -- see CHANGELOG.md. This locks in the reverted (scalar)
    shape so it doesn't silently drift back without going through the same
    kind of real-task evidence next time."""
    assert core.gin.dec.out_features == 1


# ---------------------------------------------------------------------------
# Opt-in options for high-dimensional inputs: direct_gates, unit_gain_state
# ---------------------------------------------------------------------------


def test_new_options_default_to_the_original_behaviour():
    """Both flags default to False, so existing models, checkpoints and results are unchanged."""
    torch.manual_seed(1)
    default = SelectiveSSMSpikingWithConv(in_dim=8, state_dim=16, gate_hidden=8, readout_dim=8, feat_dim=8)
    torch.manual_seed(1)
    explicit = SelectiveSSMSpikingWithConv(
        in_dim=8, state_dim=16, gate_hidden=8, readout_dim=8, feat_dim=8, direct_gates=False, unit_gain_state=False
    )
    assert default.state_dict().keys() == explicit.state_dict().keys()
    seq = torch.randn(10, 2, 8)
    default.reset_state(2)
    explicit.reset_state(2)
    torch.testing.assert_close(default.forward_vectorized(seq), explicit.forward_vectorized(seq))
    a = -torch.exp(default.logA)
    dt = torch.full((2, 16), 0.05)
    phi, beta = default._discretize(a, dt)
    torch.testing.assert_close(beta, safe_beta(a, dt))  # the original ~dt gain, unchanged


def test_unit_gain_state_makes_the_state_a_moving_average():
    """With beta = 1 - phi a constant injection settles to that injection (gain 1);
    with the default beta ~ dt it settles to roughly injection * dt / (1 - phi), hundreds of times larger
    for slow channels."""
    core = SelectiveSSMSpiking(in_dim=1, state_dim=8, gate_hidden=4, readout_dim=4, feat_dim=4, unit_gain_state=True)
    a = -torch.exp(core.logA)
    dt = torch.full((1, 8), 0.1)
    phi, beta = core._discretize(a, dt)
    torch.testing.assert_close(beta, 1.0 - phi)
    s = torch.zeros(1, 8)
    for _ in range(20000):
        s = phi * s + beta * 1.0
    # slow channels (phi ~ 1) take long to settle; the fast ones must be at 1 already
    assert torch.allclose(s[:, :2], torch.ones(1, 2), atol=1e-3)
    assert torch.all(s <= 1.0 + 1e-4)
    default = SelectiveSSMSpiking(in_dim=1, state_dim=8, gate_hidden=4, readout_dim=4, feat_dim=4)
    phi_d, beta_d = default._discretize(-torch.exp(default.logA), dt)
    assert (beta_d / (1.0 - phi_d)).max() > 10.0  # the default gain is far above 1 for slow channels


def test_direct_gates_require_feat_dim_equal_to_in_dim():
    with pytest.raises(ValueError, match="feat_dim must equal in_dim"):
        SelectiveSSMSpiking(in_dim=8, state_dim=8, gate_hidden=4, readout_dim=4, feat_dim=4, direct_gates=True)


def test_direct_gates_read_the_input_without_a_bottleneck():
    core = SelectiveSSMSpiking(in_dim=8, state_dim=8, gate_hidden=4, readout_dim=4, feat_dim=8, direct_gates=True)
    assert isinstance(core.feat, torch.nn.Identity) and isinstance(core.x_proj, torch.nn.Identity)
    assert not list(core.feat.parameters()) and not list(core.x_proj.parameters())
    seq = torch.randn(7, 2, 8)
    core.reset_state(2)
    out = core.forward_vectorized(seq)
    assert out.shape == (7, 2, 4) and torch.isfinite(out).all()


@pytest.mark.parametrize("direct_gates,unit_gain_state", [(True, False), (False, True), (True, True)])
def test_conv_step_matches_forward_vectorized_with_new_options(direct_gates, unit_gain_state):
    """The real-time step() path must still agree with the whole-sequence path under each option."""
    core = SelectiveSSMSpikingWithConv(
        in_dim=8,
        state_dim=16,
        gate_hidden=8,
        readout_dim=8,
        feat_dim=8,
        use_z_gate=True,
        direct_gates=direct_gates,
        unit_gain_state=unit_gain_state,
    )
    with torch.no_grad():  # force the gates to spike so agreement is not a coincidence of constant gates
        for gate in (core.gin, core.dt, core.z_gate):
            gate.enc.weight.mul_(20.0)
            gate.dec.bias.add_(0.5)
    T, B = 12, 3
    seq = torch.randn(T, B, 8)
    core.reset_state(B)
    vectorized = core.forward_vectorized(seq)
    core.reset_state(B)
    stepwise = torch.stack([core.step(seq[t], seq[t]) for t in range(T)], dim=0)
    torch.testing.assert_close(vectorized, stepwise, atol=1e-5, rtol=1e-4)


def test_gradients_flow_to_all_parameters_with_new_options():
    core = SelectiveSSMSpikingWithConv(
        in_dim=8, state_dim=16, gate_hidden=8, readout_dim=8, feat_dim=8, direct_gates=True, unit_gain_state=True
    )
    core.reset_state(2)
    core.forward_vectorized(torch.randn(9, 2, 8)).sum().backward()
    missing = [n for n, p in core.named_parameters() if p.grad is None]
    assert not missing, f"no gradient for: {missing}"


# --- event-driven time (time_scale) -----------------------------------------------------------------------------


def _spiking_conv_core(**kw):
    core = SelectiveSSMSpikingWithConv(in_dim=8, state_dim=16, gate_hidden=8, readout_dim=8, feat_dim=8, use_z_gate=True, **kw)
    with torch.no_grad():  # force the gates to spike
        for gate in (core.gin, core.dt, core.z_gate):
            gate.enc.weight.mul_(20.0)
            gate.dec.bias.add_(0.5)
    return core


def test_time_scale_none_and_ones_reproduce_the_default():
    core = _spiking_conv_core()
    seq = torch.randn(10, 3, 8)
    core.reset_state(3)
    base = core.forward_vectorized(seq)
    core.reset_state(3)
    ones = core.forward_vectorized(seq, torch.ones(10, 3))
    torch.testing.assert_close(base, ones)


@pytest.mark.parametrize("unit_gain_state", [False, True])
def test_time_scale_zero_holds_the_state_while_the_default_leaks(unit_gain_state):
    """With no input activity (scale 0) the state must not decay; with the default clock it does."""
    core = SelectiveSSMSpiking(in_dim=4, state_dim=16, gate_hidden=8, readout_dim=4, feat_dim=4, unit_gain_state=unit_gain_state)
    with torch.no_grad():
        core.logA.fill_(0.0)  # a = -1: fast decay, so the leak is unmistakable
        if core.u_proj.bias is not None:
            core.u_proj.bias.zero_()  # otherwise silence still injects the bias and the state settles at a nonzero point
    x = torch.randn(1, 4).abs() + 0.5
    core.reset_state(1)
    for _ in range(5):
        core.step(x, x)
    s_before = core.s.clone()
    for _ in range(300):
        core.step(torch.zeros(1, 4), torch.zeros(1, 4), time_scale=torch.zeros(1))
    held = core.s.clone()
    core.s.copy_(s_before)
    for _ in range(300):
        core.step(torch.zeros(1, 4), torch.zeros(1, 4))
    leaked = core.s.clone()
    assert (held - s_before).abs().max() <= 1e-3 * s_before.abs().max()  # phi is clamped at 1 - 1e-6 per step
    assert leaked.abs().max() < 0.1 * s_before.abs().max()


def test_time_scale_step_matches_forward_vectorized():
    core = _spiking_conv_core(direct_gates=True, unit_gain_state=True)
    T, B = 12, 3
    seq = torch.randn(T, B, 8)
    ts = torch.rand(T, B)
    ts[4:7] = 0.0
    core.reset_state(B)
    vectorized = core.forward_vectorized(seq, ts)
    core.reset_state(B)
    stepwise = torch.stack([core.step(seq[t], seq[t], ts[t]) for t in range(T)], dim=0)
    torch.testing.assert_close(vectorized, stepwise, atol=1e-5, rtol=1e-4)


def test_time_scale_base_class_step_matches_forward_vectorized():
    core = SelectiveSSMSpiking(in_dim=8, state_dim=16, gate_hidden=8, readout_dim=8, feat_dim=8)
    with torch.no_grad():
        for gate in (core.gin, core.dt):
            gate.enc.weight.mul_(20.0)
            gate.dec.bias.add_(0.5)
    T, B = 10, 2
    seq, ts = torch.randn(T, B, 8), torch.rand(T, B)
    core.reset_state(B)
    vectorized = core.forward_vectorized(seq, ts)
    core.reset_state(B)
    stepwise = torch.stack([core.step(seq[t], seq[t], ts[t]) for t in range(T)], dim=0)
    torch.testing.assert_close(vectorized, stepwise, atol=1e-5, rtol=1e-4)


def test_time_scale_gradients_reach_the_parameters():
    core = _spiking_conv_core()
    core.reset_state(2)
    core.forward_vectorized(torch.randn(9, 2, 8), torch.rand(9, 2)).sum().backward()
    missing = [n for n, p in core.named_parameters() if p.grad is None]
    assert not missing, f"no gradient for: {missing}"


def test_event_time_scale_mapping_and_validation():
    from four_sm import event_time_scale

    act = torch.tensor([0.0, 5.0, 10.0, 15.0, 20.0, 40.0])
    torch.testing.assert_close(event_time_scale(act, 5.0, 20.0), torch.tensor([0.0, 0.0, 1 / 3, 2 / 3, 1.0, 1.0]))
    torch.testing.assert_close(event_time_scale(act, 5.0, 20.0, power=2.0)[2], torch.tensor(1 / 9))
    with pytest.raises(ValueError):
        event_time_scale(act, 5.0, 5.0)
