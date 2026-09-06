import pytest
import torch
import torch.nn as nn

from four_sm import SelectiveSSMSpiking, SpikingReadout, StackedSpikingSSM
from four_sm.diagnostics import GateActivity, assert_no_collapse, measure_gate_activity


class _ConstantSpikeStub(nn.Module):
    """Replaces a SpikingReadout's real LIF neuron with a fixed spike value,
    for testing measure_gate_activity's classification logic in isolation
    from actual LIF threshold-crossing dynamics."""

    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.full_like(z, self.value)


def test_measure_gate_activity_finds_every_gate_by_name():
    model = StackedSpikingSSM(n_layers=2, d_model=8, state_dim=16, gate_hidden=8, feat_dim=8)
    seq = torch.rand(6, 3, 1)

    def run():
        model.reset_state(3)
        model.forward_vectorized(seq)

    names = {a.name for a in measure_gate_activity(model, run)}
    assert names == {"layers.0.ssm.gin", "layers.0.ssm.dt", "layers.1.ssm.gin", "layers.1.ssm.dt"}


def test_measure_gate_activity_returns_empty_for_a_model_without_gates():
    model = nn.Linear(4, 4)

    def run():
        model(torch.randn(2, 4))

    assert measure_gate_activity(model, run) == []


def test_stub_all_zero_spikes_is_flagged_dead():
    readout = SpikingReadout(in_dim=4, hidden=8, out_dim=2)
    readout.lif = _ConstantSpikeStub(0.0)

    def run():
        readout.reset(batch_size=3)
        readout(torch.randn(3, 4))

    (activity,) = measure_gate_activity(readout, run)
    assert activity.firing_rate == 0.0
    assert activity.is_dead
    assert not activity.is_saturated


def test_stub_all_one_spikes_is_flagged_saturated():
    readout = SpikingReadout(in_dim=4, hidden=8, out_dim=2)
    readout.lif = _ConstantSpikeStub(1.0)

    def run():
        readout.reset(batch_size=3)
        readout(torch.randn(3, 4))

    (activity,) = measure_gate_activity(readout, run)
    assert activity.firing_rate == 1.0
    assert activity.is_saturated
    assert not activity.is_dead


class _BernoulliSpikeStub(nn.Module):
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.bernoulli(torch.full_like(z, 0.5))


def test_stub_moderate_spike_rate_is_flagged_neither():
    torch.manual_seed(0)
    readout = SpikingReadout(in_dim=4, hidden=8, out_dim=2)
    readout.lif = _BernoulliSpikeStub()

    def run():
        readout.reset(batch_size=16)
        for _ in range(50):
            readout(torch.randn(16, 4))

    (activity,) = measure_gate_activity(readout, run)
    assert 0.3 < activity.firing_rate < 0.7
    assert not activity.is_dead
    assert not activity.is_saturated


def test_assert_no_collapse_passes_when_nothing_is_flagged():
    assert_no_collapse([GateActivity("gin", 0.3, 100, is_dead=False, is_saturated=False)])


def test_assert_no_collapse_raises_and_names_only_the_flagged_gate():
    activities = [
        GateActivity("gin", 0.0, 100, is_dead=True, is_saturated=False),
        GateActivity("dt", 0.5, 100, is_dead=False, is_saturated=False),
    ]
    with pytest.raises(AssertionError) as excinfo:
        assert_no_collapse(activities)

    message = str(excinfo.value)
    assert "dead gates" in message and "['gin']" in message
    assert "saturated gates" not in message
    # dt's rate is still shown in the trailing "Rates: {...}" summary -- that's
    # deliberate (useful debugging context) -- but it must not be listed as dead.
    assert "['gin', 'dt']" not in message and "['dt', 'gin']" not in message


def test_default_initialization_avoids_collapse():
    """Regression test for a real bug this diagnostic tool found: every
    spiking gate used to fire at *exactly* 0.0 at default init (enc/dec
    biases zeroed, PyTorch's default Linear init keeps enc weights too small
    to ever reach v_threshold=1.0 for this model's actual tanh-bounded
    feature scale), and different gates then escaped that dead state at very
    different, slow (500-1000+ training step) rates -- confirmed by actually
    training a tiny model and watching gin recover in ~250 steps while dt
    was still near-silent at 1000. See SelectiveSSMSpiking._warm_start_gate
    and the README for the fix (a calibrated encoder gain/bias) and the
    seed sweep used to choose it.

    This checks the fix landed and stays landed, across several seeds since
    a single seed could pass by luck even with a marginal fix.
    """
    seq = torch.rand(50, 4, 1)
    for seed in range(8):
        torch.manual_seed(seed)
        core = SelectiveSSMSpiking(
            in_dim=1, state_dim=32, gate_hidden=16, readout_dim=8, feat_dim=8
        )

        def run():
            core.reset_state(4)
            core.forward_vectorized(seq)

        activities = measure_gate_activity(core, run)
        assert_no_collapse(activities)  # must not raise
        for a in activities:
            assert 0.01 < a.firing_rate < 0.99, f"seed={seed} {a.name} rate={a.firing_rate}"


def test_default_initialization_avoids_collapse_when_stacked():
    """Same fix, checked through StackedSpikingSSM (every layer's gin/dt),
    not just a bare SelectiveSSMSpiking."""
    seq = torch.rand(30, 4, 1)
    for seed in range(3):
        torch.manual_seed(seed)
        model = StackedSpikingSSM(n_layers=3, d_model=16, state_dim=32, gate_hidden=8, feat_dim=8)

        def run():
            model.reset_state(4)
            model.forward_vectorized(seq)

        activities = measure_gate_activity(model, run)
        assert len(activities) == 6  # gin + dt for each of 3 layers
        assert_no_collapse(activities)


def test_strongly_scaled_up_gate_activity_is_still_not_flagged_as_collapsed():
    """Pushing well past the default gain still lands safely below saturation
    -- i.e. the warm-start fix isn't teetering right at the collapse boundary
    from the other direction."""
    torch.manual_seed(0)
    core = SelectiveSSMSpiking(in_dim=1, state_dim=32, gate_hidden=16, readout_dim=8, feat_dim=8)
    with torch.no_grad():
        core.gin.enc.weight.mul_(5.0)
        core.dt.enc.weight.mul_(5.0)
    seq = torch.rand(50, 4, 1)

    def run():
        core.reset_state(4)
        core.forward_vectorized(seq)

    activities = measure_gate_activity(core, run)
    for a in activities:
        assert 0.01 < a.firing_rate < 0.99, f"{a.name} firing rate {a.firing_rate} is at an extreme"
    assert_no_collapse(activities)  # must not raise
