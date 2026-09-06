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


def test_default_initialization_starts_with_completely_dead_gates():
    """This is a real, verified property of the shipped default init, not a
    hypothetical: at construction, enc/dec biases are zeroed and enc weights
    use PyTorch's small default Linear init, so the pre-threshold membrane
    input never reaches v_threshold=1.0 for realistic bounded inputs. Every
    spiking gate (gin, dt) fires exactly 0% of the time until training moves
    the weights -- entirely via the surrogate gradient's off-threshold slope,
    since the forward spike is a hard 0 throughout this regime.

    This isn't necessarily wrong (the surrogate gradient is nonzero and can
    still bootstrap training), but it's a real characteristic worth knowing:
    the model ships in a fully "collapsed" state and depends on training to
    leave it. If a future init change accidentally makes this worse (e.g.
    an even larger threshold, or a bias that pushes even further from it),
    this test will keep failing for the wrong reason -- reproduce and check
    firing rate directly if so, don't just loosen the threshold.
    """
    torch.manual_seed(0)
    core = SelectiveSSMSpiking(in_dim=1, state_dim=32, gate_hidden=16, readout_dim=8, feat_dim=8)
    seq = torch.rand(50, 4, 1)

    def run():
        core.reset_state(4)
        core.forward_vectorized(seq)

    activities = measure_gate_activity(core, run)
    rates = {a.name: a.firing_rate for a in activities}
    assert rates == {"gin": 0.0, "dt": 0.0}

    with pytest.raises(AssertionError, match="dead gates"):
        assert_no_collapse(activities)


def test_moderate_gate_activity_is_not_flagged_as_collapsed():
    """Once the gates are actually driven into a firing regime (here, by
    scaling up their encoder weights the same way test_core.py's
    "gates actually fire" tests do), activity should land safely between
    the dead and saturated thresholds."""
    torch.manual_seed(0)
    core = SelectiveSSMSpiking(in_dim=1, state_dim=32, gate_hidden=16, readout_dim=8, feat_dim=8)
    with torch.no_grad():
        core.gin.enc.weight.mul_(20.0)
        core.dt.enc.weight.mul_(20.0)
    seq = torch.rand(50, 4, 1)

    def run():
        core.reset_state(4)
        core.forward_vectorized(seq)

    activities = measure_gate_activity(core, run)
    for a in activities:
        assert 0.01 < a.firing_rate < 0.99, f"{a.name} firing rate {a.firing_rate} is at an extreme"
    assert_no_collapse(activities)  # must not raise
