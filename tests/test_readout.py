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


def test_output_shape_and_finite():
    readout = SpikingReadout(in_dim=8, hidden=16, out_dim=4)
    readout.reset(batch_size=5)
    out = readout(torch.randn(5, 8))
    assert out.shape == (5, 4)
    assert torch.isfinite(out).all()
