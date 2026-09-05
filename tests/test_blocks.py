import torch

from four_sm import SpikingSSMBlock, StackedSpikingSSM


def test_spiking_ssm_block_shape_and_residual():
    d_model = 12
    block = SpikingSSMBlock(d_model=d_model, state_dim=16, gate_hidden=8, feat_dim=8)
    T, B = 9, 3
    x = torch.randn(T, B, d_model)
    block.reset_state(B)
    out = block(x)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_stacked_spiking_ssm_shape():
    d_model = 10
    model = StackedSpikingSSM(n_layers=2, d_model=d_model, state_dim=16, gate_hidden=8, feat_dim=8)
    T, B = 15, 2
    seq = torch.rand(T, B, 1)
    model.reset_state(B)
    out = model.forward_vectorized(seq)
    assert out.shape == (T, B, d_model)
    assert torch.isfinite(out).all()


def test_stacked_spiking_ssm_gradients_flow():
    model = StackedSpikingSSM(n_layers=2, d_model=8, state_dim=16, gate_hidden=8, feat_dim=8)
    B = 2
    seq = torch.rand(10, B, 1)
    model.reset_state(B)
    out = model.forward_vectorized(seq)
    out.sum().backward()
    missing = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"parameters with no gradient: {missing}"


def test_stacked_spiking_ssm_with_z_gate():
    model = StackedSpikingSSM(
        n_layers=2, d_model=8, state_dim=16, gate_hidden=8, feat_dim=8, use_z_gate=True
    )
    B = 2
    seq = torch.rand(7, B, 1)
    model.reset_state(B)
    out = model.forward_vectorized(seq)
    assert out.shape == (7, B, 8)
    assert torch.isfinite(out).all()
