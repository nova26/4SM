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


def test_spiking_ssm_block_gradients_flow():
    d_model = 8
    block = SpikingSSMBlock(d_model=d_model, state_dim=16, gate_hidden=8, feat_dim=8)
    B = 3
    x = torch.randn(9, B, d_model)
    block.reset_state(B)
    out = block(x)
    out.sum().backward()
    missing = [name for name, p in block.named_parameters() if p.grad is None]
    assert not missing, f"parameters with no gradient: {missing}"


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


def test_stacked_spiking_ssm_is_causal():
    """Output at timestep t must not depend on inputs at t' > t."""
    model = StackedSpikingSSM(n_layers=2, d_model=8, state_dim=16, gate_hidden=8, feat_dim=8)
    model.eval()  # dropout would otherwise make the two runs incomparable
    T, B = 10, 2
    seq = torch.rand(T, B, 1)
    seq_changed_future = seq.clone()
    seq_changed_future[-1] = torch.rand(B, 1)

    model.reset_state(B)
    out_a = model.forward_vectorized(seq)
    model.reset_state(B)
    out_b = model.forward_vectorized(seq_changed_future)

    torch.testing.assert_close(out_a[:-1], out_b[:-1])


def test_stacked_spiking_ssm_batch_independence():
    """Running two sequences together in a batch must match running them
    separately -- no LayerNorm or other op in the stack should mix samples."""
    model = StackedSpikingSSM(
        n_layers=2, d_model=8, state_dim=16, gate_hidden=8, feat_dim=8, dropout=0.0
    )
    model.eval()
    T = 8
    seq_a = torch.rand(T, 1, 1)
    seq_b = torch.rand(T, 1, 1)
    batched = torch.cat([seq_a, seq_b], dim=1)

    model.reset_state(2)
    out_batched = model.forward_vectorized(batched)

    model.reset_state(1)
    out_a = model.forward_vectorized(seq_a)
    model.reset_state(1)
    out_b = model.forward_vectorized(seq_b)

    torch.testing.assert_close(out_batched[:, 0], out_a[:, 0], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(out_batched[:, 1], out_b[:, 0], atol=1e-5, rtol=1e-4)


def test_stacked_spiking_ssm_eval_mode_is_deterministic():
    """model.eval() must disable dropout's randomness for reproducible inference."""
    model = StackedSpikingSSM(
        n_layers=2, d_model=8, state_dim=16, gate_hidden=8, feat_dim=8, dropout=0.5
    )
    model.eval()
    B = 2
    seq = torch.rand(6, B, 1)

    model.reset_state(B)
    out1 = model.forward_vectorized(seq)
    model.reset_state(B)
    out2 = model.forward_vectorized(seq)

    torch.testing.assert_close(out1, out2)


def test_spiking_ssm_block_step_matches_forward():
    """step() (O(1) real-time path) must agree with forward() (whole-window
    batch path) exactly, same property core.py's step()/forward_vectorized()
    tests check one level down."""
    d_model = 8
    block = SpikingSSMBlock(d_model=d_model, state_dim=16, gate_hidden=8, feat_dim=8, dropout=0.0)
    block.eval()
    T, B = 12, 3
    x = torch.randn(T, B, d_model)

    block.reset_state(B)
    batched = block(x)

    block.reset_state(B)
    stepwise = torch.stack([block.step(x[t]) for t in range(T)], dim=0)

    torch.testing.assert_close(batched, stepwise, atol=1e-5, rtol=1e-4)


def test_spiking_ssm_block_step_matches_forward_with_z_gate():
    d_model = 8
    block = SpikingSSMBlock(
        d_model=d_model, state_dim=16, gate_hidden=8, feat_dim=8, dropout=0.0, use_z_gate=True
    )
    block.eval()
    T, B = 9, 2
    x = torch.randn(T, B, d_model)

    block.reset_state(B)
    batched = block(x)

    block.reset_state(B)
    stepwise = torch.stack([block.step(x[t]) for t in range(T)], dim=0)

    torch.testing.assert_close(batched, stepwise, atol=1e-5, rtol=1e-4)


def test_stacked_spiking_ssm_streaming_matches_batched():
    """A multi-layer stack, stepped one tick at a time layer-by-layer, must
    match the whole-window batched forward_vectorized() exactly -- the
    actual real-time deployment path (e.g. event-ssm-edge's S4MFilter)."""
    d_model = 8
    model = StackedSpikingSSM(n_layers=2, d_model=d_model, state_dim=16, gate_hidden=8,
                               feat_dim=8, dropout=0.0)
    model.eval()
    T, B = 10, 2
    seq = torch.rand(T, B, 1)

    model.reset_state(B)
    batched = model.forward_vectorized(seq)

    model.reset_state(B)
    outs = []
    for t in range(T):
        x = model.input_proj(seq[t])
        for layer in model._typed_layers():
            x = layer.step(x)
        outs.append(model.final_norm(x))
    stepwise = torch.stack(outs, dim=0)

    torch.testing.assert_close(batched, stepwise, atol=1e-5, rtol=1e-4)


def test_residual_false_returns_only_the_ssm_branch():
    """residual=True (default) is x + ssm(norm(x)); residual=False returns ssm(norm(x)) with no input bypass."""
    d_model = 8
    torch.manual_seed(2)
    with_res = SpikingSSMBlock(d_model=d_model, state_dim=16, gate_hidden=8, feat_dim=8, dropout=0.0).eval()
    torch.manual_seed(2)
    no_res = SpikingSSMBlock(d_model=d_model, state_dim=16, gate_hidden=8, feat_dim=8, dropout=0.0, residual=False).eval()
    x = torch.randn(9, 3, d_model)
    with_res.reset_state(3)
    no_res.reset_state(3)
    out_res, out_no = with_res(x), no_res(x)
    torch.testing.assert_close(out_res - x, out_no, atol=1e-6, rtol=1e-5)


def test_block_and_stacked_accept_the_new_options_and_step_still_matches():
    d_model = 8
    block = SpikingSSMBlock(
        d_model=d_model, state_dim=16, gate_hidden=8, feat_dim=d_model, dropout=0.0,
        direct_gates=True, unit_gain_state=True, residual=False,
    ).eval()
    T, B = 10, 2
    x = torch.randn(T, B, d_model)
    block.reset_state(B)
    vectorized = block(x)
    block.reset_state(B)
    stepwise = torch.stack([block.step(x[t]) for t in range(T)], dim=0)
    torch.testing.assert_close(vectorized, stepwise, atol=1e-5, rtol=1e-4)
    stacked = StackedSpikingSSM(
        n_layers=2, d_model=d_model, state_dim=16, gate_hidden=8, feat_dim=d_model,
        direct_gates=True, unit_gain_state=True, residual=False,
    )
    assert all(layer.ssm.direct_gates and layer.ssm.unit_gain_state and not layer.use_residual for layer in stacked.layers)


def test_block_and_stack_accept_time_scale():
    import pytest

    d_model, T, B = 8, 9, 2
    block = SpikingSSMBlock(d_model=d_model, state_dim=16, gate_hidden=8, feat_dim=8).eval()
    x, ts = torch.randn(T, B, d_model), torch.rand(T, B)
    block.reset_state(B)
    base = block(x)
    block.reset_state(B)
    torch.testing.assert_close(block(x, torch.ones(T, B)), base)
    block.reset_state(B)
    vectorized = block(x, ts)
    block.reset_state(B)
    stepwise = torch.stack([block.step(x[t], ts[t]) for t in range(T)], dim=0)
    torch.testing.assert_close(vectorized, stepwise, atol=1e-5, rtol=1e-4)
    stack = StackedSpikingSSM(d_model=d_model, n_layers=2, state_dim=16, gate_hidden=8, feat_dim=8)
    stack.reset_state(B)
    out = stack.forward_vectorized(torch.randn(T, B, 1), ts)
    assert out.shape == (T, B, d_model) and torch.isfinite(out).all()
