import torch
import torch.nn.functional as F

from four_sm.functional import safe_beta, softplus_inv


def test_softplus_inv_is_true_inverse():
    y = torch.tensor([0.01, 0.1, 0.5, 1.0, 2.0, 10.0])
    x = softplus_inv(y)
    torch.testing.assert_close(F.softplus(x), y, atol=1e-5, rtol=1e-5)


def test_softplus_inv_clamps_non_positive_input():
    y = torch.tensor([0.0, -1.0, -100.0])
    x = softplus_inv(y)
    assert torch.isfinite(x).all()


def test_safe_beta_matches_closed_form_away_from_zero():
    a = torch.tensor([-2.0, -0.5, -5.0])
    dt = torch.tensor([0.1, 0.2, 0.05])
    expected = (torch.exp(a * dt) - 1.0) / a
    torch.testing.assert_close(safe_beta(a, dt), expected, atol=1e-6, rtol=1e-5)


def test_safe_beta_limit_at_exact_zero():
    a = torch.zeros(4)
    dt = torch.tensor([0.1, 0.2, 0.05, 1.0])
    torch.testing.assert_close(safe_beta(a, dt), dt)


def test_safe_beta_is_continuous_across_the_eps_threshold():
    """The piecewise closed-form/limit switch at |a| < eps must not create a jump."""
    dt = torch.tensor(0.1)
    eps = 1e-6
    just_inside = safe_beta(torch.tensor(eps * 0.5), dt)
    just_outside = safe_beta(torch.tensor(eps * 2.0), dt)
    assert torch.isfinite(just_inside)
    assert torch.isfinite(just_outside)
    assert (just_inside - just_outside).abs() < 1e-4


def test_safe_beta_no_nan_or_inf_across_a_wide_range():
    a = torch.linspace(-50.0, 50.0, steps=2001)
    dt = torch.full_like(a, 0.1)
    beta = safe_beta(a, dt)
    assert torch.isfinite(beta).all()


def test_safe_beta_gradcheck():
    """safe_beta is a plain differentiable function (no spiking neurons involved),
    so its analytical gradient should match finite differences exactly -- away
    from the |a| < eps branch switch, which is a genuine (intentional) kink:
    finite-difference probing there can cross branches and isn't meaningful.
    """
    a = torch.tensor([-1.5, -0.3, 3.0, 0.8], dtype=torch.double, requires_grad=True)
    dt = torch.tensor([0.1, 0.2, 0.05, 0.15], dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(safe_beta, (a, dt), eps=1e-6, atol=1e-4)


def test_softplus_inv_gradcheck():
    y = torch.tensor([0.05, 0.5, 3.0], dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(softplus_inv, (y,), eps=1e-6, atol=1e-4)
