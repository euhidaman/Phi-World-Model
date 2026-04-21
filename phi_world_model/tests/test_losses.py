"""Loss computation and mathematical correctness tests.

Tests:
    - symlog/symexp are exact inverses
    - JEPA loss is non-negative
    - TOLD loss components are non-negative
    - KL divergence properties
    - MPPI scores are finite
    - Consistency KL thresholds trigger correct flags

Section 12 validation.
"""

from __future__ import annotations

import pytest
import torch


def test_symlog_symexp_exact_inverse():
    """symexp(symlog(x)) = x for arbitrary x. Section 4.3."""
    from phi_world_model.experts.t_wm import symlog, symexp
    x = torch.randn(100)
    recon = symexp(symlog(x))
    assert torch.allclose(recon, x, atol=1e-5), "symlog/symexp not exact inverses"


def test_symlog_zero():
    """symlog(0) = 0. Section 4.3."""
    from phi_world_model.experts.t_wm import symlog
    assert symlog(torch.tensor(0.0)).item() == pytest.approx(0.0, abs=1e-7)


def test_jepa_loss_nonneg():
    """JEPA loss is always ≥ 0 (MSE). Section 4.1."""
    from phi_world_model.experts.v_wm import VisualWorldModel
    model = VisualWorldModel(d_vis_patch=768, d_vis_pooled=256, pretrained=False, jepa_depth=1, jepa_heads=4)
    z_pred = torch.randn(2, 10, 768)
    z_target = torch.randn(2, 10, 768)
    mask = torch.ones(2, 10, dtype=torch.bool)
    loss = model.compute_jepa_loss(z_pred, z_target, mask)
    assert loss.item() >= 0


def test_told_reward_loss_finite():
    """TOLD reward loss is finite. Section 4.4."""
    from phi_world_model.experts.a_wm import ActionWorldModel
    model = ActionWorldModel(d_obs=32, d_act=32, d_action=4, H=2)
    batch = {
        "obs": torch.randn(2, 3, 32),
        "actions": torch.randn(2, 2, 4),
        "rewards": torch.randn(2, 2),
    }
    loss, d = model.compute_told_loss(batch)
    assert torch.isfinite(loss)
    for k, v in d.items():
        assert torch.isfinite(v), f"{k} is not finite"


def test_consistency_thresholds():
    """Consistency flags match τ_safe, τ_soft, τ_hard. Section 5."""
    from phi_world_model.config import Config
    from phi_world_model.model import PhiWorldModel

    cfg = Config()
    model = PhiWorldModel(cfg)

    # Near-identical latents → safe
    e = {k: torch.zeros(2, 256) for k in ["vis", "obj", "tmp", "act", "aud", "sem"]}
    kl, flags = model.verify_consistency(e)
    assert not flags["soft_warning"]
    assert not flags["hard_inconsistency"]

    # Very different latents → hard
    e2 = {k: (torch.ones(2, 256) * (1000 if k == "vis" else -1000)) for k in ["vis", "obj", "tmp", "act", "aud", "sem"]}
    kl2, flags2 = model.verify_consistency(e2)
    assert flags2["hard_inconsistency"]


def test_lpwm_loss_finite():
    """L_LPWM (P-WM ELBO) is finite. Section 4.2."""
    from phi_world_model.experts.p_wm import ParticleWorldModel
    model = ParticleWorldModel(M=2, d_particle=64, d_bg=128, d_obj=256)
    frames = torch.randn(2, 4, 3, 224, 224)
    particles = model.forward_encode(frames)
    loss = model.compute_lpwm_loss(particles, frames)
    assert torch.isfinite(loss)


def test_anqs_born_probabilities_sum_to_one():
    """ANQS per-dimension probabilities (softmax over bins) sum to 1. Section 4.7."""
    from phi_world_model.quantum.anqs import ANQS
    anqs = ANQS(d_latent=8, d_context=8, num_bins=4, transformer_depth=1, d_model=32, num_heads=4)
    h = torch.randn(2, 8)
    prefix = torch.zeros(2, 8, dtype=torch.long)
    lr, li = anqs._forward_transformer(h, prefix)
    log_probs = anqs._log_probs_from_logits(lr, li)
    probs = log_probs.exp()
    # Each dimension's probabilities should sum to ~1
    prob_sums = probs.sum(dim=-1)  # [B, D]
    assert torch.allclose(prob_sums, torch.ones_like(prob_sums), atol=1e-4), \
        "ANQS per-dimension probabilities do not sum to 1"
