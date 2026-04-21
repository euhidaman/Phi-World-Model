"""Shape and forward-pass validation tests for all Phi-World-Model components.

Tests cover:
    - Expert forward pass output shapes
    - ANQS sample/log_prob shapes
    - MinSR step runs without NaN/Inf
    - FusionTransformer output shape
    - TOLD + MPPI output validity
    - Full PhiWorldModel.forward output shapes

Run: python -m pytest phi_world_model/tests/ -v
Section 12 validation requirements.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn


# Use CPU for tests (no GPU required)
DEVICE = torch.device("cpu")
B = 2   # Small batch for fast tests
T = 4   # Short sequence


@pytest.fixture
def cfg():
    """Minimal config for testing."""
    from phi_world_model.config import Config
    c = Config()
    # Override for faster tests
    c.T = T
    c.T_f = 2
    c.num_particles = 2
    c.d_h = 64
    c.d_z = 64
    c.rssm_cat_classes = 4
    c.rssm_cat_dims = 4
    c.jepa_predictor_depth = 1
    c.jepa_predictor_heads = 4
    c.conformer_depth = 1
    c.aud_predictor_depth = 1
    c.dyn_transformer_depth = 1
    c.lam_depth = 1
    c.anqs_depth = 1
    c.anqs_d_model = 32
    c.anqs_heads = 4
    c.fusion_depth = 1
    c.vit_pretrained = False
    c.d_vis_patch = 256  # Use smaller ViT for tests
    c.num_patches = 4
    return c


# ------------------------------------------------------------------ #
# ANQS tests
# ------------------------------------------------------------------ #

class TestANQS:
    def test_sample_shape(self):
        from phi_world_model.quantum.anqs import ANQS
        anqs = ANQS(d_latent=16, d_context=16, num_bins=4, transformer_depth=1, d_model=32, num_heads=4)
        h = torch.randn(B, 16)
        z_samples = anqs.sample(h, num_samples=3)
        assert z_samples.shape == (B, 3, 16), f"Expected [{B}, 3, 16], got {z_samples.shape}"

    def test_log_prob_shape(self):
        from phi_world_model.quantum.anqs import ANQS
        anqs = ANQS(d_latent=16, d_context=16, num_bins=4, transformer_depth=1, d_model=32, num_heads=4)
        h = torch.randn(B, 16)
        z = torch.randn(B, 16)
        lp = anqs.log_prob(z, h)
        assert lp.shape == (B,), f"Expected [{B}], got {lp.shape}"

    def test_log_prob_finite(self):
        from phi_world_model.quantum.anqs import ANQS
        anqs = ANQS(d_latent=16, d_context=16, num_bins=4, transformer_depth=1, d_model=32, num_heads=4)
        h = torch.randn(B, 16)
        z = torch.randn(B, 16)
        lp = anqs.log_prob(z, h)
        assert torch.isfinite(lp).all(), "log_prob contains NaN or Inf"

    def test_amplitude_variance_shape(self):
        from phi_world_model.quantum.anqs import ANQS
        anqs = ANQS(d_latent=8, d_context=8, num_bins=4, transformer_depth=1, d_model=32, num_heads=4)
        h = torch.randn(B, 8)
        var = anqs.amplitude_variance(h, num_samples=8)
        assert var.shape == (B,)
        assert torch.isfinite(var).all()


# ------------------------------------------------------------------ #
# MinSR tests
# ------------------------------------------------------------------ #

class TestMinSR:
    def test_step_no_nan(self):
        from phi_world_model.quantum.anqs import ANQS
        from phi_world_model.quantum.minsr import MinSROptimizer

        anqs = ANQS(d_latent=8, d_context=8, num_bins=4, transformer_depth=1, d_model=32, num_heads=4)
        optimizer = MinSROptimizer(list(anqs.parameters()), lr=1e-3, damping=1e-3)

        h = torch.randn(4, 8)
        z_s = anqs.sample(h, num_samples=1).squeeze(1)
        log_probs = torch.stack([anqs.log_prob(z_s[i:i+1], h[i:i+1]) for i in range(4)])

        # Backward on a simple loss
        loss = -log_probs.mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step(loss, z_s, log_probs)

        for p in anqs.parameters():
            assert torch.isfinite(p).all(), f"NaN/Inf in ANQS param after MinSR step"


# ------------------------------------------------------------------ #
# V-WM tests
# ------------------------------------------------------------------ #

class TestVWM:
    def test_encode_shape(self):
        from phi_world_model.experts.v_wm import VisualWorldModel
        model = VisualWorldModel(
            d_vis_patch=768, d_vis_pooled=256, pretrained=False,
            jepa_depth=1, jepa_heads=4, mask_ratio=0.5
        )
        x = torch.randn(B, T, 3, 224, 224)
        patches, pooled = model.forward_encode(x)
        assert pooled.shape == (B, 256), f"Expected [{B}, 256], got {pooled.shape}"

    def test_jepa_loss_scalar(self):
        from phi_world_model.experts.v_wm import VisualWorldModel
        model = VisualWorldModel(d_vis_patch=768, d_vis_pooled=256, pretrained=False, jepa_depth=1, jepa_heads=4)
        z_pred = torch.randn(B, 8, 768)
        z_target = torch.randn(B, 8, 768)
        mask = torch.ones(B, 8, dtype=torch.bool)
        loss = model.compute_jepa_loss(z_pred, z_target, mask)
        assert loss.dim() == 0, "JEPA loss should be scalar"
        assert torch.isfinite(loss)


# ------------------------------------------------------------------ #
# P-WM tests
# ------------------------------------------------------------------ #

class TestPWM:
    def test_encode_shape(self):
        from phi_world_model.experts.p_wm import ParticleWorldModel
        model = ParticleWorldModel(M=2, d_particle=64, d_bg=128, d_obj=256)
        frames = torch.randn(B, T, 3, 224, 224)
        out = model.forward_encode(frames)
        assert out["z_obj"].shape == (B, 256)
        assert out["z_fg"].shape == (B, T, 2, 64)

    def test_lpwm_loss_scalar(self):
        from phi_world_model.experts.p_wm import ParticleWorldModel
        model = ParticleWorldModel(M=2, d_particle=64, d_bg=128, d_obj=256)
        frames = torch.randn(B, T, 3, 224, 224)
        particles = model.forward_encode(frames)
        loss = model.compute_lpwm_loss(particles, frames)
        assert torch.isfinite(loss)


# ------------------------------------------------------------------ #
# T-WM tests
# ------------------------------------------------------------------ #

class TestTWM:
    def test_rollout_shapes(self):
        from phi_world_model.experts.t_wm import RSSM
        model = RSSM(d_obs=32, d_action=4, d_h=64, d_z=64, d_tmp=32, num_classes=4, num_dims=4)
        h0, _ = model.initial_state(B, DEVICE)
        actions = torch.randn(B, T, 4)
        out = model.forward_rollout(h0, actions)
        assert out["z_tmp_seq"].shape == (B, T, 32)
        assert torch.isfinite(out["kl_total"])

    def test_symlog_symexp_inverse(self):
        from phi_world_model.experts.t_wm import symlog, symexp
        x = torch.randn(10)
        assert torch.allclose(symexp(symlog(x)), x, atol=1e-5)


# ------------------------------------------------------------------ #
# A-WM tests
# ------------------------------------------------------------------ #

class TestAWM:
    def test_encode_shape(self):
        from phi_world_model.experts.a_wm import ActionWorldModel
        model = ActionWorldModel(d_obs=32, d_act=32, d_action=4, H=3)
        x = torch.randn(B, 32)
        z = model.forward_encode(x)
        assert z.shape == (B, 32)
        assert z.min() >= -1e-6, "Simplex-normalized latent should be non-negative"

    def test_told_loss_scalar(self):
        from phi_world_model.experts.a_wm import ActionWorldModel
        model = ActionWorldModel(d_obs=32, d_act=32, d_action=4, H=3)
        batch = {
            "obs": torch.randn(B, 4, 32),
            "actions": torch.randn(B, 3, 4),
            "rewards": torch.randn(B, 3),
        }
        loss, _ = model.compute_told_loss(batch)
        assert torch.isfinite(loss)


# ------------------------------------------------------------------ #
# Aud-WM tests
# ------------------------------------------------------------------ #

class TestAudWM:
    def test_encode_shape(self):
        from phi_world_model.experts.aud_wm import AudioWorldModel
        model = AudioWorldModel(n_mels=128, d_aud=64, conformer_depth=1, conformer_heads=4, predictor_depth=1)
        mel = torch.randn(B, 32, 128)
        h_aud, z_aud = model.forward_encode(mel)
        assert h_aud.shape == (B, 32, 64)
        assert z_aud.shape == (B, 64)


# ------------------------------------------------------------------ #
# S-WM tests
# ------------------------------------------------------------------ #

class TestSWM:
    def test_tokenize_shape(self):
        from phi_world_model.experts.s_wm import SemanticWorldModel
        model = SemanticWorldModel(
            K=16, d_vq=32, d_lam=16, d_sem=32, d_dyn=64,
            dyn_depth=1, dyn_heads=4, lam_depth=1,
        )
        frame = torch.randn(B, 3, 224, 224)
        q_tokens, z_q, vq_loss = model.forward_tokenize(frame)
        assert q_tokens.shape == (B, 14, 14)
        assert torch.isfinite(vq_loss)

    def test_dynamics_shape(self):
        from phi_world_model.experts.s_wm import SemanticWorldModel
        model = SemanticWorldModel(
            K=16, d_vq=32, d_lam=16, d_sem=32, d_dyn=64,
            dyn_depth=1, dyn_heads=4, lam_depth=1,
        )
        q_t = torch.randint(0, 16, (B, 14, 14))
        a_lat = torch.randn(B, 16)
        text_embed = torch.randn(B, 512)
        logits, z_sem = model.forward_dynamics(q_t, a_lat, text_embed=text_embed)
        assert logits.shape == (B, 14 * 14, 16)
        assert z_sem.shape == (B, 32)


# ------------------------------------------------------------------ #
# Fusion Transformer tests
# ------------------------------------------------------------------ #

class TestFusion:
    def test_forward_shape(self):
        from phi_world_model.fusion.fusion_transformer import FusionTransformer
        fuser = FusionTransformer(d_expert=32, d_world=64, num_heads=4, depth=1, ffn_mult=2)
        expert_latents = {k: torch.randn(B, 32) for k in ["vis", "obj", "tmp", "act", "aud", "sem"]}
        z_world = fuser(expert_latents)
        assert z_world.shape == (B, 64)

    def test_with_prev_world(self):
        from phi_world_model.fusion.fusion_transformer import FusionTransformer
        fuser = FusionTransformer(d_expert=32, d_world=64, num_heads=4, depth=1, ffn_mult=2)
        expert_latents = {k: torch.randn(B, 32) for k in ["vis", "obj", "tmp", "act", "aud", "sem"]}
        z_prev = torch.randn(B, 64)
        z_world = fuser(expert_latents, z_prev)
        assert z_world.shape == (B, 64)
        assert torch.isfinite(z_world).all()


# ------------------------------------------------------------------ #
# TOLD Agent tests
# ------------------------------------------------------------------ #

class TestTOLD:
    def test_agent_loss_scalar(self):
        from phi_world_model.agent.told import TOLDAgent
        agent = TOLDAgent(d_world=64, d_action=4, H=3)
        z_traj = torch.randn(B, 4, 64)
        actions = torch.randn(B, 3, 4)
        rewards = torch.randn(B, 3)
        loss, _ = agent.compute_agent_loss(z_traj, actions, rewards)
        assert torch.isfinite(loss)

    def test_policy_sample_shape(self):
        from phi_world_model.agent.told import TOLDAgent
        agent = TOLDAgent(d_world=64, d_action=4)
        z = torch.randn(B, 64)
        a = agent.sample_action(z)
        assert a.shape == (B, 4)


# ------------------------------------------------------------------ #
# MPPI tests
# ------------------------------------------------------------------ #

class TestMPPI:
    def test_plan_output_shape(self):
        from phi_world_model.agent.mppi import MPPIPlanner
        from phi_world_model.agent.told import TOLDAgent
        from phi_world_model.config import Config

        cfg = Config()
        cfg.mppi_num_samples = 4
        cfg.mppi_iterations = 2
        cfg.mppi_horizon = 2
        cfg.d_action = 4

        agent = TOLDAgent(d_world=64, d_action=4, H=2)
        planner = MPPIPlanner(cfg)
        z_world = torch.randn(1, 64)

        # Patch agent to use smaller world dim
        from phi_world_model.agent.told import WorldDynamicsHead, WorldRewardHead, WorldValueHead, WorldPolicyHead
        agent.dynamics = WorldDynamicsHead(d_world=64, d_action=4)
        agent.reward   = WorldRewardHead(d_world=64, d_action=4)
        agent.value    = WorldValueHead(d_world=64, d_action=4)
        agent.value_target = WorldValueHead(d_world=64, d_action=4)
        agent.policy   = WorldPolicyHead(d_world=64, d_action=4)

        action, info = planner.plan(z_world, agent)
        assert action.shape == (1, 4)
        assert torch.isfinite(action).all()


# ------------------------------------------------------------------ #
# Full PhiWorldModel forward pass
# ------------------------------------------------------------------ #

class TestPhiWorldModel:
    def test_full_forward_shapes(self, cfg):
        from phi_world_model.model import PhiWorldModel

        # Use a very small config for fast testing
        cfg.d_vis = 32
        cfg.d_obj = 32
        cfg.d_tmp = 32
        cfg.d_act = 32
        cfg.d_aud = 32
        cfg.d_sem = 32
        cfg.d_world = 64
        cfg.d_expert = 32
        cfg.d_vis_patch = 768  # Must match ViT-L output
        cfg.T_f = 2
        cfg.fusion_depth = 1
        cfg.vit_pretrained = False

        model = PhiWorldModel(cfg).to(DEVICE)
        model.eval()

        batch = {
            "video_frames": torch.randn(1, T, 3, 224, 224),
            "audio": None,
            "text_prompt": [None],
            "actions": None,
            "depth": None,
            "proprioception": None,
        }

        with torch.no_grad():
            out = model.forward(batch)

        assert out["world_state"].shape[0] == 1
        assert "expert_latents" in out
        assert "consistency_flags" in out
        assert "uncertainty" in out
        assert torch.isfinite(out["world_state"]).all()

    def test_verify_consistency(self, cfg):
        from phi_world_model.model import PhiWorldModel
        model = PhiWorldModel(cfg)

        expert_latents = {k: torch.randn(B, 256) for k in ["vis", "obj", "tmp", "act", "aud", "sem"]}
        kl_scores, flags = model.verify_consistency(expert_latents)

        assert "vis_obj" in kl_scores
        assert "tmp_act" in kl_scores
        assert "aud_vis" in kl_scores
        assert all(v >= 0 for v in kl_scores.values())
