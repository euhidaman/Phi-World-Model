"""PhiWorldModel — top-level MOSAIC-WM model class.

Assembles all six expert world models, seven ANQS instances (one per expert +
one world-level), the FusionTransformer, TOLDAgent, and MPPIPlanner into a single
nn.Module.

I/O specification: Section 7
Cross-expert verification: Section 5
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from phi_world_model.config import Config
from phi_world_model.quantum.anqs import ANQS
from phi_world_model.experts.v_wm import VisualWorldModel
from phi_world_model.experts.p_wm import ParticleWorldModel
from phi_world_model.experts.t_wm import RSSM
from phi_world_model.experts.a_wm import ActionWorldModel
from phi_world_model.experts.aud_wm import AudioWorldModel
from phi_world_model.experts.s_wm import SemanticWorldModel
from phi_world_model.fusion.fusion_transformer import FusionTransformer, CrossConditioningHeads
from phi_world_model.agent.told import TOLDAgent
from phi_world_model.agent.mppi import MPPIPlanner


class PhiWorldModel(nn.Module):
    """MOSAIC-WM: Modular Object-Superposition Amplitude Integrated Composition World Model.

    Contains:
        - 6 expert world models (V-WM, P-WM, T-WM, A-WM, Aud-WM, S-WM)
        - 7 ANQS instances (one per expert + one world-level)
        - FusionTransformer + CrossConditioningHeads
        - TOLDAgent (world-level planning heads)
        - MPPIPlanner (inference-time action selection)

    Methods:
        forward(batch)                  → full output dict (Section 7)
        encode(batch)                   → expert latents dict
        fuse(expert_latents, z_world)   → z_world_new
        decode(z_world)                 → (future_frames, object_states)
        verify_consistency(latents)     → (kl_scores, flags)
        compute_uncertainty(z_world)    → per-batch uncertainty scalar

    Section 7 / Section 5 / Section 6
    """

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg

        # ---------------------------------------------------------------- #
        # Expert world models
        # ---------------------------------------------------------------- #
        self.experts = nn.ModuleDict({
            "vis": VisualWorldModel(
                d_vis_patch=cfg.d_vis_patch,
                d_vis_pooled=cfg.d_vis,
                pretrained=cfg.vit_pretrained,
                jepa_depth=cfg.jepa_predictor_depth,
                jepa_heads=cfg.jepa_predictor_heads,
                mask_ratio=cfg.jepa_mask_ratio,
            ),
            "obj": ParticleWorldModel(
                M=cfg.num_particles,
                d_particle=cfg.d_particle,
                d_bg=cfg.d_bg,
                d_obj=cfg.d_obj,
                beta_static=cfg.beta_static,
                beta_dynamic=cfg.beta_dynamic,
            ),
            "tmp": RSSM(
                d_obs=cfg.d_vis,
                d_action=cfg.d_action,
                d_h=cfg.d_h,
                d_z=cfg.d_z,
                d_tmp=cfg.d_tmp,
                num_classes=cfg.rssm_cat_classes,
                num_dims=cfg.rssm_cat_dims,
                beta_kl=cfg.beta_kl,
                kl_free_nats=cfg.kl_free_nats,
                kl_balance_alpha=cfg.kl_balance_alpha,
            ),
            "act": ActionWorldModel(
                d_obs=cfg.d_vis,
                d_act=cfg.d_act,
                d_action=cfg.d_action,
                H=cfg.told_horizon,
                gamma=cfg.mppi_gamma,
                ema_decay=cfg.told_ema_decay,
                lambda_r=cfg.told_lambda_r,
                lambda_v=cfg.told_lambda_v,
                lambda_c=cfg.told_lambda_c,
            ),
            "aud": AudioWorldModel(
                n_mels=cfg.n_mels,
                d_aud=cfg.d_aud,
                conformer_depth=cfg.conformer_depth,
                conformer_heads=cfg.conformer_heads,
                predictor_depth=cfg.aud_predictor_depth,
                tau_av=cfg.tau_av,
                lambda_av=cfg.lambda_av,
            ),
            "sem": SemanticWorldModel(
                K=cfg.vqvae_codebook_size,
                d_vq=cfg.vqvae_codebook_dim,
                d_lam=cfg.lam_d_model,
                d_sem=cfg.d_sem,
                d_dyn=cfg.dyn_transformer_d_model,
                dyn_depth=cfg.dyn_transformer_depth,
                dyn_heads=cfg.dyn_transformer_heads,
                lam_depth=cfg.lam_depth,
                beta_commit=cfg.beta_commit,
                lambda_dyn=cfg.lambda_dyn_s,
                lambda_lam=cfg.lambda_lam,
                clip_model_name=cfg.clip_model_name,
                d_clip=cfg.d_clip_text,
            ),
        })

        # ---------------------------------------------------------------- #
        # ANQS instances (one per expert + one world-level)
        # ---------------------------------------------------------------- #
        self.anqs = nn.ModuleDict({
            "vis":   ANQS(cfg.d_vis,   cfg.d_vis,   cfg.anqs_num_bins, cfg.anqs_depth, cfg.anqs_d_model, cfg.anqs_heads),
            "obj":   ANQS(cfg.d_obj,   cfg.d_obj,   cfg.anqs_num_bins, cfg.anqs_depth, cfg.anqs_d_model, cfg.anqs_heads),
            "tmp":   ANQS(cfg.d_tmp,   cfg.d_tmp,   cfg.anqs_num_bins, cfg.anqs_depth, cfg.anqs_d_model, cfg.anqs_heads),
            "act":   ANQS(cfg.d_act,   cfg.d_act,   cfg.anqs_num_bins, cfg.anqs_depth, cfg.anqs_d_model, cfg.anqs_heads),
            "aud":   ANQS(cfg.d_aud,   cfg.d_aud,   cfg.anqs_num_bins, cfg.anqs_depth, cfg.anqs_d_model, cfg.anqs_heads),
            "sem":   ANQS(cfg.d_sem,   cfg.d_sem,   cfg.anqs_num_bins, cfg.anqs_depth, cfg.anqs_d_model, cfg.anqs_heads),
            "world": ANQS(cfg.d_world, cfg.d_world,  cfg.anqs_num_bins, cfg.anqs_depth, cfg.anqs_d_model, cfg.anqs_heads),
        })

        # ---------------------------------------------------------------- #
        # Fusion + cross-conditioning
        # ---------------------------------------------------------------- #
        self.fusion = FusionTransformer(
            d_expert=cfg.d_expert,
            d_world=cfg.d_world,
            num_heads=cfg.fusion_heads,
            depth=cfg.fusion_depth,
            ffn_mult=cfg.fusion_ffn_mult,
        )
        self.cross_cond = CrossConditioningHeads(
            d_expert=cfg.d_expert,
            d_particle=cfg.d_particle,
        )

        # ---------------------------------------------------------------- #
        # World-level TOLD agent and MPPI planner
        # ---------------------------------------------------------------- #
        self.told = TOLDAgent(
            d_world=cfg.d_world,
            d_action=cfg.d_action,
            H=cfg.told_horizon,
            gamma=cfg.mppi_gamma,
            ema_decay=cfg.told_ema_decay,
            lambda_r=cfg.told_lambda_r,
            lambda_v=cfg.told_lambda_v,
            lambda_c=cfg.told_lambda_c,
        )
        self.mppi = MPPIPlanner(cfg)

        # Future frame decoder (light CNN decoder on world state)
        self.frame_decoder = _FrameDecoder(cfg.d_world, cfg.T_f)

        # World state to target projection (for world-level fusion loss)
        self.world_target_proj = nn.Linear(cfg.d_expert * 6, cfg.d_world)

        # Persistent RSSM hidden state per batch (managed externally during rollouts)
        self._rssm_state: dict[str, Tensor] | None = None

    # ------------------------------------------------------------------ #
    # Primary interface
    # ------------------------------------------------------------------ #

    def forward(self, batch: dict) -> dict:
        """Full forward pass: encode → fuse → verify → plan → decode.

        Parameters
        ----------
        batch : dict — see Section 7 for required keys.

        Returns
        -------
        output dict — see Section 7 for output keys.

        Section 7
        """
        device = batch["video_frames"].device
        B = batch["video_frames"].shape[0]

        # 1. Encode all experts
        expert_latents = self.encode(batch)

        # 2. Fuse into world state
        z_world_prev = batch.get("z_world_prev", None)
        z_world = self.fuse(expert_latents, z_world_prev)

        # 3. Cross-expert consistency verification (Section 5)
        kl_scores, flags = self.verify_consistency(expert_latents)

        # 4. Re-anchor if hard inconsistency detected (Section 5)
        if flags.get("hard_inconsistency", False):
            # Re-ground: recompute z_world from fresh observation encodings
            z_world = self.fuse(expert_latents, None)

        # 5. Compute uncertainty
        uncertainty = self.compute_uncertainty(z_world)  # [B]

        # 6. MPPI planning (inference or when actions not provided)
        action, plan_info = self.mppi.plan(
            z_world_t=z_world[:1],  # B=1 for planning
            told_model=self.told,
            uncertainty=uncertainty[0].item(),
        )
        action_dist = self._get_action_dist(z_world)  # [B, d_a, 2]

        # 7. Reward and value predictions
        a_sample = self.told.sample_action(z_world)
        reward = self._predict_future_rewards(z_world, a_sample)  # [B, T_f]
        value = self.told.forward_value(z_world, a_sample).squeeze(-1)  # [B]

        # 8. Decode future frames and object states
        future_frames = self.frame_decoder(z_world)  # [B, T_f, 3, 224, 224]
        object_states = self._get_object_states(expert_latents)

        # 9. Uncertainty over future timesteps
        unc_future = self._future_uncertainty(z_world, a_sample)  # [B, T_f]

        return {
            "future_frames":    future_frames.to(torch.float16),
            "world_state":      z_world,
            "object_states":    object_states,
            "action_dist":      action_dist,
            "reward":           reward,
            "value":            value,
            "uncertainty":      unc_future,
            "expert_latents":   expert_latents,
            "consistency_flags": kl_scores,
        }

    def encode(self, batch: dict) -> dict[str, Tensor]:
        """Encode all modalities to expert latents.

        Returns dict: {"vis": [B,256], "obj": [B,256], "tmp": [B,256],
                       "act": [B,256], "aud": [B,256], "sem": [B,256]}
        """
        frames = batch["video_frames"]  # [B, T, 3, 224, 224]
        B, T = frames.shape[:2]
        device = frames.device

        # V-WM (always)
        _, z_vis = self.experts["vis"].forward_encode(frames.float())  # [B, 256]

        # P-WM
        p_out = self.experts["obj"].forward_encode(
            frames.float(),
            depth=batch.get("depth"),
            vis_features=z_vis,
        )
        z_obj = p_out["z_obj"]  # [B, 256]

        # T-WM
        actions = batch.get("actions")
        if actions is None:
            actions = torch.zeros(B, T, self.cfg.d_action, device=device)
        h0, _ = self.experts["tmp"].initial_state(B, device)
        rssm_out = self.experts["tmp"].forward_rollout(
            h_0=h0,
            actions=actions.float(),
            obs_seq=z_vis.unsqueeze(1).expand(-1, T, -1),
            z_obj_seq=z_obj.unsqueeze(1).expand(-1, T, -1),
        )
        z_tmp = rssm_out["z_tmp_seq"][:, -1]  # [B, 256] — last step

        # A-WM
        z_act = self.experts["act"].encode_with_cross_cond(z_tmp, z_sem=None)  # sem filled below
        # Note: will be re-encoded after sem is available; for now use z_tmp-only
        z_act_prelim = self.experts["act"].forward_encode(z_vis)

        # Aud-WM
        if batch.get("audio") is not None:
            _, z_aud = self.experts["aud"].forward_encode(batch["audio"].float())
        else:
            z_aud = torch.zeros(B, self.cfg.d_aud, device=device)

        # S-WM
        text_prompts = batch.get("text_prompt", [None] * B)
        if not isinstance(text_prompts, list):
            text_prompts = [None] * B
        # Tokenize first frame for semantics
        first_frame = frames[:, 0].float()  # [B, 3, 224, 224]
        q_tokens, _, _ = self.experts["sem"].forward_tokenize(first_frame)
        a_lat_null = torch.zeros(B, self.cfg.lam_d_model, device=device)
        text_embeds = self.experts["sem"].get_batch_text_embeddings(text_prompts, device)
        _, z_sem = self.experts["sem"].forward_dynamics(q_tokens, a_lat_null, text_embed=text_embeds)

        # Re-encode A-WM with semantic context
        z_act = self.experts["act"].encode_with_cross_cond(z_tmp, z_sem)

        return {
            "vis": z_vis,
            "obj": z_obj,
            "tmp": z_tmp,
            "act": z_act,
            "aud": z_aud,
            "sem": z_sem,
        }

    def fuse(
        self,
        expert_latents: dict[str, Tensor],
        z_world_prev: Tensor | None,
    ) -> Tensor:
        """Fuse expert latents into world state via FusionTransformer.

        Returns z_world: [B, d_world=1024]
        """
        return self.fusion(expert_latents, z_world_prev)

    def decode(self, z_world: Tensor) -> tuple[Tensor, dict]:
        """Decode world state to predicted frames and object states.

        Returns (future_frames [B, T_f, 3, H, W], object_states dict)
        """
        future_frames = self.frame_decoder(z_world)
        # Object states are maintained separately in expert_latents
        return future_frames, {}

    def verify_consistency(
        self, expert_latents: dict[str, Tensor]
    ) -> tuple[dict[str, float], dict[str, bool]]:
        """Compute cross-expert KL divergences and consistency flags.

        Checks:
            KL_vis_obj = D_KL(z_vis || z_obj)
            KL_tmp_act = D_KL(z_tmp || z_act)
            KL_aud_vis = D_KL(z_aud || z_vis)

        Thresholds (Section 5):
            τ_safe=0.2  → OK
            τ_soft=0.5  → soft warning
            τ_hard=2.0  → hard inconsistency → re-anchor

        Returns
        -------
        kl_scores : dict[str, float] — KL values per pair.
        flags     : dict[str, bool] — warning/hard flags.
        """
        def gaussian_kl(p: Tensor, q: Tensor) -> float:
            # Treat as unit-variance Gaussians; KL ≈ 0.5 * ||μ_p - μ_q||^2
            return 0.5 * F.mse_loss(p, q).item()

        kl_vis_obj = gaussian_kl(expert_latents["vis"], expert_latents["obj"])
        kl_tmp_act = gaussian_kl(expert_latents["tmp"], expert_latents["act"])
        kl_aud_vis = gaussian_kl(expert_latents["aud"], expert_latents["vis"])

        kl_scores = {
            "vis_obj": kl_vis_obj,
            "tmp_act": kl_tmp_act,
            "aud_vis": kl_aud_vis,
        }

        τ_safe = self.cfg.tau_safe    # 0.2
        τ_soft = self.cfg.tau_soft    # 0.5
        τ_hard = self.cfg.tau_hard    # 2.0

        flags = {
            "soft_warning": any(v > τ_soft for v in kl_scores.values()),
            "hard_inconsistency": any(v > τ_hard for v in kl_scores.values()),
        }

        return kl_scores, flags

    def compute_uncertainty(self, z_world: Tensor) -> Tensor:
        """Estimate Born distribution spread as uncertainty measure.

        Uses the world-level ANQS to estimate variance over samples.

        Returns: [B] — per-item uncertainty scalar.
        """
        return self.anqs["world"].amplitude_variance(z_world.float())

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _get_action_dist(self, z_world: Tensor) -> Tensor:
        """Return action distribution as [B, d_action, 2] tensor (mean, std)."""
        mu, std = self.told.forward_policy(z_world)  # each [B, d_action]
        return torch.stack([mu, std], dim=-1)  # [B, d_action, 2]

    def _predict_future_rewards(self, z_world: Tensor, a: Tensor) -> Tensor:
        """Predict rewards over T_f future steps via world dynamics rollout.

        Returns [B, T_f].
        """
        B = z_world.shape[0]
        T_f = self.cfg.T_f
        device = z_world.device

        rewards = []
        z = z_world
        for _ in range(T_f):
            r = self.told.forward_reward(z, a).squeeze(-1)  # [B]
            rewards.append(r)
            z = self.told.forward_dynamics(z, a)
            a = self.told.sample_action(z)
        return torch.stack(rewards, dim=1)  # [B, T_f]

    def _future_uncertainty(self, z_world: Tensor, a: Tensor) -> Tensor:
        """Compute Born spread uncertainty at each future timestep.

        Returns [B, T_f].
        """
        T_f = self.cfg.T_f
        uncs = []
        z = z_world
        for _ in range(T_f):
            unc = self.compute_uncertainty(z)  # [B]
            uncs.append(unc)
            z = self.told.forward_dynamics(z, a)
            a = self.told.sample_action(z)
        return torch.stack(uncs, dim=1)  # [B, T_f]

    def _get_object_states(
        self, expert_latents: dict[str, Tensor]
    ) -> dict[int, Tensor]:
        """Return per-particle object states from P-WM latent.

        Returns dict: {particle_id: Tensor[B, d_particle]}
        """
        z_obj = expert_latents["obj"]  # [B, 256]
        # Split into M particle chunks (approximate, true particles from forward_encode)
        M = self.cfg.num_particles
        d = self.cfg.d_particle
        # Recover from first M*d dimensions (particle mean concat)
        obj_states = {}
        # Return the full z_obj split into M equal chunks
        chunk_size = z_obj.shape[-1] // M
        for m in range(M):
            obj_states[m] = z_obj[:, m * chunk_size: (m + 1) * chunk_size]
        return obj_states


class _FrameDecoder(nn.Module):
    """Lightweight CNN decoder: z_world [B, d_world=1024] → future frames [B, T_f, 3, 224, 224].

    Used only during training (reconstruction loss) and at inference for visualization.
    """

    def __init__(self, d_world: int = 1024, T_f: int = 8) -> None:
        super().__init__()
        self.T_f = T_f

        # Project world state to per-frame spatial features
        self.spatial_proj = nn.Sequential(
            nn.Linear(d_world, T_f * 256 * 7 * 7),
            nn.GELU(),
        )
        # Shared CNN decoder for all T_f frames
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),  # 14×14
            nn.GELU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),   # 28×28
            nn.GELU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),    # 56×56
            nn.GELU(),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),    # 112×112
            nn.GELU(),
            nn.ConvTranspose2d(16, 3, 4, stride=2, padding=1),     # 224×224
            nn.Tanh(),
        )

    def forward(self, z_world: Tensor) -> Tensor:
        """z_world: [B, d_world]  →  frames: [B, T_f, 3, 224, 224]"""
        B = z_world.shape[0]
        x = self.spatial_proj(z_world)                       # [B, T_f*256*7*7]
        x = x.view(B * self.T_f, 256, 7, 7)
        x = self.decoder(x)                                  # [B*T_f, 3, 224, 224]
        return x.view(B, self.T_f, 3, 224, 224)
