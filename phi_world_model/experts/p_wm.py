"""Particle Object Expert (P-WM) — LPWM style.

Architecture: Keypoint detector + particle encoder, context module, dynamics module.
Each frame is decomposed into M=8 foreground particles + 1 background.

Particle representation:
    z_fg^m ∈ R^64:  keypoint_xy(2) + mask_features(32) + dynamic_attrs(30)
    z_bg   ∈ R^128: background latent

Pooled expert output:
    z_obj = concat([mean({z_fg^m}), z_bg]) ∈ R^192, projected to R^256

Temporal ELBO loss (Section 4.2):
    L_LPWM = L_recon + β_static * KL_static + β_dynamic * KL_dynamic
    β_static=0.1, β_dynamic=1.0
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor


class KeypointEncoder(nn.Module):
    """CNN-based keypoint detector producing spatial heatmaps.

    Extracts M keypoint positions (x, y) and associated mask features
    from input frames. Adapted from unsupervised keypoint detection.

    Parameters
    ----------
    M         : Number of foreground particles.
    d_mask    : Dimension of per-keypoint mask features.
    d_attr    : Dimension of per-keypoint dynamic attribute features.
    """

    def __init__(self, M: int = 8, d_mask: int = 32, d_attr: int = 30) -> None:
        super().__init__()
        self.M = M
        self.d_mask = d_mask
        self.d_attr = d_attr

        # Shared visual feature extractor
        self.feature_net = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3),  # 112×112
            nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),  # 56×56
            nn.GELU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),  # 28×28
            nn.GELU(),
            nn.Conv2d(256, 256, 3, stride=2, padding=1),  # 14×14
            nn.GELU(),
        )

        # Keypoint heatmap head: 256 → M channels (one heatmap per particle)
        self.kp_head = nn.Conv2d(256, M, 1)

        # Mask feature head: 256 → M * d_mask features at keypoint location
        self.mask_head = nn.Conv2d(256, M * d_mask, 1)

        # Dynamic attribute head (temporal): spatial features → attributes
        self.attr_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, M * d_attr),
        )

        # Background encoder: global average → d_bg
        self.bg_encoder = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 128),
        )

    def forward(self, frame: Tensor) -> dict[str, Tensor]:
        """Encode a single frame into particle representations.

        Parameters
        ----------
        frame : [B, 3, H, W]

        Returns
        -------
        dict with:
            "positions"     : [B, M, 2]      — normalized (x, y) ∈ [-1, 1]
            "mask_features" : [B, M, d_mask] — per-particle mask features
            "attributes"    : [B, M, d_attr] — per-particle dynamic attributes
            "background"    : [B, d_bg=128]  — background latent
            "heatmaps"      : [B, M, H', W'] — raw spatial heatmaps (for recon loss)
        """
        B = frame.shape[0]
        feat = self.feature_net(frame)  # [B, 256, 14, 14]
        H_f, W_f = feat.shape[2], feat.shape[3]

        # Keypoint heatmaps + spatial expectation to get positions
        heatmaps = self.kp_head(feat)  # [B, M, 14, 14]
        heatmaps_soft = F.softmax(heatmaps.view(B, self.M, -1), dim=-1)
        heatmaps_soft = heatmaps_soft.view(B, self.M, H_f, W_f)

        # Spatial expectation: compute (x, y) as weighted average of grid
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H_f, device=frame.device),
            torch.linspace(-1, 1, W_f, device=frame.device),
            indexing="ij",
        )
        px = (heatmaps_soft * grid_x.unsqueeze(0).unsqueeze(0)).sum(dim=[2, 3])  # [B, M]
        py = (heatmaps_soft * grid_y.unsqueeze(0).unsqueeze(0)).sum(dim=[2, 3])  # [B, M]
        positions = torch.stack([px, py], dim=-1)  # [B, M, 2]

        # Sample mask features at keypoint locations via bilinear interpolation
        mask_feat_map = self.mask_head(feat)  # [B, M*d_mask, 14, 14]
        mask_feat_map = mask_feat_map.view(B * self.M, self.d_mask, H_f, W_f)
        # Sample at keypoint positions using grid_sample
        sample_grid = positions.view(B * self.M, 1, 1, 2)  # [B*M, 1, 1, 2]
        mask_features = F.grid_sample(
            mask_feat_map, sample_grid, align_corners=True, mode="bilinear"
        )  # [B*M, d_mask, 1, 1]
        mask_features = mask_features.view(B, self.M, self.d_mask)  # [B, M, d_mask]

        # Dynamic attributes from global pooled features
        attrs_flat = self.attr_head(feat)  # [B, M*d_attr]
        attributes = attrs_flat.view(B, self.M, self.d_attr)  # [B, M, d_attr]

        # Background
        background = self.bg_encoder(feat)  # [B, 128]

        return {
            "positions": positions,
            "mask_features": mask_features,
            "attributes": attributes,
            "background": background,
            "heatmaps": heatmaps,
        }


class ParticleContextModule(nn.Module):
    """Context module K_ψ: infers latent actions from particle sequences.

    Architecture: 3-layer Transformer on particle latent sequence across T frames.

    Parameters
    ----------
    d_particle : Per-particle latent dim (64).
    d_context  : Context embedding output dim.
    depth      : Transformer depth (3).
    """

    def __init__(self, d_particle: int = 64, d_context: int = 64, depth: int = 3) -> None:
        super().__init__()
        self.proj_in = nn.Linear(d_particle, 128)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=256, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.proj_out = nn.Linear(128, d_context)

    def forward(self, particle_seq: Tensor) -> Tensor:
        """Infer context (inverse dynamics) from particle trajectory.

        Parameters
        ----------
        particle_seq : [B, T, d_particle] — particle latents across T frames.

        Returns
        -------
        z_c : [B, d_context] — context embedding (latent action).
        """
        x = self.proj_in(particle_seq)  # [B, T, 128]
        x = self.transformer(x)         # [B, T, 128]
        z_c = self.proj_out(x[:, -1])   # [B, d_context] — use last token
        return z_c


class AdaLN(nn.Module):
    """Adaptive Layer Normalization conditioned on an external vector.

    Applies: γ(c) * norm(x) + β(c)
    where γ, β are learned linear projections from context c.
    """

    def __init__(self, d_model: int, d_cond: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.proj = nn.Linear(d_cond, d_model * 2)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        """x: [B, ..., d_model], cond: [B, d_cond]  →  [B, ..., d_model]"""
        gamma_beta = self.proj(cond)  # [B, 2*d_model]
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        # Broadcast to x shape
        while gamma.dim() < x.dim():
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)
        return self.norm(x) * (1 + gamma) + beta


class ParticleDynamicsModule(nn.Module):
    """Dynamics module F_ξ: rolls particle state forward conditioned on context.

    Architecture: 4-layer Transformer with AdaLN conditioning on context embedding.
    Models: p_ξ(z^t | z^{<t}) = Decoder_F(AdaLN(h_dyn, z_c))

    Parameters
    ----------
    d_particle : Per-particle input dim (64).
    d_context  : Context embedding dim.
    depth      : Transformer depth (4).
    """

    def __init__(self, d_particle: int = 64, d_context: int = 64, depth: int = 4) -> None:
        super().__init__()
        d_model = 128
        self.proj_in = nn.Linear(d_particle, d_model)

        # Transformer blocks with AdaLN
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "attn": nn.MultiheadAttention(d_model, 4, batch_first=True),
                "adaLN1": AdaLN(d_model, d_context),
                "ffn": nn.Sequential(
                    nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Linear(d_model * 4, d_model)
                ),
                "adaLN2": AdaLN(d_model, d_context),
            })
            for _ in range(depth)
        ])

        # Output: predict mean and log_std of next-step particle distribution
        self.mu_head = nn.Linear(d_model, d_particle)
        self.log_std_head = nn.Linear(d_model, d_particle)

    def forward(self, z_prev: Tensor, z_c: Tensor) -> tuple[Tensor, Tensor]:
        """Predict distribution over next particle state.

        Parameters
        ----------
        z_prev : [B, M, d_particle] — previous particle latents.
        z_c    : [B, d_context]     — context embedding (latent action).

        Returns
        -------
        mu     : [B, M, d_particle] — predicted mean of p_ξ(z^t | z^{<t}).
        log_std: [B, M, d_particle] — predicted log std.
        """
        x = self.proj_in(z_prev)  # [B, M, 128]

        for block in self.blocks:
            # Self-attention with AdaLN pre-norm
            normed = block["adaLN1"](x, z_c)
            attn_out, _ = block["attn"](normed, normed, normed, need_weights=False)
            x = x + attn_out
            # FFN with AdaLN pre-norm
            x = x + block["ffn"](block["adaLN2"](x, z_c))

        mu = self.mu_head(x)           # [B, M, d_particle]
        log_std = self.log_std_head(x) # [B, M, d_particle]
        log_std = log_std.clamp(-4, 4) # Numerical stability
        return mu, log_std


class ParticleDecoder(nn.Module):
    """Simple MLP decoder for reconstruction loss during training.

    Reconstructs a spatial feature map from particle positions + latents.
    Used only for computing L_recon in the temporal ELBO.
    """

    def __init__(self, M: int = 8, d_particle: int = 64, d_bg: int = 128) -> None:
        super().__init__()
        d_in = M * d_particle + d_bg
        self.mlp = nn.Sequential(
            nn.Linear(d_in, 512),
            nn.GELU(),
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Linear(512, 3 * 14 * 14),  # 3 channels, 14×14 spatial (downsampled)
        )
        self.M = M
        self.d_particle = d_particle

    def forward(self, z_fg: Tensor, z_bg: Tensor) -> Tensor:
        """Decode particles to spatial reconstruction.

        Parameters
        ----------
        z_fg : [B, M, d_particle]
        z_bg : [B, d_bg]

        Returns
        -------
        recon : [B, 3, 14, 14] — reconstructed downsampled frame
        """
        B = z_fg.shape[0]
        z_flat = z_fg.reshape(B, -1)          # [B, M*d_particle]
        x = torch.cat([z_flat, z_bg], dim=-1)  # [B, M*d_particle + d_bg]
        out = self.mlp(x)
        return out.view(B, 3, 14, 14)


class ParticleWorldModel(nn.Module):
    """P-WM: Particle Object Expert World Model (LPWM style).

    Section 4.2
    """

    def __init__(
        self,
        M: int = 8,
        d_particle: int = 64,
        d_bg: int = 128,
        d_obj: int = 256,
        beta_static: float = 0.1,
        beta_dynamic: float = 1.0,
    ) -> None:
        super().__init__()
        self.M = M
        self.d_particle = d_particle
        self.d_bg = d_bg
        self.beta_static = beta_static
        self.beta_dynamic = beta_dynamic

        self.encoder = KeypointEncoder(M=M, d_mask=32, d_attr=30)
        self.context_module = ParticleContextModule(d_particle=d_particle, d_context=d_particle)
        self.dynamics = ParticleDynamicsModule(d_particle=d_particle, d_context=d_particle)
        self.decoder = ParticleDecoder(M=M, d_particle=d_particle, d_bg=d_bg)

        # Cross-conditioning: receives projected V-WM depth features (Section 4.9)
        # W_cross_PV ∈ R^(d_vis_pool × d_particle) = R^(256 × 64)
        self.cross_cond_proj = nn.Linear(256, d_particle)

        # Projection from raw concat dim (192) to d_obj (256)
        d_concat = d_particle + d_bg  # 64 + 128 = 192
        self.pool_proj = nn.Linear(d_concat, d_obj)

        # Per-particle posterior networks: q_φ(z^t | I_t)
        self.posterior_mu = nn.Linear(d_particle, d_particle)
        self.posterior_log_std = nn.Linear(d_particle, d_particle)

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #

    def forward_encode(
        self, frames: Tensor, depth: Tensor | None = None, vis_features: Tensor | None = None
    ) -> dict[str, Tensor]:
        """Encode video frames to particle representations.

        Parameters
        ----------
        frames       : [B, T, 3, H, W]
        depth        : [B, T, 1, H, W] or None  — optional depth maps
        vis_features : [B, d_vis_pool=256] or None — V-WM depth features for cross-cond

        Returns
        -------
        particles dict with:
            "z_fg"      : [B, T, M, d_particle]
            "z_bg"      : [B, T, d_bg]
            "positions" : [B, T, M, 2]
            "z_obj"     : [B, d_obj=256]          — pooled expert output
        """
        B, T, C, H, W = frames.shape
        frames_flat = rearrange(frames, "b t c h w -> (b t) c h w")

        enc_out = self.encoder(frames_flat)

        # Assemble per-particle latents: concat keypoint+mask+attr
        pos = rearrange(enc_out["positions"], "(b t) m d -> b t m d", b=B, t=T)
        mask_f = rearrange(enc_out["mask_features"], "(b t) m d -> b t m d", b=B, t=T)
        attrs = rearrange(enc_out["attributes"], "(b t) m d -> b t m d", b=B, t=T)
        bg = rearrange(enc_out["background"], "(b t) d -> b t d", b=B, t=T)

        z_fg = torch.cat([pos, mask_f, attrs], dim=-1)  # [B, T, M, 64]

        # Optional V-WM cross-conditioning (Section 4.9)
        if vis_features is not None:
            vis_bias = self.cross_cond_proj(vis_features)  # [B, d_particle]
            z_fg = z_fg + vis_bias.unsqueeze(1).unsqueeze(1)

        # Pool: mean over particles and time → concat with bg → project
        z_fg_mean = z_fg.mean(dim=[1, 2])        # [B, d_particle]
        z_bg_mean = bg.mean(dim=1)               # [B, d_bg]
        z_concat = torch.cat([z_fg_mean, z_bg_mean], dim=-1)  # [B, 192]
        z_obj = self.pool_proj(z_concat)          # [B, 256]

        return {
            "z_fg": z_fg,
            "z_bg": bg,
            "positions": pos,
            "z_obj": z_obj,
        }

    def forward_dynamics(
        self, particles_prev: dict[str, Tensor], context: Tensor
    ) -> dict[str, Tensor]:
        """Roll particle state forward one step.

        Parameters
        ----------
        particles_prev : dict from forward_encode at time t-1.
        context        : [B, d_particle] — context embedding from K_ψ.

        Returns
        -------
        dict with "mu": [B, M, d_particle], "log_std": [B, M, d_particle]
        """
        z_prev = particles_prev["z_fg"][:, -1]  # [B, M, d_particle], last frame
        mu, log_std = self.dynamics(z_prev, context)
        return {"mu": mu, "log_std": log_std}

    def compute_lpwm_loss(
        self, particles: dict[str, Tensor], frames: Tensor
    ) -> Tensor:
        """Compute the temporal ELBO (L_LPWM).

        L_LPWM = L_recon + β_static * KL_static + β_dynamic * KL_dynamic

        L_recon = MSE between decoded reconstruction and downsampled input frame.
        KL_static = D_KL(q_φ(z^t | I_t) || N(0, I))
        KL_dynamic = D_KL(q_φ(z^t | z^{<t}, I_t) || p_ξ(z^t | z^{<t}))

        Parameters
        ----------
        particles : dict from forward_encode.
        frames    : [B, T, 3, H, W] — original input frames.

        Returns
        -------
        loss_total, loss_recon, kl_static, kl_dynamic (all scalars).
        """
        B, T, M, D = particles["z_fg"].shape
        z_fg = particles["z_fg"]  # [B, T, M, D]
        z_bg = particles["z_bg"]  # [B, T, d_bg]

        # Reconstruction loss at final time step
        # Downsample target to 14×14 for efficiency
        target = F.interpolate(frames[:, -1], size=(14, 14), mode="bilinear", align_corners=False)
        recon = self.decoder(z_fg[:, -1], z_bg[:, -1])
        loss_recon = F.mse_loss(recon, target)

        # Static KL: q(z|I) vs N(0, I)
        # Use posterior network on encoded z_fg
        z_flat = z_fg.reshape(B * T * M, D)
        mu_q = self.posterior_mu(z_flat)
        log_std_q = self.posterior_log_std(z_flat).clamp(-4, 4)
        # D_KL(N(mu, sigma) || N(0, I)) = 0.5 * (mu^2 + sigma^2 - 1 - 2*log_sigma)
        kl_static = 0.5 * (mu_q.pow(2) + log_std_q.exp().pow(2) - 1 - 2 * log_std_q)
        kl_static = kl_static.mean()

        # Dynamic KL: requires context module + dynamics predictions
        # Use particle sequence to infer context
        z_seq = z_fg.mean(dim=2)  # [B, T, D] — mean over particles
        z_c = self.context_module(z_seq)  # [B, d_context]
        dyn_out = self.forward_dynamics(particles, z_c)
        mu_p = dyn_out["mu"]      # [B, M, D]
        log_std_p = dyn_out["log_std"]  # [B, M, D]

        # Posterior at final frame
        mu_q_last = mu_q.view(B, T, M, D)[:, -1]       # [B, M, D]
        log_std_q_last = log_std_q.view(B, T, M, D)[:, -1]

        # D_KL(N(mu_q, sigma_q) || N(mu_p, sigma_p))
        kl_dynamic = (
            log_std_p - log_std_q_last
            + (log_std_q_last.exp().pow(2) + (mu_q_last - mu_p).pow(2))
            / (2 * log_std_p.exp().pow(2) + 1e-8)
            - 0.5
        )
        kl_dynamic = kl_dynamic.mean()

        loss_total = loss_recon + self.beta_static * kl_static + self.beta_dynamic * kl_dynamic
        return loss_total
