"""Visual Spatial Expert (V-WM) — V-JEPA 2 style.

Architecture: ViT-L encoder + masked latent predictor.
The decoder is used ONLY during training for the JEPA latent prediction loss.
It is NOT called during inference (Section 4.1, Section 2 exclusion #3).

Encoder:
    z_vis = ViT_L(x_{0:T})   x ∈ R^(B × T × 3 × H × W)
    Output patches: R^(B × T × P × D_vis),  D_vis=768, P=196

Pooled expert output:
    z_vis_pooled = mean_pool(z_vis) ∈ R^(B × d_vis=256)

JEPA loss (training only):
    L_JEPA = (1/|M|) Σ_{i∈M} || sg(ẑ^i_{t+1}) - z^i_{t+1} ||_2^2
    where M is masked patch indices, sg = stop-gradient.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

try:
    import timm
    _TIMM_AVAILABLE = True
except ImportError:
    _TIMM_AVAILABLE = False


class MaskedLatentPredictor(nn.Module):
    """Predicts masked patch latents from visible context.

    Architecture: 6-layer Transformer, d_model=768, 12 heads.
    Used during training only (Section 4.1).

    Parameters
    ----------
    d_model : Transformer hidden dimension (matches ViT-L output = 768).
    depth   : Number of Transformer layers.
    heads   : Number of attention heads.
    """

    def __init__(self, d_model: int = 768, depth: int = 6, heads: int = 12) -> None:
        super().__init__()
        self.d_model = d_model
        # Learnable mask token
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=d_model * 4,
            batch_first=True,
            norm_first=True,  # Pre-LayerNorm (more stable)
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, z_ctx: Tensor, mask_indices: Tensor) -> Tensor:
        """Predict latents at masked positions.

        Parameters
        ----------
        z_ctx        : [B, N_vis, d_model] — visible (unmasked) patch latents.
        mask_indices : [B, N_mask] long    — indices of masked patches.

        Returns
        -------
        z_pred : [B, N_mask, d_model] — predicted latents at masked positions.

        Section 4.1: ẑ_{t+1} = Pred(z_{0:t}, mask_tokens)
        """
        B, N_vis, D = z_ctx.shape
        N_mask = mask_indices.shape[1]

        # Replace masked positions with learnable mask token
        mask_tokens = self.mask_token.expand(B, N_mask, -1)

        # Concatenate visible patches + mask tokens
        x = torch.cat([z_ctx, mask_tokens], dim=1)  # [B, N_vis+N_mask, D]
        x = self.transformer(x)
        x = self.norm(x)

        # Return only the mask-token predictions
        z_pred = x[:, N_vis:, :]  # [B, N_mask, D]
        return z_pred


class VisualWorldModel(nn.Module):
    """V-WM: Visual Spatial Expert World Model.

    Parameters
    ----------
    d_vis_patch   : ViT-L patch embedding dim (768, fixed by architecture).
    d_vis_pooled  : Pooled output dim projected to d_expert (256).
    pretrained    : Whether to load pretrained ViT-L weights via timm.
    jepa_depth    : MaskedLatentPredictor depth (6).
    jepa_heads    : MaskedLatentPredictor heads (12).
    mask_ratio    : Fraction of patches to mask during JEPA training (0.75).
    """

    def __init__(
        self,
        d_vis_patch: int = 768,
        d_vis_pooled: int = 256,
        pretrained: bool = True,
        jepa_depth: int = 6,
        jepa_heads: int = 12,
        mask_ratio: float = 0.75,
    ) -> None:
        super().__init__()
        self.d_vis_patch = d_vis_patch
        self.d_vis_pooled = d_vis_pooled
        self.mask_ratio = mask_ratio

        # ViT-L encoder — load from timm with pretrained weights
        if _TIMM_AVAILABLE:
            self.encoder = timm.create_model(
                "vit_large_patch16_224",
                pretrained=pretrained,
                num_classes=0,       # remove classification head
                global_pool="",      # return all patch tokens, not pooled
            )
        else:
            # Fallback: build a minimal ViT-L from scratch
            self.encoder = _build_vit_large()

        # Temporal positional embedding — learned, added per-frame
        # Max T=16 frames; P=196 patches per frame
        self.temporal_pos_embed = nn.Embedding(16, d_vis_patch)

        # Predictor (training only)
        self.predictor = MaskedLatentPredictor(d_vis_patch, jepa_depth, jepa_heads)

        # Projection from patch dim (768) to expert pooled dim (256)
        self.pool_proj = nn.Sequential(
            nn.LayerNorm(d_vis_patch),
            nn.Linear(d_vis_patch, d_vis_pooled),
        )

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #

    def forward_encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Encode a video clip to patch latents and pooled expert output.

        Parameters
        ----------
        x : [B, T, 3, H, W]  — input video frames, normalized to ImageNet stats.

        Returns
        -------
        z_vis_patches : [B, T, P, d_vis_patch=768] — per-frame patch latents.
        z_vis_pooled  : [B, d_vis_pooled=256]      — mean-pooled expert output.

        Section 4.1
        """
        B, T, C, H, W = x.shape

        # Reshape to process all frames through ViT-L simultaneously
        x_flat = rearrange(x, "b t c h w -> (b t) c h w")

        # ViT-L forward: returns [B*T, P+1, d_vis] where P=196, +1 for CLS
        if _TIMM_AVAILABLE:
            z_flat = self.encoder.forward_features(x_flat)  # [B*T, 197, 768]
            # Drop CLS token, keep patch tokens
            z_patches = z_flat[:, 1:, :]  # [B*T, 196, 768]
        else:
            z_patches = self.encoder(x_flat)  # [B*T, P, 768]

        P = z_patches.shape[1]

        # Add temporal positional embedding
        t_ids = torch.arange(T, device=x.device).unsqueeze(0).expand(B, -1)  # [B, T]
        t_embed = self.temporal_pos_embed(t_ids)  # [B, T, 768]
        t_embed = t_embed.unsqueeze(2).expand(-1, -1, P, -1)  # [B, T, P, 768]
        t_embed_flat = rearrange(t_embed, "b t p d -> (b t) p d")
        z_patches = z_patches + t_embed_flat  # [B*T, P, 768]

        z_vis_patches = rearrange(z_patches, "(b t) p d -> b t p d", b=B, t=T)

        # Pool: mean over T and P → [B, 768], then project to [B, 256]
        z_mean = z_vis_patches.mean(dim=[1, 2])  # [B, 768]
        z_vis_pooled = self.pool_proj(z_mean)     # [B, 256]

        return z_vis_patches, z_vis_pooled

    def forward_predict(self, z_ctx: Tensor, mask_indices: Tensor) -> Tensor:
        """Predict latents at masked positions (training only).

        Parameters
        ----------
        z_ctx        : [B, N_vis, d_vis_patch] — visible patch latents.
        mask_indices : [B, N_mask] long        — masked patch indices.

        Returns
        -------
        z_pred : [B, N_mask, d_vis_patch]

        Section 4.1: ẑ_{t+1} = Pred(z_{0:t}, mask_tokens)
        """
        return self.predictor(z_ctx, mask_indices)

    def compute_jepa_loss(
        self, z_pred: Tensor, z_target: Tensor, mask: Tensor
    ) -> Tensor:
        """Compute JEPA latent prediction loss.

        L_JEPA = (1/|M|) Σ_{i∈M} || sg(ẑ^i_{t+1}) - z^i_{t+1} ||_2^2

        Parameters
        ----------
        z_pred   : [B, N_mask, d_vis_patch] — predictor outputs.
        z_target : [B, N_mask, d_vis_patch] — encoder targets (stop-gradient applied here).
        mask     : [B, N_mask] bool         — True for masked positions.

        Returns
        -------
        loss : scalar  — mean squared error over masked patches.

        Section 4.1: sg = stop-gradient on the target branch.
        """
        # Stop-gradient on target (EMA target encoder should be used in full pipeline)
        z_target_sg = z_target.detach()

        # L2 loss over masked positions
        diff = z_pred - z_target_sg           # [B, N_mask, D]
        loss = diff.pow(2).mean(dim=-1)       # [B, N_mask]

        if mask.any():
            loss = loss[mask].mean()
        else:
            loss = loss.mean()

        return loss

    def make_random_mask(self, B: int, T: int, P: int, device: torch.device) -> tuple[Tensor, Tensor]:
        """Create random block masks for JEPA training.

        Returns
        -------
        vis_idx  : [B, N_vis]  long — visible patch indices
        mask_idx : [B, N_mask] long — masked patch indices
        """
        N_total = T * P
        N_mask = int(N_total * self.mask_ratio)
        N_vis = N_total - N_mask

        # Random masking (independent per batch item)
        perm = torch.rand(B, N_total, device=device).argsort(dim=-1)
        vis_idx = perm[:, :N_vis]
        mask_idx = perm[:, N_vis:]
        return vis_idx, mask_idx


def _build_vit_large() -> nn.Module:
    """Minimal ViT-L fallback when timm is not installed.

    Returns a module with forward(x) → [B*T, P, 768].
    This is a simplified implementation for offline/testing use.
    """
    import torch.nn as nn

    class _SimplePatchEmbed(nn.Module):
        def __init__(self):
            super().__init__()
            # patch_size=16, in_chans=3, embed_dim=768
            self.proj = nn.Conv2d(3, 768, kernel_size=16, stride=16)
            self.norm = nn.LayerNorm(768)

        def forward(self, x):
            x = self.proj(x)  # [B, 768, H/16, W/16]
            x = x.flatten(2).transpose(1, 2)  # [B, P, 768]
            return self.norm(x)

    class _ViTLFallback(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_embed = _SimplePatchEmbed()
            self.pos_embed = nn.Parameter(torch.zeros(1, 196, 768))
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=768, nhead=16, dim_feedforward=3072, batch_first=True, norm_first=True
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=24)
            self.norm = nn.LayerNorm(768)
            nn.init.trunc_normal_(self.pos_embed, std=0.02)

        def forward(self, x):
            x = self.patch_embed(x) + self.pos_embed
            x = self.transformer(x)
            return self.norm(x)

    return _ViTLFallback()
