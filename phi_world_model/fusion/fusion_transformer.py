"""Fusion Transformer — cross-attention fusion of six expert latents.

Architecture (Section 4.9):
    expert_latents = stack([z_vis, z_obj, z_tmp, z_act, z_aud, z_sem])
    shape: [B, 6, d_expert=256]

    Cross-attention update:
        K = W_K * expert_latents   [B, 6, d_k]
        V = W_V * expert_latents   [B, 6, d_v]
        Q = W_Q * z_world^{t-1}   [B, 1, d_q]
        A = softmax(Q * K^T / sqrt(d_k))   [B, num_heads, 1, 6]
        c_t = A * V → [B, d_world]
        z_world^t = LayerNorm(z_world^{t-1} + FFN(c_t))

    Hyperparameters:
        num_heads=8, d_k=d_v=d_world/num_heads=128, depth=4
        FFN: Linear(1024, 4096) → GELU → Linear(4096, 1024)

Cross-conditioning projection heads (Section 4.9) are also housed here.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class CrossAttentionLayer(nn.Module):
    """Single cross-attention layer: world state queries into expert latents.

    Q from z_world (world state), K/V from expert_latents.

    Parameters
    ----------
    d_world    : World state dimension (1024).
    d_expert   : Expert latent dimension (256).
    num_heads  : Number of attention heads (8).
    """

    def __init__(self, d_world: int = 1024, d_expert: int = 256, num_heads: int = 8) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.d_head = d_world // num_heads  # 128

        # Q projects world state → query
        self.W_Q = nn.Linear(d_world, d_world, bias=False)
        # K, V project expert latents → keys/values
        self.W_K = nn.Linear(d_expert, d_world, bias=False)
        self.W_V = nn.Linear(d_expert, d_world, bias=False)
        self.W_O = nn.Linear(d_world, d_world, bias=False)

        self.scale = math.sqrt(self.d_head)

    def forward(self, z_world: Tensor, expert_latents: Tensor) -> Tensor:
        """Cross-attention from world state into expert latents.

        Parameters
        ----------
        z_world       : [B, d_world]    — current world state.
        expert_latents: [B, N_e, d_expert] — stacked expert latents (N_e=6).

        Returns
        -------
        context : [B, d_world] — aggregated context from experts.
        """
        B, N_e, _ = expert_latents.shape

        # Q: [B, 1, d_world]
        Q = self.W_Q(z_world).unsqueeze(1)  # [B, 1, d_world]
        # K, V: [B, N_e, d_world]
        K = self.W_K(expert_latents)        # [B, N_e, d_world]
        V = self.W_V(expert_latents)        # [B, N_e, d_world]

        # Reshape for multi-head: [B, heads, seq, d_head]
        def split_heads(x: Tensor) -> Tensor:
            b, s, d = x.shape
            x = x.view(b, s, self.num_heads, self.d_head)
            return x.permute(0, 2, 1, 3)  # [B, H, S, d_head]

        Q_h = split_heads(Q)   # [B, H, 1, d_head]
        K_h = split_heads(K)   # [B, H, N_e, d_head]
        V_h = split_heads(V)   # [B, H, N_e, d_head]

        # Attention: [B, H, 1, N_e]
        attn = torch.matmul(Q_h, K_h.transpose(-2, -1)) / self.scale
        attn = F.softmax(attn, dim=-1)

        # Context: [B, H, 1, d_head]
        context = torch.matmul(attn, V_h)

        # Merge heads: [B, 1, d_world] → [B, d_world]
        context = context.permute(0, 2, 1, 3).contiguous()
        context = context.view(B, 1, self.num_heads * self.d_head)
        context = context.squeeze(1)  # [B, d_world]

        return self.W_O(context)


class FusionTransformerLayer(nn.Module):
    """One layer of the fusion transformer: cross-attention + residual + FFN.

    z_world^t = LayerNorm(z_world^{t-1} + FFN(cross_attn(z_world^{t-1}, experts)))
    """

    def __init__(
        self,
        d_world: int = 1024,
        d_expert: int = 256,
        num_heads: int = 8,
        ffn_mult: int = 4,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_world)
        self.norm2 = nn.LayerNorm(d_world)
        self.cross_attn = CrossAttentionLayer(d_world, d_expert, num_heads)
        self.ffn = nn.Sequential(
            nn.Linear(d_world, d_world * ffn_mult),  # 1024 → 4096
            nn.GELU(),
            nn.Linear(d_world * ffn_mult, d_world),  # 4096 → 1024
        )

    def forward(self, z_world: Tensor, expert_latents: Tensor) -> Tensor:
        """
        z_world       : [B, d_world]
        expert_latents: [B, N_e, d_expert]
        →  z_world_new: [B, d_world]
        """
        # Cross-attention with pre-norm
        attn_out = self.cross_attn(self.norm1(z_world), expert_latents)
        z_world = z_world + attn_out

        # FFN with pre-norm
        z_world = z_world + self.ffn(self.norm2(z_world))
        return z_world


class FusionTransformer(nn.Module):
    """Cross-attention fusion of six expert latents into world state.

    Parameters
    ----------
    d_expert   : Expert latent dimension (256).
    d_world    : World state dimension (1024).
    num_heads  : Attention heads (8).
    depth      : Number of fusion layers (4).
    ffn_mult   : FFN hidden multiplier (4, giving 4096 hidden).

    Section 4.9
    """

    def __init__(
        self,
        d_expert: int = 256,
        d_world: int = 1024,
        num_heads: int = 8,
        depth: int = 4,
        ffn_mult: int = 4,
    ) -> None:
        super().__init__()
        self.d_world = d_world
        self.d_expert = d_expert

        self.layers = nn.ModuleList([
            FusionTransformerLayer(d_world, d_expert, num_heads, ffn_mult)
            for _ in range(depth)
        ])

        self.final_norm = nn.LayerNorm(d_world)

        # Initial world state projection (bootstraps z_world from expert mean)
        self.init_proj = nn.Linear(d_expert, d_world)

    def forward(
        self,
        expert_latents: dict[str, Tensor],
        z_world_prev: Tensor | None = None,
    ) -> Tensor:
        """Fuse expert latents into updated world state.

        Parameters
        ----------
        expert_latents : dict with keys "vis","obj","tmp","act","aud","sem",
                         each Tensor [B, d_expert=256].
        z_world_prev   : [B, d_world=1024] — previous world state, or None
                         (bootstraps from mean of expert latents on first step).

        Returns
        -------
        z_world : [B, d_world=1024] — updated world state.

        Section 4.9
        """
        # Stack expert latents: [B, 6, d_expert]
        ordered_keys = ["vis", "obj", "tmp", "act", "aud", "sem"]
        stacked = torch.stack(
            [expert_latents[k] for k in ordered_keys], dim=1
        )  # [B, 6, 256]

        # Bootstrap world state if not provided
        if z_world_prev is None:
            z_world = self.init_proj(stacked.mean(dim=1))  # [B, d_world]
        else:
            z_world = z_world_prev

        # Apply fusion layers
        for layer in self.layers:
            z_world = layer(z_world, stacked)

        return self.final_norm(z_world)


class CrossConditioningHeads(nn.Module):
    """Learned projection heads for cross-expert conditioning (Section 4.9).

    These are trained jointly with the FusionTransformer in Phase 2.
    No hardcoded routing — all conditioning is learned.

    Conditioning:
        P-WM ← projected V-WM depth features   W_cross_PV: R^{d_vis → d_particle=64}
        T-WM ← projected P-WM particle mean + action token appended to GRU input
        A-WM ← concat(h_tmp, z_sem) before A-WM encoder projection
        Aud-WM ← AV contrastive (loss-based, no feature injection)
        S-WM ← summary token from each other expert (mean-pooled, projected) as context
    """

    def __init__(self, d_expert: int = 256, d_particle: int = 64) -> None:
        super().__init__()
        # V-WM → P-WM depth feature projection
        self.W_cross_PV = nn.Linear(d_expert, d_particle)  # R^{256 → 64}

        # S-WM context: summary of 5 other experts (each 256-dim)
        # Projects to DynTransformer d_model=512
        self.s_context_proj = nn.Linear(5 * d_expert, 512)

    def get_p_wm_cond(self, z_vis: Tensor) -> Tensor:
        """Project V-WM features for P-WM cross-conditioning.

        z_vis : [B, d_expert]  →  [B, d_particle=64]
        """
        return self.W_cross_PV(z_vis)

    def get_s_wm_context(self, expert_latents: dict[str, Tensor]) -> Tensor:
        """Aggregate summary token from all non-S experts for S-WM.

        Returns [B, 512] — DynTransformer-ready context.
        """
        keys = ["vis", "obj", "tmp", "act", "aud"]
        feats = torch.cat([expert_latents[k] for k in keys], dim=-1)  # [B, 5*256]
        return self.s_context_proj(feats)  # [B, 512]
