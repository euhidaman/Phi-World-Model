"""Semantic Intent Expert (S-WM) — Genie 2 style.

Architecture: VQ-VAE tokenizer + LAM + DynTransformer + frozen CLIP text conditioning.

VQ-VAE:
    q = VQ_VAE_encoder(x)   q ∈ {0..K-1}^{B × H' × W'}
    K=512, H'=W'=14, codebook dim=256
    L_VQ = ||x - dec(q)||^2 + β_commit * ||sg(z_e) - e||^2 + ||z_e - sg(e)||^2
    β_commit = 0.25

LAM (Latent Action Model):
    a_lat = LAM(q_t, q_{t+1})  — 4-layer Transformer, D=128

DynTransformer:
    q_{t+1} = DynTransformer(q_t, a_lat, context_cond)
    context_cond = CLIP_text(text) or learned null embedding
    6-layer causal Transformer, d_model=512, 8 heads

CLIP: frozen ViT-B/32, text encoder only.

Expert output:
    z_sem = mean_pool(DynTransformer_hidden) ∈ R^{B × d_sem=256}

Section 4.6
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

try:
    import clip as openai_clip
    _CLIP_AVAILABLE = True
except ImportError:
    _CLIP_AVAILABLE = False


class VectorQuantizer(nn.Module):
    """VQ-VAE codebook with straight-through estimator and commitment loss.

    K=512 codes of dimension d_vq=256.

    Quantization:
        e = argmin_k ||z_e - e_k||^2  (nearest neighbor)
        z_q = e[argmin]

    Loss:
        L_VQ = β_commit * ||sg(z_e) - e||^2 + ||z_e - sg(e)||^2

    Section 4.6
    """

    def __init__(self, K: int = 512, d_vq: int = 256, beta_commit: float = 0.25) -> None:
        super().__init__()
        self.K = K
        self.d_vq = d_vq
        self.beta_commit = beta_commit
        self.codebook = nn.Embedding(K, d_vq)
        nn.init.uniform_(self.codebook.weight, -1.0 / K, 1.0 / K)

    def forward(self, z_e: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Quantize encoder output.

        Parameters
        ----------
        z_e : [B, H', W', d_vq] — encoder output (continuous).

        Returns
        -------
        z_q      : [B, H', W', d_vq] — quantized (straight-through for grads).
        indices  : [B, H', W'] long  — codebook indices.
        vq_loss  : scalar            — commitment + codebook loss.

        Section 4.6
        """
        # Compute distances to all codebook entries
        B, H, W, D = z_e.shape
        z_flat = z_e.reshape(-1, D)  # [B*H*W, D]
        # ||z_e - e_k||^2 = ||z_e||^2 + ||e_k||^2 - 2 * z_e · e_k
        dist = (
            z_flat.pow(2).sum(-1, keepdim=True)
            + self.codebook.weight.pow(2).sum(-1)
            - 2 * z_flat @ self.codebook.weight.T
        )  # [B*H*W, K]

        indices_flat = dist.argmin(dim=-1)  # [B*H*W]
        indices = indices_flat.view(B, H, W)

        # Quantized vectors
        z_q_flat = self.codebook(indices_flat)  # [B*H*W, D]
        z_q = z_q_flat.view(B, H, W, D)

        # Commitment loss
        loss_commit = self.beta_commit * F.mse_loss(z_e, z_q.detach())
        # Codebook loss (moves codes towards encoder output)
        loss_codebook = F.mse_loss(z_q, z_e.detach())
        vq_loss = loss_commit + loss_codebook

        # Straight-through estimator
        z_q_st = z_e + (z_q - z_e).detach()

        return z_q_st, indices, vq_loss


class VQVAEEncoder(nn.Module):
    """CNN encoder: 224×224 → 14×14 feature map."""

    def __init__(self, d_vq: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 4, stride=2, padding=1),    # 112×112
            nn.GELU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),  # 56×56
            nn.GELU(),
            nn.Conv2d(128, 256, 4, stride=2, padding=1), # 28×28
            nn.GELU(),
            nn.Conv2d(256, d_vq, 4, stride=2, padding=1),  # 14×14
            nn.GroupNorm(32, d_vq),
        )

    def forward(self, x: Tensor) -> Tensor:
        """x: [B, 3, 224, 224]  →  [B, d_vq, 14, 14]"""
        return self.net(x)


class VQVAEDecoder(nn.Module):
    """CNN decoder: 14×14 feature map → 224×224 reconstruction."""

    def __init__(self, d_vq: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(d_vq, 256, 4, stride=2, padding=1),  # 28×28
            nn.GELU(),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),   # 56×56
            nn.GELU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),    # 112×112
            nn.GELU(),
            nn.ConvTranspose2d(64, 3, 4, stride=2, padding=1),      # 224×224
            nn.Tanh(),
        )

    def forward(self, z: Tensor) -> Tensor:
        """z: [B, d_vq, 14, 14]  →  [B, 3, 224, 224]"""
        return self.net(z)


class LatentActionModel(nn.Module):
    """LAM: infers latent actions from consecutive frame token pairs.

    Architecture: 4-layer Transformer, d_model=128.
    Input: concat token sequences q_t and q_{t+1}.
    Output: a_lat ∈ R^{B × d_lam=128}.
    """

    def __init__(self, K: int = 512, d_lam: int = 128, depth: int = 4) -> None:
        super().__init__()
        self.d_lam = d_lam
        self.token_embed = nn.Embedding(K, d_lam)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_lam, nhead=4, dim_feedforward=d_lam * 4,
            batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.out_proj = nn.Linear(d_lam, d_lam)
        # Quantization head for LAM action (K discrete actions)
        self.quant_head = nn.Linear(d_lam, K)

    def forward(self, q_t: Tensor, q_t1: Tensor) -> tuple[Tensor, Tensor]:
        """Infer latent action from frame token pair.

        Parameters
        ----------
        q_t  : [B, H', W'] long — token indices at time t.
        q_t1 : [B, H', W'] long — token indices at time t+1.

        Returns
        -------
        a_lat      : [B, d_lam]  — continuous latent action embedding.
        a_lat_logit: [B, K]      — logits for discrete action (for LAM loss).
        """
        B = q_t.shape[0]
        H, W = q_t.shape[1], q_t.shape[2]

        # Flatten spatial dims
        q_t_flat = q_t.view(B, -1)    # [B, H*W]
        q_t1_flat = q_t1.view(B, -1)  # [B, H*W]

        # Embed tokens and concatenate
        e_t = self.token_embed(q_t_flat)    # [B, H*W, d_lam]
        e_t1 = self.token_embed(q_t1_flat)  # [B, H*W, d_lam]
        x = torch.cat([e_t, e_t1], dim=1)  # [B, 2*H*W, d_lam]

        x = self.transformer(x)
        # Pool to single vector
        a_lat = self.out_proj(x.mean(dim=1))  # [B, d_lam]
        a_lat_logit = self.quant_head(a_lat)  # [B, K]
        return a_lat, a_lat_logit


class DynamicsTransformer(nn.Module):
    """6-layer causal Transformer for rolling semantic token state forward.

    d_model=512, 8 heads.
    Conditioned on CLIP text embedding via cross-attention.
    """

    def __init__(
        self,
        K: int = 512,
        d_model: int = 512,
        depth: int = 6,
        num_heads: int = 8,
        d_lam: int = 128,
        d_clip: int = 512,
    ) -> None:
        super().__init__()
        self.K = K
        self.d_model = d_model

        self.token_embed = nn.Embedding(K, d_model)
        self.pos_embed = nn.Embedding(14 * 14 + 1, d_model)  # +1 for LAM action token

        # LAM action projection
        self.lam_proj = nn.Linear(d_lam, d_model)

        # Context conditioning projection (CLIP or null)
        self.ctx_proj = nn.Linear(d_clip, d_model)

        # Transformer with cross-attention to text condition
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "self_attn": nn.MultiheadAttention(d_model, num_heads, batch_first=True),
                "cross_attn": nn.MultiheadAttention(d_model, num_heads, batch_first=True),
                "ffn": nn.Sequential(
                    nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Linear(d_model * 4, d_model)
                ),
                "norm1": nn.LayerNorm(d_model),
                "norm2": nn.LayerNorm(d_model),
                "norm3": nn.LayerNorm(d_model),
            })
            for _ in range(depth)
        ])

        self.norm_out = nn.LayerNorm(d_model)

        # Output head: predict next token logits
        self.output_head = nn.Linear(d_model, K)

        # Projection for expert pooled output (d_model → d_sem=256)
        self.pool_proj = nn.Linear(d_model, 256)

    def forward(
        self, q_t: Tensor, a_lat: Tensor, ctx_embed: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Roll semantic state one step forward.

        Parameters
        ----------
        q_t      : [B, H', W'] long — current frame token indices.
        a_lat    : [B, d_lam]       — latent action embedding.
        ctx_embed: [B, d_model]     — context conditioning (CLIP or null).

        Returns
        -------
        logits  : [B, H'*W', K]  — predicted next token logits.
        z_sem   : [B, d_sem=256] — expert output (mean-pooled hidden).
        """
        B = q_t.shape[0]
        H, W = q_t.shape[1], q_t.shape[2]
        N = H * W

        # Token embeddings + positional
        q_flat = q_t.view(B, N)                        # [B, N]
        tok_emb = self.token_embed(q_flat)              # [B, N, d_model]
        pos_ids = torch.arange(N, device=q_t.device).unsqueeze(0)
        tok_emb = tok_emb + self.pos_embed(pos_ids)

        # Prepend LAM action token
        lam_tok = self.lam_proj(a_lat).unsqueeze(1)    # [B, 1, d_model]
        lam_pos = self.pos_embed(
            torch.full((B, 1), N, device=q_t.device, dtype=torch.long)
        )
        lam_tok = lam_tok + lam_pos
        x = torch.cat([lam_tok, tok_emb], dim=1)       # [B, N+1, d_model]

        # Causal mask
        seq_len = x.shape[1]
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=q_t.device), diagonal=1
        )

        # Context embedding for cross-attention: [B, 1, d_model]
        ctx_kv = self.ctx_proj(ctx_embed).unsqueeze(1)  # [B, 1, d_model]

        for block in self.blocks:
            # Self-attention (causal)
            x_norm = block["norm1"](x)
            sa_out, _ = block["self_attn"](x_norm, x_norm, x_norm, attn_mask=causal_mask, need_weights=False)
            x = x + sa_out
            # Cross-attention to text/null context
            x_norm = block["norm2"](x)
            ca_out, _ = block["cross_attn"](x_norm, ctx_kv, ctx_kv, need_weights=False)
            x = x + ca_out
            # FFN
            x = x + block["ffn"](block["norm3"](x))

        x = self.norm_out(x)

        # Expert output: mean pool over all positions (skip action token)
        z_sem = self.pool_proj(x[:, 1:].mean(dim=1))  # [B, 256]

        # Next-token logits (for the N spatial positions, skip action token)
        logits = self.output_head(x[:, 1:])  # [B, N, K]

        return logits, z_sem


class SemanticWorldModel(nn.Module):
    """S-WM: Semantic Intent Expert World Model (Genie 2 style).

    Section 4.6
    """

    def __init__(
        self,
        K: int = 512,
        d_vq: int = 256,
        d_lam: int = 128,
        d_sem: int = 256,
        d_dyn: int = 512,
        dyn_depth: int = 6,
        dyn_heads: int = 8,
        lam_depth: int = 4,
        beta_commit: float = 0.25,
        lambda_dyn: float = 1.0,
        lambda_lam: float = 0.5,
        clip_model_name: str = "ViT-B/32",
        d_clip: int = 512,
    ) -> None:
        super().__init__()
        self.K = K
        self.lambda_dyn = lambda_dyn
        self.lambda_lam = lambda_lam
        self.d_clip = d_clip

        # VQ-VAE
        self.vqvae_encoder = VQVAEEncoder(d_vq)
        self.vq = VectorQuantizer(K, d_vq, beta_commit)
        self.vqvae_decoder = VQVAEDecoder(d_vq)

        # LAM
        self.lam = LatentActionModel(K, d_lam, lam_depth)

        # DynTransformer
        self.dyn_transformer = DynamicsTransformer(K, d_dyn, dyn_depth, dyn_heads, d_lam, d_clip)

        # CLIP text encoder (frozen)
        if _CLIP_AVAILABLE:
            clip_model, _ = openai_clip.load(clip_model_name, device="cpu")
            self.clip_text_encoder = clip_model.encode_text
            # Freeze all CLIP parameters
            for p in clip_model.parameters():
                p.requires_grad_(False)
            self._clip_model = clip_model
        else:
            self.clip_text_encoder = None
            self._clip_model = None

        # Learned null embedding (used when no text prompt given)
        self.null_text_embed = nn.Parameter(torch.zeros(d_clip))

        # Cross-conditioning from other experts (Section 4.9):
        # S-WM receives summary token from each other expert as context
        # 5 other experts (V, P, T, A, Aud), each 256-dim
        self.expert_context_proj = nn.Linear(5 * 256, d_dyn)

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #

    def forward_tokenize(self, frames: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Tokenize frames via VQ-VAE.

        Parameters
        ----------
        frames : [B, 3, H, W] or [B, T, 3, H, W] — input frames.

        Returns
        -------
        q_tokens : [..., 14, 14] long — discrete token indices.
        z_q      : [..., 14, 14, d_vq] — quantized continuous features.
        vq_loss  : scalar — VQ training loss.
        """
        if frames.dim() == 5:
            B, T, C, H, W = frames.shape
            frames_flat = rearrange(frames, "b t c h w -> (b t) c h w")
            q_tokens, z_q, vq_loss = self._tokenize_single(frames_flat)
            q_tokens = q_tokens.view(B, T, *q_tokens.shape[1:])
            z_q = z_q.view(B, T, *z_q.shape[1:])
        else:
            q_tokens, z_q, vq_loss = self._tokenize_single(frames)

        return q_tokens, z_q, vq_loss

    def _tokenize_single(self, frame: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Tokenize a single frame or batch of frames [B, 3, H, W]."""
        z_e = self.vqvae_encoder(frame)      # [B, d_vq, 14, 14]
        # Rearrange to [B, 14, 14, d_vq] for VQ
        z_e = rearrange(z_e, "b d h w -> b h w d")
        z_q_st, indices, vq_loss = self.vq(z_e)  # z_q_st: [B, 14, 14, d_vq]
        return indices, z_q_st, vq_loss

    def forward_lam(self, q_t: Tensor, q_t1: Tensor) -> tuple[Tensor, Tensor]:
        """Infer latent action from consecutive token pair.

        Section 4.6
        """
        return self.lam(q_t, q_t1)

    def get_text_embedding(
        self, text_prompt: str | None, device: torch.device
    ) -> Tensor:
        """Get CLIP text embedding or null embedding.

        Returns [1, d_clip] tensor.
        """
        if text_prompt is not None and _CLIP_AVAILABLE and self.clip_text_encoder is not None:
            tokens = openai_clip.tokenize([text_prompt]).to(device)
            with torch.no_grad():
                embed = self._clip_model.encode_text(tokens).float()  # [1, d_clip]
            return embed
        else:
            return self.null_text_embed.unsqueeze(0).to(device)  # [1, d_clip]

    def get_batch_text_embeddings(
        self, text_prompts: list[str | None], device: torch.device
    ) -> Tensor:
        """Get CLIP text embeddings for a batch.

        Returns [B, d_clip] tensor.
        """
        embeds = []
        for tp in text_prompts:
            embeds.append(self.get_text_embedding(tp, device))
        return torch.cat(embeds, dim=0)  # [B, d_clip]

    def forward_dynamics(
        self,
        q_t: Tensor,
        a_lat: Tensor,
        text_prompt: str | None = None,
        text_embed: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Roll semantic token state forward.

        Parameters
        ----------
        q_t         : [B, H', W'] long  — current frame tokens.
        a_lat       : [B, d_lam]        — latent action.
        text_prompt : optional text (used if text_embed not provided).
        text_embed  : [B, d_clip] or None — pre-computed CLIP embedding.

        Returns
        -------
        logits : [B, H'*W', K]  — next token distribution.
        z_sem  : [B, d_sem=256] — expert latent.
        """
        B = q_t.shape[0]
        device = q_t.device

        if text_embed is None:
            text_embed = self.get_batch_text_embeddings(
                [text_prompt] * B, device
            )  # [B, d_clip]

        return self.dyn_transformer(q_t, a_lat, text_embed)

    def compute_s_loss(
        self, batch: dict[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute total S-WM training loss.

        L_S = L_VQ + λ_dyn_S * L_dyn_S + λ_LAM * L_LAM

        Parameters
        ----------
        batch: dict with:
            "video_frames" : [B, T, 3, H, W]
            "text_prompt"  : List[str | None] or None

        Returns
        -------
        loss_total : scalar
        loss_dict  : per-component losses

        Section 4.6
        """
        frames = batch["video_frames"]          # [B, T, 3, H, W]
        B, T, C, H, W = frames.shape
        text_prompts = batch.get("text_prompt", [None] * B)
        device = frames.device

        # Tokenize all frames
        frames_flat = rearrange(frames, "b t c h w -> (b t) c h w")
        z_e = self.vqvae_encoder(frames_flat)    # [(B*T), d_vq, 14, 14]
        z_e_perm = rearrange(z_e, "bt d h w -> bt h w d")
        z_q_st, q_tokens_flat, vq_loss = self.vq(z_e_perm)  # z_q_st, indices: [(B*T), 14, 14, ...]
        q_tokens = q_tokens_flat.view(B, T, 14, 14)  # [B, T, 14, 14]

        # Reconstruction loss
        # Decode all frames for reconstruction
        z_q_for_decode = rearrange(z_q_st, "bt h w d -> bt d h w")
        recon_flat = self.vqvae_decoder(z_q_for_decode)  # [(B*T), 3, 224, 224]
        loss_recon = F.mse_loss(recon_flat, frames_flat)

        # LAM loss (on consecutive frame pairs)
        # Use frames [0..T-2] and [1..T-1]
        q_t = q_tokens[:, :-1].reshape(B * (T - 1), 14, 14)   # [B*(T-1), 14, 14]
        q_t1 = q_tokens[:, 1:].reshape(B * (T - 1), 14, 14)   # [B*(T-1), 14, 14]
        a_lat, a_lat_logit = self.lam(q_t, q_t1)
        # LAM target: quantized action class (use first argmax of logit for self-supervised)
        a_lat_target = a_lat_logit.argmax(dim=-1).detach()
        loss_lam = F.cross_entropy(a_lat_logit, a_lat_target)

        # Dynamics prediction loss (predict q_{t+1} given q_t, a_lat)
        text_embeds = self.get_batch_text_embeddings(
            text_prompts * (T - 1) if isinstance(text_prompts, list) else [None] * B * (T - 1),
            device
        )  # [B*(T-1), d_clip]
        # Reshape: use first B items' texts repeated
        text_embeds_rep = text_embeds[:B].unsqueeze(1).expand(-1, T - 1, -1).reshape(B * (T - 1), -1)

        logits, _ = self.dyn_transformer(q_t, a_lat.detach(), text_embed=text_embeds_rep)
        # Target: q_t1 flattened
        target_tokens = q_t1.view(B * (T - 1), -1)  # [B*(T-1), 196]
        loss_dyn = F.cross_entropy(
            logits.reshape(-1, self.K), target_tokens.reshape(-1)
        )

        total_vq = loss_recon + vq_loss
        loss_total = total_vq + self.lambda_dyn * loss_dyn + self.lambda_lam * loss_lam

        return loss_total, {
            "loss_vq": total_vq,
            "loss_dyn_s": loss_dyn,
            "loss_lam": loss_lam,
        }
