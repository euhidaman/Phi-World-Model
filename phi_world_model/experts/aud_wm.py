"""Audio Context Expert (Aud-WM) — Conformer + masked audio prediction.

Architecture: Conformer encoder (6 blocks) + masked audio predictor (4-layer Transformer).

Conformer block = Conv1D(depth=256, stride=1) + MultiHeadSelfAttention(8 heads, d=256).
Input: mel spectrogram ∈ R^{B × T_a × 128}
Output: z_aud = mean_pool(h_aud) ∈ R^{B × d_aud=256}

Audio JEPA loss:
    L_aud_pred = (1/|M_a|) Σ_{i∈M_a} || sg(ẑ_aud^i) - z_aud^i ||_2^2

Audio-visual contrastive loss (aligns Aud-WM with V-WM):
    L_AV = -log [ exp(sim(z_aud_t, z_vis_t) / τ_AV) / Σ_k exp(sim(z_aud_t, z_vis_k) / τ_AV) ]
    sim(u, v) = u^T v / (||u|| * ||v||)
    τ_AV = 0.07

Total: L_AUD = L_aud_pred + λ_AV * L_AV    λ_AV = 0.1

Section 4.5
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class ConformerBlock(nn.Module):
    """Single Conformer block: pointwise Conv → depthwise Conv → MHA → FFN.

    Simplified variant matching the spec: Conv1D + MultiHeadSelfAttention.
    d_model = 256, kernel_size = 31 (standard for 16kHz audio).
    """

    def __init__(self, d_model: int = 256, num_heads: int = 8, kernel_size: int = 31) -> None:
        super().__init__()
        # Feed-forward module (first half)
        self.ff1 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model),
        )
        # Conv module
        padding = (kernel_size - 1) // 2
        self.conv_norm = nn.LayerNorm(d_model)
        self.pointwise1 = nn.Conv1d(d_model, d_model * 2, 1)  # gated linear unit
        self.depthwise = nn.Conv1d(d_model, d_model, kernel_size, padding=padding, groups=d_model)
        self.pointwise2 = nn.Conv1d(d_model, d_model, 1)
        self.conv_bn = nn.BatchNorm1d(d_model)

        # Multi-head self-attention module
        self.mha_norm = nn.LayerNorm(d_model)
        self.mha = nn.MultiheadAttention(d_model, num_heads, batch_first=True)

        # Feed-forward module (second half)
        self.ff2 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model),
        )

        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor) -> Tensor:
        """x: [B, T, d_model]  →  [B, T, d_model]"""
        # First FF (half scaling)
        x = x + 0.5 * self.ff1(x)

        # Conv module
        x_conv = self.conv_norm(x).transpose(1, 2)  # [B, d, T]
        # Gated linear unit
        gate = self.pointwise1(x_conv)               # [B, 2d, T]
        gate1, gate2 = gate.chunk(2, dim=1)
        x_conv = gate1 * F.silu(gate2)               # [B, d, T]
        x_conv = self.depthwise(x_conv)              # [B, d, T]
        x_conv = self.conv_bn(x_conv)
        x_conv = F.silu(x_conv)
        x_conv = self.pointwise2(x_conv)             # [B, d, T]
        x = x + x_conv.transpose(1, 2)

        # MHA
        normed = self.mha_norm(x)
        attn_out, _ = self.mha(normed, normed, normed, need_weights=False)
        x = x + attn_out

        # Second FF (half scaling)
        x = x + 0.5 * self.ff2(x)

        return self.final_norm(x)


class ConformerEncoder(nn.Module):
    """6-block Conformer encoder for mel spectrograms.

    Input: [B, T_a, 128 mel bins]
    Output: [B, T_a, 256]
    """

    def __init__(self, n_mels: int = 128, d_model: int = 256, depth: int = 6, num_heads: int = 8) -> None:
        super().__init__()
        # Input projection: 128 mel bins → d_model
        self.input_proj = nn.Sequential(
            nn.Linear(n_mels, d_model),
            nn.LayerNorm(d_model),
        )
        self.blocks = nn.ModuleList([ConformerBlock(d_model, num_heads) for _ in range(depth)])

    def forward(self, mel: Tensor) -> Tensor:
        """mel: [B, T_a, 128]  →  h_aud: [B, T_a, 256]"""
        x = self.input_proj(mel)
        for block in self.blocks:
            x = block(x)
        return x  # [B, T_a, 256]


class MaskedAudioPredictor(nn.Module):
    """4-layer Transformer for masked audio prediction.

    Predicts masked audio tokens from unmasked context.
    """

    def __init__(self, d_model: int = 256, depth: int = 4, num_heads: int = 8) -> None:
        super().__init__()
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_model * 4,
            batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h_ctx: Tensor, mask_indices: Tensor) -> Tensor:
        """Predict latents at masked positions.

        Parameters
        ----------
        h_ctx        : [B, N_vis, d_model] — unmasked audio latents.
        mask_indices : [B, N_mask] long    — masked time indices.

        Returns
        -------
        z_pred : [B, N_mask, d_model]
        """
        B, N_vis, D = h_ctx.shape
        N_mask = mask_indices.shape[1]
        mask_tokens = self.mask_token.expand(B, N_mask, -1)
        x = torch.cat([h_ctx, mask_tokens], dim=1)
        x = self.transformer(x)
        x = self.norm(x)
        return x[:, N_vis:]  # [B, N_mask, D]


class AudioWorldModel(nn.Module):
    """Aud-WM: Audio Context Expert World Model.

    Section 4.5
    """

    def __init__(
        self,
        n_mels: int = 128,
        d_aud: int = 256,
        conformer_depth: int = 6,
        conformer_heads: int = 8,
        predictor_depth: int = 4,
        tau_av: float = 0.07,
        lambda_av: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_aud = d_aud
        self.tau_av = tau_av
        self.lambda_av = lambda_av

        self.encoder = ConformerEncoder(n_mels, d_aud, conformer_depth, conformer_heads)
        self.predictor = MaskedAudioPredictor(d_aud, predictor_depth, conformer_heads)

        # Project pooled audio to match d_aud (already 256 → 256)
        self.pool_proj = nn.Sequential(
            nn.LayerNorm(d_aud),
            nn.Linear(d_aud, d_aud),
        )

        # Projection for AV contrastive loss (align aud and vis to shared space)
        self.av_proj_aud = nn.Sequential(nn.Linear(d_aud, d_aud), nn.ReLU(), nn.Linear(d_aud, d_aud))
        self.av_proj_vis = nn.Sequential(nn.Linear(256, d_aud), nn.ReLU(), nn.Linear(d_aud, d_aud))

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #

    def forward_encode(self, mel: Tensor) -> tuple[Tensor, Tensor]:
        """Encode mel spectrogram to audio latents.

        Parameters
        ----------
        mel : [B, T_a, 128]

        Returns
        -------
        h_aud       : [B, T_a, d_aud=256] — frame-level audio features.
        z_aud_pooled: [B, d_aud=256]      — mean-pooled expert output.

        Section 4.5
        """
        h_aud = self.encoder(mel)            # [B, T_a, 256]
        z_pooled = h_aud.mean(dim=1)         # [B, 256]
        z_aud_pooled = self.pool_proj(z_pooled)  # [B, 256]
        return h_aud, z_aud_pooled

    def forward_predict(self, h_aud: Tensor, mask_indices: Tensor) -> Tensor:
        """Predict masked audio latents (training only).

        Parameters
        ----------
        h_aud        : [B, T_a, d_aud]
        mask_indices : [B, N_mask] long

        Returns
        -------
        z_aud_pred : [B, N_mask, d_aud]
        """
        # Visible context: all timesteps not in mask_indices
        # For simplicity, pass all h_aud as context and rely on transformer
        # to learn masking; mask_indices indicate prediction targets.
        B, T_a, D = h_aud.shape
        N_mask = mask_indices.shape[1]

        # Build visibility mask
        all_idx = torch.arange(T_a, device=h_aud.device).unsqueeze(0).expand(B, -1)  # [B, T]
        mask_set = torch.zeros(B, T_a, dtype=torch.bool, device=h_aud.device)
        mask_set.scatter_(1, mask_indices, True)
        vis_mask = ~mask_set  # [B, T]

        # Gather visible tokens
        # Handle variable number of visible tokens by using the full sequence
        # with mask tokens replacing masked positions
        h_with_masks = h_aud.clone()
        mask_token = torch.zeros(1, 1, D, device=h_aud.device)
        h_with_masks[mask_set] = mask_token.squeeze()

        z_pred_full = self.predictor(h_with_masks, mask_indices)
        return z_pred_full

    def compute_audio_loss(
        self,
        z_pred: Tensor,
        z_target: Tensor,
        z_vis: Tensor,
        z_aud_pooled: Tensor,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute combined audio training loss.

        L_AUD = L_aud_pred + λ_AV * L_AV

        Parameters
        ----------
        z_pred      : [B, N_mask, d_aud] — predicted masked latents.
        z_target    : [B, N_mask, d_aud] — target latents (stop-grad applied).
        z_vis       : [B, d_vis=256]     — V-WM pooled features for AV contrastive.
        z_aud_pooled: [B, d_aud=256]     — pooled audio features for AV contrastive.
        mask        : [B, N_mask] bool or None.

        Returns
        -------
        loss_total : scalar
        loss_dict  : per-component losses

        Section 4.5
        """
        # Masked audio JEPA prediction loss
        z_target_sg = z_target.detach()
        diff = z_pred - z_target_sg
        loss_pred = diff.pow(2).mean(dim=-1)
        if mask is not None and mask.any():
            loss_pred = loss_pred[mask].mean()
        else:
            loss_pred = loss_pred.mean()

        # Audio-visual contrastive loss (InfoNCE)
        loss_av = self._av_contrastive(z_aud_pooled, z_vis)

        loss_total = loss_pred + self.lambda_av * loss_av

        return loss_total, {"loss_aud_pred": loss_pred, "loss_av": loss_av}

    def _av_contrastive(self, z_aud: Tensor, z_vis: Tensor) -> Tensor:
        """InfoNCE contrastive loss between audio and visual representations.

        L_AV = -log [ exp(sim(z_aud_t, z_vis_t) / τ) / Σ_k exp(sim(z_aud_t, z_vis_k) / τ) ]

        Parameters
        ----------
        z_aud : [B, d_aud] — pooled audio features.
        z_vis : [B, d_vis] — pooled visual features.

        Returns
        -------
        loss : scalar  — mean InfoNCE over batch.

        Section 4.5: τ_AV = 0.07
        """
        B = z_aud.shape[0]

        # Project to shared contrastive space
        aud_proj = F.normalize(self.av_proj_aud(z_aud), dim=-1)   # [B, d]
        vis_proj = F.normalize(self.av_proj_vis(z_vis), dim=-1)   # [B, d]

        # Cosine similarity matrix: [B, B]
        logits = torch.matmul(aud_proj, vis_proj.T) / self.tau_av  # [B, B]

        # Diagonal = positive pairs (same clip)
        labels = torch.arange(B, device=z_aud.device)
        loss_av = F.cross_entropy(logits, labels)

        return loss_av
