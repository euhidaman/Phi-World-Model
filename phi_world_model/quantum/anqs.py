"""Autoregressive Neural Quantum State (ANQS) — classical PyTorch NQS.

Implements the Born-rule prior described in Section 4.7 of the MOSAIC-WM spec.
No quantum hardware is used. All operations are standard PyTorch tensor ops.

Born rule:  P(z) = |ψ_θ(z)|² / Z
Autoregressive factorization (exact chain rule):
    p_θ^ANQS(z | h) = Π_{m=0}^{D-1} p_θ(z^m | z^{0..m-1}, h)
Each factor:
    p_θ(z^m | ...) = |ψ_θ(z^m | ...)|² / Z_m
    where Z_m normalizes over the k=8 bins of z^m.

ψ_θ is parameterized as an autoregressive Transformer that outputs complex
amplitude logits (real + imaginary parts). The squared modulus gives the
un-normalized probability:
    |ψ|² = real² + imag²
A softmax over the k=8 bin values yields the conditional probability.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class ANQSDistribution:
    """Lightweight wrapper holding the ANQS conditional log-probabilities.

    Returned by ANQS.forward() so callers can call .log_prob(), .sample(), etc.
    """

    def __init__(self, anqs_module: "ANQS", h_context: Tensor) -> None:
        self.anqs = anqs_module
        self.h_context = h_context  # [B, d_context]

    def log_prob(self, z: Tensor) -> Tensor:
        """Compute log p_θ^ANQS(z | h).  z: [B, D_latent]  →  [B]"""
        return self.anqs.log_prob(z, self.h_context)

    def sample(self, num_samples: int = 1) -> Tensor:
        """Draw samples via autoregressive sampling.  →  [B, num_samples, D_latent]"""
        return self.anqs.sample(self.h_context, num_samples)

    def variance(self, num_samples: int = 64) -> Tensor:
        """Estimate Born-distribution spread (uncertainty).  →  [B]"""
        return self.anqs.amplitude_variance(self.h_context, num_samples)


class _TransformerBlock(nn.Module):
    """Single causal Transformer block with pre-LayerNorm, used inside ANQS."""

    def __init__(self, d_model: int, num_heads: int, ffn_mult: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Linear(d_model * ffn_mult, d_model),
        )

    def forward(self, x: Tensor, attn_mask: Optional[Tensor] = None) -> Tensor:
        # x: [B, seq_len, d_model]
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, attn_mask=attn_mask, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class ANQS(nn.Module):
    """Neural Quantum State with autoregressive Transformer wavefunction.

    Parameters
    ----------
    d_latent   : Dimensionality of the continuous latent vector to model.
    d_context  : Dimensionality of the conditioning context h.
    num_bins   : k — number of discrete bins per latent dimension (default 8).
    transformer_depth : Number of Transformer layers (default 4).
    d_model    : Transformer hidden dimension (default 256).
    num_heads  : Number of attention heads (default 8).

    Mathematical correspondence: Section 4.7
    """

    def __init__(
        self,
        d_latent: int,
        d_context: int,
        num_bins: int = 8,
        transformer_depth: int = 4,
        d_model: int = 256,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        self.d_latent = d_latent
        self.d_context = d_context
        self.num_bins = num_bins
        self.d_model = d_model

        # Context projection: h → d_model
        self.context_proj = nn.Linear(d_context, d_model)

        # Token embedding: each (dim_index, bin_index) pair → d_model
        # We embed the current prefix z^{0..m-1} as learned bin embeddings
        # plus a positional encoding for the dimension index.
        self.bin_embed = nn.Embedding(num_bins + 1, d_model)  # +1 for BOS token
        self.pos_embed = nn.Embedding(d_latent + 1, d_model)  # +1 for context position

        self.blocks = nn.ModuleList([
            _TransformerBlock(d_model, num_heads) for _ in range(transformer_depth)
        ])
        self.norm_out = nn.LayerNorm(d_model)

        # Output heads: predict complex amplitude logits over num_bins values
        # Real and imaginary parts: each [d_model] → [num_bins]
        self.real_head = nn.Linear(d_model, num_bins)
        self.imag_head = nn.Linear(d_model, num_bins)

        # Learnable bin centers for quantizing/dequantizing continuous latents.
        # Initialized to uniform [-1, 1]; updated during training via buffer.
        self.register_buffer(
            "bin_centers",
            torch.linspace(-1.0, 1.0, num_bins).unsqueeze(0).expand(d_latent, -1).clone(),
        )  # [d_latent, num_bins]

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    # ------------------------------------------------------------------ #
    # Core helpers
    # ------------------------------------------------------------------ #

    def _quantize(self, z: Tensor) -> Tensor:
        """Quantize continuous latent z to bin indices.

        z: [B, d_latent]  →  bin_idx: [B, d_latent]  (long tensor, values in [0, k-1])

        Uses nearest-bin assignment over bin_centers.
        """
        # [B, d_latent, 1] vs [1, d_latent, num_bins]
        z_exp = z.unsqueeze(-1)  # [B, D, 1]
        centers = self.bin_centers.unsqueeze(0)  # [1, D, k]
        dist = (z_exp - centers).abs()  # [B, D, k]
        return dist.argmin(dim=-1)  # [B, D]

    def _causal_mask(self, seq_len: int, device: torch.device) -> Tensor:
        """Upper-triangular causal mask for autoregressive attention.

        Returns additive mask: 0 for attend, -inf for mask.
        Shape: [seq_len, seq_len]
        """
        mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=device), diagonal=1
        )
        return mask

    def _forward_transformer(self, h: Tensor, prefix_bins: Tensor) -> Tensor:
        """Run the autoregressive transformer for all positions at once.

        h          : [B, d_context]       — conditioning context
        prefix_bins: [B, D] long          — quantized latent prefix (full sequence)

        Returns logits_real, logits_imag each of shape [B, D, num_bins].
        These correspond to the predicted amplitudes at each position m,
        conditioned on positions 0..m-1 via causal masking.
        """
        B, D = prefix_bins.shape
        device = h.device

        # Context token at position 0
        ctx_token = self.context_proj(h.float()).unsqueeze(1)  # [B, 1, d_model]
        ctx_pos = self.pos_embed(torch.zeros(B, 1, dtype=torch.long, device=device))
        ctx_token = ctx_token + ctx_pos  # [B, 1, d_model]

        # Shift prefix right by 1 (BOS at position 0, then z^0..z^{D-2})
        # BOS bin index = num_bins (a special token)
        bos = torch.full((B, 1), self.num_bins, dtype=torch.long, device=device)
        shifted = torch.cat([bos, prefix_bins[:, :-1]], dim=1)  # [B, D]
        tok_embed = self.bin_embed(shifted)  # [B, D, d_model]
        pos_ids = torch.arange(1, D + 1, device=device).unsqueeze(0).expand(B, -1)
        tok_embed = tok_embed + self.pos_embed(pos_ids)  # [B, D, d_model]

        # Concatenate context token + sequence tokens → [B, D+1, d_model]
        x = torch.cat([ctx_token, tok_embed], dim=1)

        # Causal mask over D+1 positions
        causal = self._causal_mask(D + 1, device)

        for block in self.blocks:
            x = block(x, attn_mask=causal)
        x = self.norm_out(x)

        # Slice out the D token positions (skip the context token at position 0)
        x = x[:, 1:, :]  # [B, D, d_model]

        logits_real = self.real_head(x)  # [B, D, num_bins]
        logits_imag = self.imag_head(x)  # [B, D, num_bins]
        return logits_real, logits_imag

    def _log_probs_from_logits(
        self, logits_real: Tensor, logits_imag: Tensor
    ) -> Tensor:
        """Compute log-probabilities from amplitude logits.

        |ψ|² = real² + imag²  (un-normalized per-bin probability)
        p = softmax(|ψ|²)     over the num_bins axis

        Uses log-sum-exp for numerical stability:
            log p(bin k) = log(|ψ_k|²) - logsumexp_j(log(|ψ_j|²))

        Returns log_probs: [B, D, num_bins]
        """
        # Squared modulus in log-space for stability
        # log(r² + i²) = log(r²(1 + (i/r)²)) — but avoid division; use:
        # log(r² + i²) using torch.logaddexp on log(r²) and log(i²)
        eps = 1e-8
        log_real_sq = torch.log(logits_real.pow(2) + eps)  # [B, D, k]
        log_imag_sq = torch.log(logits_imag.pow(2) + eps)  # [B, D, k]
        log_amp_sq = torch.logaddexp(log_real_sq, log_imag_sq)  # [B, D, k]

        # log-softmax over bin axis = log p(bin | dim, prefix)
        log_probs = log_amp_sq - torch.logsumexp(log_amp_sq, dim=-1, keepdim=True)
        return log_probs  # [B, D, num_bins]

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #

    def forward(self, z_context_h: Tensor) -> ANQSDistribution:
        """Return a distribution object conditioned on context h.

        z_context_h: [B, d_context]  →  ANQSDistribution
        """
        return ANQSDistribution(self, z_context_h)

    @torch.no_grad()
    def sample(self, h: Tensor, num_samples: int = 1) -> Tensor:
        """Autoregressively sample z ~ p_θ^ANQS(· | h).

        h          : [B, d_context]
        num_samples: number of independent samples per batch item
        Returns    : [B, num_samples, d_latent]  (continuous values via bin_centers)

        Section 4.7: Autoregressive sampling via chain rule.
        """
        B = h.shape[0]
        device = h.device

        # Expand h for multiple samples: [B*num_samples, d_context]
        h_exp = h.unsqueeze(1).expand(-1, num_samples, -1).reshape(B * num_samples, -1)

        sampled_bins = torch.zeros(B * num_samples, self.d_latent, dtype=torch.long, device=device)

        for m in range(self.d_latent):
            # Use only prefix z^{0..m-1}
            prefix = sampled_bins[:, :self.d_latent]
            lr, li = self._forward_transformer(h_exp, prefix)
            log_p = self._log_probs_from_logits(lr, li)  # [B*S, D, k]
            log_p_m = log_p[:, m, :]  # [B*S, k]
            # Sample one bin for dimension m
            bin_m = torch.multinomial(log_p_m.exp().clamp(min=0), num_samples=1).squeeze(-1)
            sampled_bins[:, m] = bin_m

        # Convert bin indices to continuous values
        bins_flat = sampled_bins.reshape(B * num_samples, self.d_latent)
        z_samples = self.bin_centers[
            torch.arange(self.d_latent, device=device).unsqueeze(0),
            bins_flat,
        ]  # [B*S, d_latent]

        return z_samples.reshape(B, num_samples, self.d_latent)

    def log_prob(self, z: Tensor, h: Tensor) -> Tensor:
        """Compute log p_θ^ANQS(z | h) for given samples z.

        z: [B, d_latent]   — continuous latent samples
        h: [B, d_context]  — conditioning context
        Returns: [B]       — log-probability scalar per batch item

        Implementation note: quantize z to bins, then sum the log conditionals
        for each dimension (log-sum of chain rule factors).
        Numerical stability: log-sum-exp is used in _log_probs_from_logits.
        Section 4.7.
        """
        bin_idx = self._quantize(z)  # [B, D]
        lr, li = self._forward_transformer(h.float(), bin_idx)
        log_p = self._log_probs_from_logits(lr, li)  # [B, D, k]

        # Gather log p(z^m | z^{<m}, h) for each m
        # bin_idx: [B, D]  →  gather from [B, D, k]
        gathered = log_p.gather(dim=2, index=bin_idx.unsqueeze(-1)).squeeze(-1)  # [B, D]

        return gathered.sum(dim=1)  # [B] — sum of log conditionals

    def amplitude_variance(self, h: Tensor, num_samples: int = 64) -> Tensor:
        """Estimate Born-distribution spread as a scalar uncertainty measure.

        Computes variance of the sampled z values as a proxy for
        wavefunction spread (uncertainty in the latent prediction).

        h          : [B, d_context]
        num_samples: number of MC samples for estimation
        Returns    : [B] — per-batch-item variance (averaged over latent dims)

        Section 4.11: used for uncertainty-gated MPPI planning.
        """
        with torch.no_grad():
            z_samples = self.sample(h, num_samples)  # [B, S, D]
            # Variance over the sample dimension, then mean over latent dims
            var = z_samples.var(dim=1).mean(dim=-1)  # [B]
        return var

    def update_bin_centers(self, z_data: Tensor) -> None:
        """Update bin center positions based on observed data distribution.

        z_data: [N, d_latent]  — a batch of latent vectors from the encoder.

        Called periodically during Phase 1 training to ensure the quantization
        grid covers the empirical latent distribution (Section 4.7 discretization).
        """
        with torch.no_grad():
            for d in range(self.d_latent):
                vals = z_data[:, d]
                lo = vals.min().item()
                hi = vals.max().item()
                if hi - lo < 1e-6:
                    hi = lo + 1.0
                self.bin_centers[d] = torch.linspace(lo, hi, self.num_bins, device=z_data.device)
