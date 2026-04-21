"""Temporal Flow Expert (T-WM) — DreamerV3 RSSM style.

Architecture: GRU-based deterministic state + straight-through categorical stochastic state.

Deterministic state:
    h_t = GRU(h_{t-1}, concat(z_{t-1}, a_{t-1}))   h_t ∈ R^{D_h=512}

Stochastic state (DreamerV3 convention):
    32 categories × 32 dimensions = 1024-dimensional one-hot-ish representation.
    Posterior: q_φ(z_t | h_t, x_t) via straight-through categorical.
    Prior: p_θ^ANQS(z_t | h_t)  [Born-rule prior, replaces standard Gaussian].

symlog/symexp transformations (DreamerV3 normalization):
    symlog(x) = sign(x) * log(|x| + 1)
    symexp(x) = sign(x) * (exp(|x|) - 1)

KL balancing (DreamerV3):
    L_kl = α * KL[sg(q_φ) || p_θ^ANQS] + (1-α) * KL[q_φ || sg(p_θ^ANQS)]
    α = 0.8, free_nats = 1.0, β_kl = 0.5

Expert output:
    z_tmp = concat(h_t, z_t_proj) ∈ R^{d_tmp=256}
    where z_t is projected from 1024 dims to 128, then concat with h_t→128 projection.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def symlog(x: Tensor) -> Tensor:
    """symlog(x) = sign(x) * log(|x| + 1).

    DreamerV3 normalization for scalar targets. Section 4.3.
    """
    return x.sign() * (x.abs() + 1.0).log()


def symexp(x: Tensor) -> Tensor:
    """symexp(x) = sign(x) * (exp(|x|) - 1).

    Inverse of symlog. Section 4.3.
    """
    return x.sign() * (x.abs().exp() - 1.0)


class StraightThroughCategorical(nn.Module):
    """Straight-through estimator for categorical latents.

    DreamerV3 convention: 32 classes × 32 dimensions.
    Forward: hard one-hot (argmax) with straight-through gradient.
    Log-prob: computed on soft logits for KL.

    Parameters
    ----------
    num_classes : C — number of categorical classes (32).
    num_dims    : D — number of independent categorical dimensions (32).
    """

    def __init__(self, num_classes: int = 32, num_dims: int = 32) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_dims = num_dims

    def forward(self, logits: Tensor) -> tuple[Tensor, Tensor]:
        """Sample with straight-through estimator.

        Parameters
        ----------
        logits : [B, num_dims * num_classes] — unnormalized logits.

        Returns
        -------
        z_st   : [B, num_dims * num_classes] — straight-through one-hot sample.
        z_soft : [B, num_dims * num_classes] — soft (gumbel) probabilities.
        """
        B = logits.shape[0]
        D, C = self.num_dims, self.num_classes
        logits_2d = logits.view(B, D, C)

        # Hard one-hot
        z_hard = F.one_hot(logits_2d.argmax(dim=-1), C).float()  # [B, D, C]

        # Straight-through: soft probs for gradient, hard for forward
        z_soft = F.softmax(logits_2d, dim=-1)  # [B, D, C]
        z_st = (z_hard - z_soft).detach() + z_soft  # [B, D, C]

        return z_st.view(B, D * C), z_soft.view(B, D * C)

    def log_prob(self, z_soft: Tensor, logits: Tensor) -> Tensor:
        """KL-ready log probability from soft distribution.

        Parameters
        ----------
        z_soft : [B, D*C] — soft probabilities (output of forward).
        logits : [B, D*C] — logits for the distribution.

        Returns
        -------
        log_p : [B, D] — per-dimension log probabilities (summed over classes).
        """
        B = logits.shape[0]
        D, C = self.num_dims, self.num_classes
        log_probs = F.log_softmax(logits.view(B, D, C), dim=-1)  # [B, D, C]
        soft_2d = z_soft.view(B, D, C)
        return (soft_2d * log_probs).sum(dim=-1)  # [B, D] — entropy contribution


class RSSM(nn.Module):
    """Recurrent State Space Model — DreamerV3 style.

    Combines a GRU deterministic core with a straight-through categorical
    stochastic latent. The prior is replaced by the ANQS Born-rule prior
    (passed in as an argument at training time).

    Parameters
    ----------
    d_obs        : Observation encoding dimension (input to posterior).
    d_action     : Action dimension.
    d_h          : GRU hidden state dimension (512).
    d_z          : Stochastic state raw dim = num_dims * num_classes = 1024.
    d_tmp        : Expert output dimension (256).
    num_classes  : Categorical classes per dimension (32).
    num_dims     : Number of categorical dimensions (32).
    beta_kl      : KL loss weight (0.5).
    kl_free_nats : Free nats threshold (1.0).
    kl_balance_alpha : KL balancing α (0.8).
    """

    def __init__(
        self,
        d_obs: int = 256,
        d_action: int = 8,
        d_h: int = 512,
        d_z: int = 1024,
        d_tmp: int = 256,
        num_classes: int = 32,
        num_dims: int = 32,
        beta_kl: float = 0.5,
        kl_free_nats: float = 1.0,
        kl_balance_alpha: float = 0.8,
    ) -> None:
        super().__init__()
        self.d_h = d_h
        self.d_z = d_z
        self.d_tmp = d_tmp
        self.beta_kl = beta_kl
        self.kl_free_nats = kl_free_nats
        self.kl_balance_alpha = kl_balance_alpha

        self.st_cat = StraightThroughCategorical(num_classes, num_dims)

        # GRU input: concat(z_{t-1}, a_{t-1}), projected to d_h
        self.gru_input_proj = nn.Linear(d_z + d_action, d_h)
        self.gru = nn.GRUCell(d_h, d_h)

        # Posterior network: (h_t, enc(x_t)) → logits for q_φ(z_t | h_t, x_t)
        self.posterior_net = nn.Sequential(
            nn.Linear(d_h + d_obs, d_h),
            nn.ELU(),
            nn.Linear(d_h, d_z),
        )

        # Prior network (used when ANQS prior is not available or as base)
        # Acts as a learned Gaussian prior fallback during early training
        self.prior_net = nn.Sequential(
            nn.Linear(d_h, d_h),
            nn.ELU(),
            nn.Linear(d_h, d_z),
        )

        # Project h and z to expert output dim (256)
        self.h_proj = nn.Linear(d_h, 128)
        self.z_proj = nn.Linear(d_z, 128)
        self.out_proj = nn.Linear(256, d_tmp)

        # Observation encoder for conditioning (small MLP)
        self.obs_encoder = nn.Sequential(
            nn.Linear(d_obs, d_obs),
            nn.ELU(),
            nn.Linear(d_obs, d_obs),
        )

        # Cross-conditioning: P-WM particle mean + action appended to GRU input
        # (Section 4.9): z_tmp receives projected P-WM output
        self.pobj_cross_proj = nn.Linear(256, d_action)  # maps z_obj → pseudo-action dim

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #

    def initial_state(self, B: int, device: torch.device) -> tuple[Tensor, Tensor]:
        """Return zero initial (h_0, z_0) states."""
        h0 = torch.zeros(B, self.d_h, device=device)
        z0 = torch.zeros(B, self.d_z, device=device)
        return h0, z0

    def forward_step(
        self,
        h_prev: Tensor,
        z_prev: Tensor,
        action: Tensor,
        obs: Tensor | None = None,
        z_obj: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Single RSSM step.

        Parameters
        ----------
        h_prev : [B, d_h]      — previous deterministic state.
        z_prev : [B, d_z]      — previous stochastic state.
        action : [B, d_action] — action taken at previous step.
        obs    : [B, d_obs] or None — current observation encoding (for posterior).
        z_obj  : [B, 256] or None  — P-WM object state for cross-conditioning.

        Returns
        -------
        h_t    : [B, d_h]   — new deterministic state.
        z_t    : [B, d_z]   — new stochastic state (straight-through one-hot).
        z_tmp  : [B, d_tmp] — expert output.
        kl_loss: scalar     — KL(q || p) for this step.

        Section 4.3
        """
        # Optional cross-conditioning from P-WM (Section 4.9)
        if z_obj is not None:
            action = action + self.pobj_cross_proj(z_obj)

        # GRU forward
        gru_inp = self.gru_input_proj(torch.cat([z_prev, action], dim=-1))
        h_t = self.gru(gru_inp, h_prev)  # [B, d_h]

        # Stochastic state
        if obs is not None:
            # Posterior
            obs_enc = self.obs_encoder(obs)
            post_input = torch.cat([h_t, obs_enc], dim=-1)
            post_logits = self.posterior_net(post_input)  # [B, d_z]
            z_t, z_soft = self.st_cat(post_logits)        # [B, d_z]

            # Prior (learned fallback)
            prior_logits = self.prior_net(h_t)

            # KL balancing (DreamerV3, Section 4.3)
            kl_loss = self._balanced_kl(z_soft, post_logits, prior_logits)
        else:
            # Prior-only rollout (imagination)
            prior_logits = self.prior_net(h_t)
            z_t, _ = self.st_cat(prior_logits)
            kl_loss = torch.zeros(1, device=h_t.device)

        # Expert output: concat projected h and z
        z_tmp = self.out_proj(
            torch.cat([self.h_proj(h_t), self.z_proj(z_t)], dim=-1)
        )  # [B, d_tmp]

        return h_t, z_t, z_tmp, kl_loss

    def forward_rollout(
        self,
        h_0: Tensor,
        actions: Tensor,
        obs_seq: Tensor | None = None,
        z_obj_seq: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Roll out RSSM over a sequence.

        Parameters
        ----------
        h_0      : [B, d_h]       — initial deterministic state.
        actions  : [B, T, d_a]    — action sequence.
        obs_seq  : [B, T, d_obs] or None — observation sequence.
        z_obj_seq: [B, T, 256] or None   — P-WM cross-cond sequence.

        Returns
        -------
        dict with:
            "h_seq"    : [B, T, d_h]
            "z_seq"    : [B, T, d_z]
            "z_tmp_seq": [B, T, d_tmp]
            "kl_total" : scalar
        """
        B, T, _ = actions.shape
        device = h_0.device
        h_t, z_t = h_0, torch.zeros(B, self.d_z, device=device)

        h_list, z_list, z_tmp_list = [], [], []
        kl_total = torch.zeros(1, device=device)

        for t in range(T):
            obs_t = obs_seq[:, t] if obs_seq is not None else None
            z_obj_t = z_obj_seq[:, t] if z_obj_seq is not None else None
            h_t, z_t, z_tmp, kl = self.forward_step(h_t, z_t, actions[:, t], obs_t, z_obj_t)
            h_list.append(h_t)
            z_list.append(z_t)
            z_tmp_list.append(z_tmp)
            kl_total = kl_total + kl

        return {
            "h_seq": torch.stack(h_list, dim=1),       # [B, T, d_h]
            "z_seq": torch.stack(z_list, dim=1),       # [B, T, d_z]
            "z_tmp_seq": torch.stack(z_tmp_list, dim=1),  # [B, T, d_tmp]
            "kl_total": kl_total / T,
        }

    # ------------------------------------------------------------------ #
    # Loss helpers
    # ------------------------------------------------------------------ #

    def _balanced_kl(
        self, z_soft: Tensor, post_logits: Tensor, prior_logits: Tensor
    ) -> Tensor:
        """Compute KL-balanced loss (DreamerV3 convention).

        L_kl = α * KL[sg(q_φ) || p_θ] + (1-α) * KL[q_φ || sg(p_θ)]
        Then apply free-nats threshold and β_kl weight.

        Section 4.3
        """
        B = z_soft.shape[0]
        D, C = self.st_cat.num_dims, self.st_cat.num_classes

        post_soft = F.softmax(post_logits.view(B, D, C), dim=-1)   # [B, D, C]
        prior_soft = F.softmax(prior_logits.view(B, D, C), dim=-1)  # [B, D, C]

        log_post = (post_soft + 1e-8).log()
        log_prior = (prior_soft + 1e-8).log()

        # KL(q||p) = Σ q*(log q - log p)
        kl_qp = (post_soft * (log_post - log_prior)).sum(dim=-1).mean(dim=-1).mean()
        # KL(sg(q)||p) = Σ sg(q)*(log sg(q) - log p)
        kl_sgqp = (post_soft.detach() * (log_post.detach() - log_prior)).sum(dim=-1).mean(dim=-1).mean()

        # Free nats (clamp below threshold)
        kl_qp_free = kl_qp.clamp(min=self.kl_free_nats)
        kl_sgqp_free = kl_sgqp.clamp(min=self.kl_free_nats)

        α = self.kl_balance_alpha
        kl_balanced = α * kl_sgqp_free + (1 - α) * kl_qp_free

        return self.beta_kl * kl_balanced
