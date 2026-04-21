"""Action Planning Expert (A-WM) — TD-MPC2 TOLD style.

Architecture: encoder → latent dynamics → reward model → value model → policy.

Simplex normalization (TD-MPC2 convention):
    z = softmax(enc(x))   — latent lives on probability simplex

TOLD loss (Section 4.4):
    L_TOLD = (1/H) Σ_{h=0}^{H-1} [
        λ_r * ||r̂_h - r_h||^2
      + λ_v * ||Q̂_h - sg(r_h + γ * Q̂_target)||^2
      + λ_c * ||F_dyn(z_h, a_h) - sg(enc(x_{h+1}))||^2
    ]
    λ_r=1.0, λ_v=0.5, λ_c=1.0, H=5

EMA target network: ema_decay=0.995
Expert output: z_act ∈ R^{d_act=256}
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class TOLDEncoder(nn.Module):
    """2-layer MLP encoder with simplex normalization.

    z = softmax(enc(x))  — ensures latent lives on probability simplex.
    """

    def __init__(self, d_obs: int, d_act: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_obs, d_act),
            nn.LayerNorm(d_act),
            nn.ELU(),
            nn.Linear(d_act, d_act),
        )

    def forward(self, x: Tensor) -> Tensor:
        """x: [B, d_obs]  →  z: [B, d_act] (on probability simplex)"""
        return F.softmax(self.mlp(x), dim=-1)


class TOLDDynamics(nn.Module):
    """Latent dynamics model: F_dyn(z, a) → z'.

    2-layer MLP with LayerNorm. Section 4.4.
    """

    def __init__(self, d_act: int = 256, d_action: int = 8) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_act + d_action, d_act),
            nn.LayerNorm(d_act),
            nn.ELU(),
            nn.Linear(d_act, d_act),
            nn.LayerNorm(d_act),
        )

    def forward(self, z: Tensor, a: Tensor) -> Tensor:
        """z: [B, d_act], a: [B, d_action]  →  z': [B, d_act]"""
        return self.mlp(torch.cat([z, a], dim=-1))


class RewardModel(nn.Module):
    """Reward prediction: R(z, a) → r̂ ∈ R.

    2-layer MLP, scalar output. Section 4.4.
    """

    def __init__(self, d_act: int = 256, d_action: int = 8) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_act + d_action, 256),
            nn.ELU(),
            nn.Linear(256, 1),
        )

    def forward(self, z: Tensor, a: Tensor) -> Tensor:
        """z: [B, d_act], a: [B, d_action]  →  r̂: [B, 1]"""
        return self.mlp(torch.cat([z, a], dim=-1))


class ValueModel(nn.Module):
    """Q-value model: Q(z, a) → Q̂ ∈ R.

    2-layer MLP, scalar output. Section 4.4.
    """

    def __init__(self, d_act: int = 256, d_action: int = 8) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_act + d_action, 256),
            nn.ELU(),
            nn.Linear(256, 1),
        )

    def forward(self, z: Tensor, a: Tensor) -> Tensor:
        """z: [B, d_act], a: [B, d_action]  →  Q̂: [B, 1]"""
        return self.mlp(torch.cat([z, a], dim=-1))


class PolicyModel(nn.Module):
    """Diagonal Gaussian policy: π(z) → (μ, σ) for actions.

    Reparameterization trick sampling. Section 4.4.
    """

    def __init__(self, d_act: int = 256, d_action: int = 8) -> None:
        super().__init__()
        self.d_action = d_action
        self.mlp = nn.Sequential(
            nn.Linear(d_act, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
        )
        self.mu_head = nn.Linear(256, d_action)
        self.log_std_head = nn.Linear(256, d_action)

    def forward(self, z: Tensor) -> tuple[Tensor, Tensor]:
        """z: [B, d_act]  →  (mu: [B, d_a], std: [B, d_a])"""
        feat = self.mlp(z)
        mu = self.mu_head(feat)
        log_std = self.log_std_head(feat).clamp(-4, 4)
        return mu, log_std.exp()

    def sample(self, z: Tensor) -> Tensor:
        """Reparameterization-trick sample from policy."""
        mu, std = self.forward(z)
        eps = torch.randn_like(mu)
        return mu + std * eps


class ActionWorldModel(nn.Module):
    """A-WM: Action Planning Expert (TD-MPC2 TOLD style).

    Parameters
    ----------
    d_obs    : Observation/state input dimension.
    d_act    : Latent action space dimension (256).
    d_action : Actual action vector dimension (8 by default).
    H        : Planning horizon (5).
    gamma    : Discount factor (0.99, used in value target).
    ema_decay: EMA decay for target Q network (0.995).
    lambda_r, lambda_v, lambda_c: TOLD loss weights.

    Section 4.4
    """

    def __init__(
        self,
        d_obs: int = 256,
        d_act: int = 256,
        d_action: int = 8,
        H: int = 5,
        gamma: float = 0.99,
        ema_decay: float = 0.995,
        lambda_r: float = 1.0,
        lambda_v: float = 0.5,
        lambda_c: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_act = d_act
        self.d_action = d_action
        self.H = H
        self.gamma = gamma
        self.ema_decay = ema_decay
        self.lambda_r = lambda_r
        self.lambda_v = lambda_v
        self.lambda_c = lambda_c

        self.encoder = TOLDEncoder(d_obs, d_act)
        self.dynamics = TOLDDynamics(d_act, d_action)
        self.reward = RewardModel(d_act, d_action)
        self.value = ValueModel(d_act, d_action)
        self.policy = PolicyModel(d_act, d_action)

        # EMA target Q network (frozen copy, soft-updated)
        self.value_target = copy.deepcopy(self.value)
        for p in self.value_target.parameters():
            p.requires_grad_(False)

        # Cross-conditioning: receives concat(h_tmp, z_sem) before encoder projection
        # (Section 4.9): A-WM encoder sees temporal + semantic context
        self.cross_cond_proj = nn.Linear(256 + 256, d_obs)

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #

    def forward_encode(self, x: Tensor) -> Tensor:
        """Encode observation to latent.

        x : [B, d_obs]  →  z: [B, d_act] (simplex-normalized)
        """
        return self.encoder(x)

    def forward_dynamics(self, z: Tensor, a: Tensor) -> Tensor:
        """Single-step latent dynamics.

        z: [B, d_act], a: [B, d_action]  →  z': [B, d_act]
        """
        return self.dynamics(z, a)

    def forward_reward(self, z: Tensor, a: Tensor) -> Tensor:
        """Predict reward.

        z: [B, d_act], a: [B, d_action]  →  r̂: [B, 1]
        """
        return self.reward(z, a)

    def forward_value(self, z: Tensor, a: Tensor) -> Tensor:
        """Predict Q-value.

        z: [B, d_act], a: [B, d_action]  →  Q̂: [B, 1]
        """
        return self.value(z, a)

    def forward_value_target(self, z: Tensor, a: Tensor) -> Tensor:
        """Predict Q-value using EMA target network (for TD targets)."""
        with torch.no_grad():
            return self.value_target(z, a)

    def forward_policy(self, z: Tensor) -> tuple[Tensor, Tensor]:
        """Compute policy distribution.

        z: [B, d_act]  →  (action_mean: [B, d_a], action_std: [B, d_a])
        """
        return self.policy(z)

    @torch.no_grad()
    def update_target(self) -> None:
        """EMA update of target Q network.

        θ_target ← ema_decay * θ_target + (1 - ema_decay) * θ_online
        """
        tau = 1.0 - self.ema_decay
        for p_online, p_target in zip(self.value.parameters(), self.value_target.parameters()):
            p_target.data.lerp_(p_online.data, tau)

    def encode_with_cross_cond(self, h_tmp: Tensor, z_sem: Tensor) -> Tensor:
        """Encode with temporal + semantic cross-conditioning (Section 4.9).

        Parameters
        ----------
        h_tmp : [B, 256] — T-WM hidden state projection.
        z_sem : [B, 256] — S-WM semantic latent.

        Returns
        -------
        z: [B, d_act] — simplex-normalized latent.
        """
        x = self.cross_cond_proj(torch.cat([h_tmp, z_sem], dim=-1))
        return self.encoder(x)

    def compute_told_loss(
        self, batch: dict[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute TOLD training objective.

        L_TOLD = (1/H) Σ_{h=0}^{H-1} [
            λ_r * ||r̂_h - r_h||^2
          + λ_v * ||Q̂_h - sg(r_h + γ * Q̂_target)||^2
          + λ_c * ||F_dyn(z_h, a_h) - sg(enc(x_{h+1}))||^2
        ]

        Parameters
        ----------
        batch: dict with:
            "obs"     : [B, H+1, d_obs]  — observation sequence
            "actions" : [B, H, d_action] — action sequence
            "rewards" : [B, H]           — reward sequence

        Returns
        -------
        loss_total : scalar
        loss_dict  : per-component losses for logging

        Section 4.4
        """
        obs = batch["obs"]           # [B, H+1, d_obs]
        actions = batch["actions"]   # [B, H, d_action]
        rewards = batch["rewards"]   # [B, H]

        B, H, _ = actions.shape
        device = obs.device

        # Encode initial state
        z = self.encoder(obs[:, 0])  # [B, d_act]

        loss_r_total = torch.zeros(1, device=device)
        loss_v_total = torch.zeros(1, device=device)
        loss_c_total = torch.zeros(1, device=device)

        for h in range(H):
            a_h = actions[:, h]   # [B, d_action]
            r_h = rewards[:, h]   # [B]

            # Reward prediction
            r_hat = self.reward(z, a_h).squeeze(-1)   # [B]
            loss_r = F.mse_loss(r_hat, r_h)

            # Value prediction with TD target
            # Next state for target
            z_next = self.dynamics(z, a_h)
            a_next = self.policy.sample(z_next)
            q_target = self.value_target(z_next, a_next).squeeze(-1)
            td_target = (r_h + self.gamma * q_target).detach()
            q_hat = self.value(z, a_h).squeeze(-1)
            loss_v = F.mse_loss(q_hat, td_target)

            # Latent consistency: F_dyn(z_h, a_h) ≈ enc(x_{h+1})
            z_pred = self.dynamics(z, a_h)
            z_next_target = self.encoder(obs[:, h + 1]).detach()
            loss_c = F.mse_loss(z_pred, z_next_target)

            loss_r_total = loss_r_total + loss_r
            loss_v_total = loss_v_total + loss_v
            loss_c_total = loss_c_total + loss_c

            # Advance latent
            z = z_next.detach()

        loss_r_total = loss_r_total / H
        loss_v_total = loss_v_total / H
        loss_c_total = loss_c_total / H

        loss_total = (
            self.lambda_r * loss_r_total
            + self.lambda_v * loss_v_total
            + self.lambda_c * loss_c_total
        )

        return loss_total, {
            "loss_told_reward": loss_r_total,
            "loss_told_value": loss_v_total,
            "loss_told_consistency": loss_c_total,
        }
