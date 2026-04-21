"""TOLD agent head operating on world state z_world (d=1024).

Wraps the TOLD components from A-WM but operates on the full fusion world state
z_world ∈ R^{B × d_world=1024} instead of z_act ∈ R^{B × 256}.

Separate dynamics, reward, value, and policy heads for the world-level agent.
EMA target value network for stable TD learning.

Section 4.4 (world-level version), Section 6 agent/told.py spec.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class WorldDynamicsHead(nn.Module):
    """Latent world dynamics: F_world(z_world, a) → z_world'.

    2-layer MLP with LayerNorm, operating on d_world=1024.
    """

    def __init__(self, d_world: int = 1024, d_action: int = 8) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_world + d_action, d_world),
            nn.LayerNorm(d_world),
            nn.ELU(),
            nn.Linear(d_world, d_world),
            nn.LayerNorm(d_world),
        )

    def forward(self, z_world: Tensor, a: Tensor) -> Tensor:
        """z_world: [B, d_world], a: [B, d_action]  →  z_next: [B, d_world]"""
        return self.mlp(torch.cat([z_world, a], dim=-1))


class WorldRewardHead(nn.Module):
    """Reward prediction from world state: R_world(z_world, a) → r̂."""

    def __init__(self, d_world: int = 1024, d_action: int = 8) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_world + d_action, 512),
            nn.ELU(),
            nn.Linear(512, 1),
        )

    def forward(self, z_world: Tensor, a: Tensor) -> Tensor:
        """→ [B, 1]"""
        return self.mlp(torch.cat([z_world, a], dim=-1))


class WorldValueHead(nn.Module):
    """Q-value from world state: Q_world(z_world, a) → Q̂."""

    def __init__(self, d_world: int = 1024, d_action: int = 8) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_world + d_action, 512),
            nn.ELU(),
            nn.Linear(512, 1),
        )

    def forward(self, z_world: Tensor, a: Tensor) -> Tensor:
        """→ [B, 1]"""
        return self.mlp(torch.cat([z_world, a], dim=-1))


class WorldPolicyHead(nn.Module):
    """Diagonal Gaussian policy over world state: π(z_world) → (μ, σ)."""

    def __init__(self, d_world: int = 1024, d_action: int = 8) -> None:
        super().__init__()
        self.d_action = d_action
        self.mlp = nn.Sequential(
            nn.Linear(d_world, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
        )
        self.mu_head = nn.Linear(256, d_action)
        self.log_std_head = nn.Linear(256, d_action)

    def forward(self, z_world: Tensor) -> tuple[Tensor, Tensor]:
        """z_world: [B, d_world]  →  (mu: [B, d_a], std: [B, d_a])"""
        feat = self.mlp(z_world)
        mu = self.mu_head(feat)
        log_std = self.log_std_head(feat).clamp(-4, 4)
        return mu, log_std.exp()

    def sample(self, z_world: Tensor) -> Tensor:
        """Reparameterization sample from policy."""
        mu, std = self.forward(z_world)
        eps = torch.randn_like(mu)
        return mu + std * eps


class TOLDAgent(nn.Module):
    """World-level TOLD agent: dynamics, reward, value, policy on z_world.

    Parameters
    ----------
    d_world    : World state dimension (1024).
    d_action   : Action vector dimension (8 default).
    H          : Planning horizon (5).
    gamma      : Discount factor (0.99).
    ema_decay  : EMA decay for target value network (0.995).
    lambda_r, lambda_v, lambda_c : TOLD loss weights.

    Section 6: agent/told.py
    """

    def __init__(
        self,
        d_world: int = 1024,
        d_action: int = 8,
        H: int = 5,
        gamma: float = 0.99,
        ema_decay: float = 0.995,
        lambda_r: float = 1.0,
        lambda_v: float = 0.5,
        lambda_c: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_world = d_world
        self.d_action = d_action
        self.H = H
        self.gamma = gamma
        self.ema_decay = ema_decay
        self.lambda_r = lambda_r
        self.lambda_v = lambda_v
        self.lambda_c = lambda_c

        self.dynamics = WorldDynamicsHead(d_world, d_action)
        self.reward = WorldRewardHead(d_world, d_action)
        self.value = WorldValueHead(d_world, d_action)
        self.policy = WorldPolicyHead(d_world, d_action)

        # EMA target value network
        self.value_target = copy.deepcopy(self.value)
        for p in self.value_target.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #

    def forward_dynamics(self, z_world: Tensor, a: Tensor) -> Tensor:
        """Predict next world state.

        z_world: [B, d_world], a: [B, d_action]  →  z_next: [B, d_world]
        """
        return self.dynamics(z_world, a)

    def forward_reward(self, z_world: Tensor, a: Tensor) -> Tensor:
        """Predict reward. → [B, 1]"""
        return self.reward(z_world, a)

    def forward_value(self, z_world: Tensor, a: Tensor) -> Tensor:
        """Predict Q-value (online). → [B, 1]"""
        return self.value(z_world, a)

    def forward_value_target(self, z_world: Tensor, a: Tensor) -> Tensor:
        """Predict Q-value (EMA target). → [B, 1]"""
        with torch.no_grad():
            return self.value_target(z_world, a)

    def forward_policy(self, z_world: Tensor) -> tuple[Tensor, Tensor]:
        """Compute policy distribution. → (mu, std)"""
        return self.policy(z_world)

    def sample_action(self, z_world: Tensor) -> Tensor:
        """Sample action from policy via reparameterization."""
        return self.policy.sample(z_world)

    @torch.no_grad()
    def update_target(self) -> None:
        """EMA update of target Q network."""
        tau = 1.0 - self.ema_decay
        for p_online, p_target in zip(self.value.parameters(), self.value_target.parameters()):
            p_target.data.lerp_(p_online.data, tau)

    def compute_agent_loss(
        self,
        z_world_trajectory: Tensor,
        actions: Tensor,
        rewards: Tensor,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute world-level TOLD training loss.

        L_agent = (1/H) Σ_{h=0}^{H-1} [
            λ_r * ||r̂_h - r_h||^2
          + λ_v * ||Q̂_h - sg(r_h + γ * Q̂_target)||^2
          + λ_c * ||F_world(z_h, a_h) - sg(z_{h+1})||^2
        ]

        Parameters
        ----------
        z_world_trajectory : [B, H+1, d_world] — world state trajectory.
        actions            : [B, H, d_action]  — actions taken.
        rewards            : [B, H]            — observed rewards.

        Returns
        -------
        loss_total : scalar
        loss_dict  : per-component losses for logging.
        """
        B, H, _ = actions.shape
        device = actions.device

        loss_r_sum = torch.zeros(1, device=device)
        loss_v_sum = torch.zeros(1, device=device)
        loss_c_sum = torch.zeros(1, device=device)

        for h in range(H):
            z_h = z_world_trajectory[:, h]      # [B, d_world]
            a_h = actions[:, h]                 # [B, d_action]
            r_h = rewards[:, h]                 # [B]

            # Reward loss
            r_hat = self.reward(z_h, a_h).squeeze(-1)
            loss_r_sum = loss_r_sum + F.mse_loss(r_hat, r_h)

            # Value loss with TD target
            z_next = self.dynamics(z_h, a_h)
            a_next = self.policy.sample(z_next)
            q_tgt = self.value_target(z_next, a_next).squeeze(-1)
            td_target = (r_h + self.gamma * q_tgt).detach()
            q_hat = self.value(z_h, a_h).squeeze(-1)
            loss_v_sum = loss_v_sum + F.mse_loss(q_hat, td_target)

            # Consistency loss: F_world(z_h, a_h) ≈ z_{h+1}
            z_pred_next = self.dynamics(z_h, a_h)
            z_next_target = z_world_trajectory[:, h + 1].detach()
            loss_c_sum = loss_c_sum + F.mse_loss(z_pred_next, z_next_target)

        loss_r = loss_r_sum / H
        loss_v = loss_v_sum / H
        loss_c = loss_c_sum / H

        loss_total = self.lambda_r * loss_r + self.lambda_v * loss_v + self.lambda_c * loss_c

        return loss_total, {
            "loss_agent_reward": loss_r,
            "loss_agent_value": loss_v,
            "loss_agent_dynamics": loss_c,
        }
