"""MPPI (Model Predictive Path Integral) Planner.

Implements the planning loop from Section 4.11 exactly.

Algorithm:
    1. Sample N=512 action sequences {a_{0:H}^n} ~ π(z_world)
    2. Roll out via dynamics: z_{h+1}^n = F_dyn(z_h^n, a_h^n)
    3. Score: J_n = Σ_{h=0}^{H-1} γ^h * r̂(z_h^n, a_h^n) + γ^H * Q̂(z_H^n)
    4. Reweight: w_n = softmax(J_n / τ_mppi)
    5. Update mean: μ ← Σ_n w_n * a^n_0
    6. Repeat T_plan=6 iterations
    7. Execute a_0* = μ_final

Uncertainty-gated planning:
    If Born spread > threshold_unc=0.5:
        τ_mppi ×= 2.0 (softer distribution)
        H ← 3   (shorter horizon)

Section 4.11
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor

if TYPE_CHECKING:
    from phi_world_model.agent.told import TOLDAgent
    from phi_world_model.config import Config


class MPPIPlanner:
    """MPPI action planner using the world-level TOLD model.

    Parameters
    ----------
    config : Config dataclass with all MPPI hyperparameters.

    Section 4.11
    """

    def __init__(self, config: "Config") -> None:
        self.N = config.mppi_num_samples         # 512
        self.H = config.mppi_horizon             # 5
        self.gamma = config.mppi_gamma           # 0.99
        self.tau = config.mppi_tau               # 0.05
        self.T_plan = config.mppi_iterations     # 6
        self.d_action = config.d_action

        self.unc_threshold = config.mppi_unc_threshold   # 0.5
        self.tau_scale_unc = config.mppi_tau_scale_unc   # 2.0
        self.H_unc = config.mppi_horizon_unc             # 3

    @torch.no_grad()
    def plan(
        self,
        z_world_t: Tensor,
        told_model: "TOLDAgent",
        uncertainty: float = 0.0,
        mu_init: Tensor | None = None,
    ) -> tuple[Tensor, dict]:
        """Run MPPI to find the best action.

        Parameters
        ----------
        z_world_t  : [1, d_world] — current world state (B=1 for inference).
        told_model : TOLDAgent — provides dynamics, reward, value, policy.
        uncertainty: float — Born distribution spread (from ANQS variance).
        mu_init    : [1, d_action] or None — warm-start mean from previous step.

        Returns
        -------
        action : [1, d_action] — recommended first action.
        info   : dict with "action_std", "scores", "uncertainty_triggered".

        Section 4.11
        """
        device = z_world_t.device
        dtype = z_world_t.dtype

        # Uncertainty-gated adjustments (Section 4.11)
        tau = self.tau
        H = self.H
        uncertainty_triggered = False
        if uncertainty > self.unc_threshold:
            tau = tau * self.tau_scale_unc
            H = self.H_unc
            uncertainty_triggered = True

        # Discount factors: [H]
        discounts = torch.tensor(
            [self.gamma ** h for h in range(H)], device=device, dtype=dtype
        )

        # Initialize action mean from policy or warm-start
        if mu_init is not None:
            mu = mu_init.to(device).expand(1, self.d_action)
        else:
            mu, _ = told_model.forward_policy(z_world_t)  # [1, d_action]
        mu = mu.squeeze(0)  # [d_action]

        # Get initial std from policy
        _, sigma = told_model.forward_policy(z_world_t)
        sigma = sigma.squeeze(0)  # [d_action]

        # Expand world state for N samples: [N, d_world]
        z0 = z_world_t.expand(self.N, -1)  # [N, d_world]

        scores = None
        for _ in range(self.T_plan):
            # Sample N action sequences: [N, H, d_action]
            # Each trajectory sampled as perturbation around current mean
            eps = torch.randn(self.N, H, self.d_action, device=device, dtype=dtype)
            a_seqs = mu.unsqueeze(0).unsqueeze(0) + sigma.unsqueeze(0).unsqueeze(0) * eps
            # [N, H, d_action]

            # Rollout and score
            scores = self._score_trajectories(z0, a_seqs, told_model, discounts, H)  # [N]

            # MPPI reweighting: w = softmax(J / tau)
            w = F.softmax(scores / tau, dim=0)  # [N]

            # Update mean: μ ← Σ_n w_n * a_0^n
            # We update the distribution over all H steps
            weighted_a = (w.unsqueeze(-1).unsqueeze(-1) * a_seqs).sum(dim=0)  # [H, d_action]
            mu = weighted_a[0]   # [d_action] — take first action

        # Final action
        action = mu.unsqueeze(0)  # [1, d_action]

        return action, {
            "action_std": sigma.unsqueeze(0),
            "scores": scores,
            "uncertainty_triggered": uncertainty_triggered,
        }

    def _score_trajectories(
        self,
        z0: Tensor,
        a_seqs: Tensor,
        told: "TOLDAgent",
        discounts: Tensor,
        H: int,
    ) -> Tensor:
        """Score N action trajectories by their cumulative return.

        J_n = Σ_{h=0}^{H-1} γ^h * r̂(z_h^n, a_h^n) + γ^H * Q̂(z_H^n, â_H^n)

        Parameters
        ----------
        z0        : [N, d_world]    — initial world state (replicated).
        a_seqs    : [N, H, d_action] — action sequences.
        told      : TOLDAgent
        discounts : [H]              — γ^0, γ^1, ..., γ^{H-1}
        H         : planning horizon.

        Returns
        -------
        scores : [N] — total discounted return per trajectory.
        """
        N = z0.shape[0]
        device = z0.device
        dtype = z0.dtype

        z = z0.clone()
        J = torch.zeros(N, device=device, dtype=dtype)

        for h in range(H):
            a_h = a_seqs[:, h]                          # [N, d_action]
            r_h = told.forward_reward(z, a_h).squeeze(-1)  # [N]
            J = J + discounts[h] * r_h
            z = told.forward_dynamics(z, a_h)           # [N, d_world]

        # Terminal value estimate
        a_final = told.sample_action(z)                 # [N, d_action]
        v_final = told.forward_value(z, a_final).squeeze(-1)  # [N]
        gamma_H = self.gamma ** H
        J = J + gamma_H * v_final

        return J
