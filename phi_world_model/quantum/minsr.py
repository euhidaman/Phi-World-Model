"""MinSR — Minimum Stochastic Reconfiguration optimizer for ANQS parameters.

Implements the geometry-aware parameter update described in Section 4.8.
Standard SGD ignores the curvature of the Born probability manifold.
MinSR corrects this via the Quantum Geometric Tensor (QGT = Fisher Information
Matrix for the Born distribution).

Update rule:
    θ_{t+1} = θ_t - η · (S_θ + λ_damp · I)^{-1} · ∇_θ L
    λ_damp = 1e-3  (prevents singularity of S_θ)

QGT estimation:
    S_θ^{ij} = E_{z~p_θ} [∂_i log p_θ(z) · ∂_j log p_θ(z)]

Implementation uses torch.linalg.solve instead of explicit matrix inversion.
All computations remain in float32; caller must handle bfloat16 casting.

This optimizer replaces AdamW ONLY for ANQS parameters.
All other model parameters use standard AdamW.
"""

from __future__ import annotations

from typing import List

import torch
from torch import Tensor


class MinSROptimizer:
    """Geometry-aware optimizer for ANQS parameters via Stochastic Reconfiguration.

    Parameters
    ----------
    anqs_params : List of parameter tensors belonging to ANQS modules.
    lr          : Learning rate η for ANQS parameters (default 1e-3).
    damping     : λ_damp — regularization added to diagonal of QGT (default 1e-3).

    Mathematical correspondence: Section 4.8
    """

    def __init__(
        self,
        anqs_params: List[Tensor],
        lr: float = 1e-3,
        damping: float = 1e-3,
    ) -> None:
        self.params = list(anqs_params)
        self.lr = lr
        self.damping = damping

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #

    def step(self, loss: Tensor, z_samples: Tensor, log_probs: Tensor) -> None:
        """Perform one MinSR parameter update.

        Parameters
        ----------
        loss      : Scalar training loss (already backward()-called upstream, or
                    we can backward here; we re-use existing grads).
        z_samples : [N, d_latent] — samples drawn from p_θ^ANQS used for QGT estimate.
        log_probs : [N] — corresponding log p_θ(z_n) for each sample.

        All inputs must be float32. The caller is responsible for ensuring this.
        Section 4.8: MinSR update rule.
        """
        # Gather flat gradient vector from existing .grad attributes
        grad_flat = self._flat_grads()
        if grad_flat is None:
            return  # No gradients — skip update

        # Estimate QGT from samples
        S = self.compute_qgt(z_samples, log_probs)  # [P, P]

        # Regularize: S_θ + λ_damp * I
        P = S.shape[0]
        S_reg = S + self.damping * torch.eye(P, device=S.device, dtype=S.dtype)

        # Solve: (S_reg) x = grad  →  x = S_reg^{-1} grad
        nat_grad = torch.linalg.solve(S_reg, grad_flat.unsqueeze(-1)).squeeze(-1)  # [P]

        # Apply natural gradient update
        self._apply_update(nat_grad)

    def compute_qgt(self, z_samples: Tensor, log_probs: Tensor) -> Tensor:
        """Estimate the Quantum Geometric Tensor (Fisher Information Matrix).

        S_θ^{ij} = E_{z~p_θ}[∂_i log p_θ(z) · ∂_j log p_θ(z)]

        Estimated over the provided samples:
            Ŝ = (1/N) Σ_n O_n^T O_n
        where O_n = ∂ log p_θ(z_n) / ∂θ (row vector).

        Parameters
        ----------
        z_samples : [N, d_latent] — samples from p_θ
        log_probs : [N]           — log p_θ(z_n) for each sample (must be differentiable)

        Returns
        -------
        S : [P, P] float32  — estimated QGT (P = total number of ANQS params)

        Section 4.8
        """
        N = z_samples.shape[0]
        device = z_samples.device

        # Accumulate outer products of per-sample gradients
        S = None
        for n in range(N):
            lp_n = log_probs[n]
            # Zero existing grads, then compute per-sample gradient
            for p in self.params:
                if p.grad is not None:
                    p.grad.zero_()

            lp_n.backward(retain_graph=(n < N - 1))
            O_n = self._flat_grads()
            if O_n is None:
                continue

            outer = torch.outer(O_n, O_n)  # [P, P]
            if S is None:
                S = outer
            else:
                S = S + outer

        if S is None:
            P = sum(p.numel() for p in self.params)
            return torch.eye(P, device=device, dtype=torch.float32)

        S = S / N
        return S.float()

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _flat_grads(self) -> Tensor | None:
        """Flatten all ANQS parameter gradients into a single vector."""
        grads = []
        for p in self.params:
            if p.grad is None:
                grads.append(torch.zeros_like(p).view(-1))
            else:
                grads.append(p.grad.float().view(-1))

        if all(g.abs().sum() == 0 for g in grads):
            return None

        return torch.cat(grads)

    def _apply_update(self, nat_grad: Tensor) -> None:
        """Write the scaled natural gradient back into parameter .data."""
        offset = 0
        for p in self.params:
            numel = p.numel()
            delta = nat_grad[offset: offset + numel].view_as(p).to(p.dtype)
            p.data.sub_(self.lr * delta)
            offset += numel

    def zero_grad(self) -> None:
        """Zero gradients of all ANQS parameters."""
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()
