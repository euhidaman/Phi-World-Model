"""Phase 1 training: expert pre-training on individual GPUs.

Each expert trains independently on its assigned GPU. No DDP in Phase 1.
GPU allocation:
    GPU 0: V-WM
    GPU 1: P-WM + T-WM (sequential)
    GPU 2: A-WM + Aud-WM (sequential)
    GPU 3: S-WM

Launch commands (Section 11):
    CUDA_VISIBLE_DEVICES=0 python -m phi_world_model.training.train_experts --expert V-WM &
    CUDA_VISIBLE_DEVICES=1 python -m phi_world_model.training.train_experts --expert P-WM,T-WM &
    CUDA_VISIBLE_DEVICES=2 python -m phi_world_model.training.train_experts --expert A-WM,Aud-WM &
    CUDA_VISIBLE_DEVICES=3 python -m phi_world_model.training.train_experts --expert S-WM &

Section 8, Section 9 (WandB), Section 12 (validation), Section 13 (discipline).
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Iterator

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from phi_world_model.config import Config
from phi_world_model.quantum.anqs import ANQS
from phi_world_model.quantum.minsr import MinSROptimizer


# ------------------------------------------------------------------ #
# WandB helpers
# ------------------------------------------------------------------ #

def _init_wandb(cfg: Config, phase: int, expert_name: str) -> None:
    try:
        import wandb
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        wandb.init(
            entity=cfg.wandb_entity,
            project=cfg.wandb_project,
            name=f"phase{phase}_{expert_name}_{timestamp}",
            config=asdict(cfg),
        )
    except ImportError:
        print("WARNING: wandb not installed. Logging to stdout only.")


def _wandb_log(metrics: dict, step: int) -> None:
    try:
        import wandb
        wandb.log(metrics, step=step)
    except Exception:
        pass


def _wandb_log_video(frames_np, fps: int = 8, step: int = 0) -> None:
    try:
        import wandb
        wandb.log({"predicted_video": wandb.Video(frames_np, fps=fps, format="mp4")}, step=step)
    except Exception:
        pass


# ------------------------------------------------------------------ #
# Checkpoint helpers
# ------------------------------------------------------------------ #

def save_checkpoint(
    ckpt_dir: str,
    expert_name: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    anqs: ANQS,
    minsr: MinSROptimizer,
    cfg: Config,
    epoch: int,
    step: int,
) -> None:
    """Save expert checkpoint (Section 13, checkpoint format spec)."""
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(ckpt_dir) / f"{expert_name}_epoch{epoch}_step{step}.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "anqs_state_dict": anqs.state_dict(),
            "minsr_lr": minsr.lr,
            "config": asdict(cfg),
            "epoch": epoch,
            "step": step,
        },
        ckpt_path,
    )
    print(f"  Checkpoint saved: {ckpt_path}")


def load_checkpoint(ckpt_path: str, model: nn.Module, anqs: ANQS) -> dict:
    """Load checkpoint and restore model + ANQS weights."""
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        anqs.load_state_dict(ckpt["anqs_state_dict"])
        print(f"  Loaded checkpoint: {ckpt_path}")
        return ckpt
    except Exception as e:
        raise RuntimeError(
            f"Failed to load checkpoint from {ckpt_path}: {e}. "
            "Expected format: {model_state_dict, optimizer_state_dict, anqs_state_dict, ...}"
        ) from e


# ------------------------------------------------------------------ #
# Per-expert training loops
# ------------------------------------------------------------------ #

def train_v_wm(cfg: Config, device: torch.device, ckpt_dir: str) -> None:
    """Train V-WM (ViT-L + V-JEPA) on GPU 0.

    Uses: nuScenes, EPIC-KITCHENS, Ego4D.
    Section 4.1, Section 8 GPU 0.
    """
    from phi_world_model.experts.v_wm import VisualWorldModel
    from phi_world_model.data.datasets import build_multi_dataset
    from phi_world_model.config import Config

    _init_wandb(cfg, phase=1, expert_name="V-WM")

    model = VisualWorldModel(
        d_vis_patch=cfg.d_vis_patch,
        d_vis_pooled=cfg.d_vis,
        pretrained=cfg.vit_pretrained,
        jepa_depth=cfg.jepa_predictor_depth,
        jepa_heads=cfg.jepa_predictor_heads,
        mask_ratio=cfg.jepa_mask_ratio,
    ).to(device)

    # Compile V-WM encoder for performance (Section 8)
    try:
        model.encoder = torch.compile(model.encoder, mode="reduce-overhead")
    except Exception:
        pass

    # Per-expert ANQS prior
    anqs = ANQS(cfg.d_vis, cfg.d_vis, cfg.anqs_num_bins, cfg.anqs_depth, cfg.anqs_d_model).to(device)
    minsr = MinSROptimizer(list(anqs.parameters()), lr=cfg.lr_anqs, damping=cfg.minsr_damping)

    # AdamW for all non-ANQS parameters
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr_phase1, weight_decay=cfg.weight_decay
    )
    scaler = torch.cuda.amp.GradScaler()

    try:
        dataset = build_multi_dataset(cfg, T=cfg.T)
    except RuntimeError as e:
        print(f"WARNING: {e}. Using synthetic data for testing.")
        dataset = _make_synthetic_dataset(cfg, size=1000)

    loader = DataLoader(
        dataset, batch_size=cfg.bs_phase1, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
        persistent_workers=cfg.persistent_workers,
    )

    global_step = 0
    for epoch in range(100):
        pbar = tqdm(loader, desc=f"V-WM epoch {epoch}")
        for batch in pbar:
            frames = batch["video_frames"].to(device, non_blocking=True)  # [B, T, 3, H, W]

            # Forward + JEPA loss
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                z_patches, z_pooled = model.forward_encode(frames)

                # Create masks for JEPA prediction
                B, T, P, D = z_patches.shape
                vis_idx, mask_idx = model.make_random_mask(B, T, P, device)

                # Flatten T×P patches for predictor
                z_flat = z_patches.reshape(B, T * P, D)
                vis_idx_flat = vis_idx
                mask_idx_flat = mask_idx

                # Gather visible patches
                z_vis_ctx = torch.gather(
                    z_flat, 1,
                    vis_idx_flat.unsqueeze(-1).expand(-1, -1, D)
                )
                z_target = torch.gather(
                    z_flat, 1,
                    mask_idx_flat.unsqueeze(-1).expand(-1, -1, D)
                )

                # Predictor
                z_pred = model.forward_predict(z_vis_ctx, mask_idx_flat)

                # JEPA loss
                mask_bool = torch.ones(B, mask_idx_flat.shape[1], dtype=torch.bool, device=device)
                loss_jepa = model.compute_jepa_loss(z_pred, z_target, mask_bool)

                # ANQS KL: D_KL(q_φ || p_θ^ANQS)
                # Sample from ANQS prior and compute KL
                anqs_dist = anqs.forward(z_pooled.float())
                log_p_anqs = anqs_dist.log_prob(z_pooled.float())
                # Simple Gaussian q_φ approximation (unit variance around z_pooled)
                log_q = -0.5 * z_pooled.float().pow(2).sum(-1)  # N(0,I) approx
                loss_anqs = (log_q - log_p_anqs).mean().clamp(min=0)

                loss_total = loss_jepa + cfg.beta_dyn * loss_anqs

            # Backward
            optimizer.zero_grad()
            scaler.scale(loss_total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()

            # MinSR step for ANQS (float32)
            _minsr_step(anqs, minsr, z_pooled.float().detach(), cfg)

            global_step += 1
            pbar.set_postfix(loss=f"{loss_total.item():.4f}")

            # Logging
            if global_step % cfg.wandb_log_interval == 0:
                grad_norm = _compute_grad_norm(model)
                mem_mb = torch.cuda.max_memory_allocated(device) / 1e6
                anqs_ent = _anqs_entropy(anqs, z_pooled.float().detach(), cfg)
                metrics = {
                    "loss_total": loss_total.item(),
                    "loss_jepa": loss_jepa.item(),
                    "loss_anqs": loss_anqs.item(),
                    "grad_norm": grad_norm,
                    "gpu_memory_mb": mem_mb,
                    "lr": optimizer.param_groups[0]["lr"],
                    "anqs_entropy": anqs_ent,
                }
                _wandb_log(metrics, global_step)
                print(
                    f"[V-WM step {global_step}] "
                    f"loss={loss_total.item():.4f} | jepa={loss_jepa.item():.4f} | "
                    f"mem={mem_mb:.0f}MB"
                )

            # Checkpoint
            if global_step % cfg.ckpt_interval_phase1 == 0:
                save_checkpoint(
                    ckpt_dir, "v_wm", model, optimizer, anqs, minsr, cfg, epoch, global_step
                )

            # Video prediction logging
            if global_step % cfg.wandb_video_interval == 0:
                _log_video_prediction(z_pooled, global_step)


def train_p_wm(cfg: Config, device: torch.device, ckpt_dir: str) -> None:
    """Train P-WM (particle object expert).

    Uses: ScanNet, BridgeData V2, RoboNet.
    Section 4.2, Section 8 GPU 1.
    """
    from phi_world_model.experts.p_wm import ParticleWorldModel
    from phi_world_model.data.datasets import build_multi_dataset

    _init_wandb(cfg, phase=1, expert_name="P-WM")

    model = ParticleWorldModel(
        M=cfg.num_particles,
        d_particle=cfg.d_particle,
        d_bg=cfg.d_bg,
        d_obj=cfg.d_obj,
        beta_static=cfg.beta_static,
        beta_dynamic=cfg.beta_dynamic,
    ).to(device)

    anqs = ANQS(cfg.d_obj, cfg.d_obj, cfg.anqs_num_bins, cfg.anqs_depth, cfg.anqs_d_model).to(device)
    minsr = MinSROptimizer(list(anqs.parameters()), lr=cfg.lr_anqs, damping=cfg.minsr_damping)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr_phase1, weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler()

    try:
        dataset = build_multi_dataset(cfg, T=cfg.T)
    except RuntimeError:
        dataset = _make_synthetic_dataset(cfg, size=1000)

    loader = DataLoader(
        dataset, batch_size=cfg.bs_phase1, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
        persistent_workers=cfg.persistent_workers,
    )

    global_step = 0
    for epoch in range(100):
        pbar = tqdm(loader, desc=f"P-WM epoch {epoch}")
        for batch in pbar:
            frames = batch["video_frames"].to(device, non_blocking=True)

            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                particles = model.forward_encode(frames.float())
                loss_lpwm = model.compute_lpwm_loss(particles, frames.float())

                z_obj = particles["z_obj"]
                anqs_dist = anqs.forward(z_obj.float())
                log_p_anqs = anqs_dist.log_prob(z_obj.float())
                log_q = -0.5 * z_obj.float().pow(2).sum(-1)
                loss_anqs = (log_q - log_p_anqs).mean().clamp(min=0)

                loss_total = loss_lpwm + cfg.beta_dyn * loss_anqs

            optimizer.zero_grad()
            scaler.scale(loss_total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()

            _minsr_step(anqs, minsr, z_obj.float().detach(), cfg)

            global_step += 1
            pbar.set_postfix(loss=f"{loss_total.item():.4f}")

            if global_step % cfg.wandb_log_interval == 0:
                _wandb_log({"loss_total": loss_total.item(), "loss_lpwm": loss_lpwm.item()}, global_step)

            if global_step % cfg.ckpt_interval_phase1 == 0:
                save_checkpoint(ckpt_dir, "p_wm", model, optimizer, anqs, minsr, cfg, epoch, global_step)


def train_t_wm(cfg: Config, device: torch.device, ckpt_dir: str) -> None:
    """Train T-WM (RSSM temporal expert).

    Uses: nuScenes, Ego4D, Argoverse2, Waymo.
    Section 4.3, Section 8 GPU 1.
    """
    from phi_world_model.experts.t_wm import RSSM
    from phi_world_model.data.datasets import build_multi_dataset

    _init_wandb(cfg, phase=1, expert_name="T-WM")

    model = RSSM(
        d_obs=cfg.d_vis,
        d_action=cfg.d_action,
        d_h=cfg.d_h,
        d_z=cfg.d_z,
        d_tmp=cfg.d_tmp,
        num_classes=cfg.rssm_cat_classes,
        num_dims=cfg.rssm_cat_dims,
        beta_kl=cfg.beta_kl,
        kl_free_nats=cfg.kl_free_nats,
        kl_balance_alpha=cfg.kl_balance_alpha,
    ).to(device)

    anqs = ANQS(cfg.d_tmp, cfg.d_tmp, cfg.anqs_num_bins, cfg.anqs_depth, cfg.anqs_d_model).to(device)
    minsr = MinSROptimizer(list(anqs.parameters()), lr=cfg.lr_anqs, damping=cfg.minsr_damping)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr_phase1, weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler()

    try:
        dataset = build_multi_dataset(cfg, T=cfg.T)
    except RuntimeError:
        dataset = _make_synthetic_dataset(cfg, size=1000)

    loader = DataLoader(
        dataset, batch_size=cfg.bs_phase1, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
        persistent_workers=cfg.persistent_workers,
    )

    global_step = 0
    for epoch in range(100):
        pbar = tqdm(loader, desc=f"T-WM epoch {epoch}")
        for batch in pbar:
            frames = batch["video_frames"].to(device, non_blocking=True)
            B, T = frames.shape[:2]
            actions = batch.get("actions")
            if actions is None:
                actions = torch.zeros(B, T, cfg.d_action, device=device)
            else:
                actions = actions.to(device)

            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                # Use frame mean as obs proxy
                obs_proxy = frames.float().mean(dim=[2, 3, 4]).unsqueeze(-1).expand(-1, -1, cfg.d_vis)
                h0, _ = model.initial_state(B, device)
                rssm_out = model.forward_rollout(h0, actions.float(), obs_seq=obs_proxy)
                kl_loss = rssm_out["kl_total"]
                z_tmp = rssm_out["z_tmp_seq"][:, -1]

                anqs_dist = anqs.forward(z_tmp.float())
                log_p_anqs = anqs_dist.log_prob(z_tmp.float())
                log_q = -0.5 * z_tmp.float().pow(2).sum(-1)
                loss_anqs = (log_q - log_p_anqs).mean().clamp(min=0)
                loss_total = kl_loss + cfg.beta_dyn * loss_anqs

            optimizer.zero_grad()
            scaler.scale(loss_total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            _minsr_step(anqs, minsr, z_tmp.float().detach(), cfg)

            global_step += 1
            if global_step % cfg.wandb_log_interval == 0:
                _wandb_log({"loss_total": loss_total.item(), "loss_kl": kl_loss.item()}, global_step)
            if global_step % cfg.ckpt_interval_phase1 == 0:
                save_checkpoint(ckpt_dir, "t_wm", model, optimizer, anqs, minsr, cfg, epoch, global_step)


def train_a_wm(cfg: Config, device: torch.device, ckpt_dir: str) -> None:
    """Train A-WM (TOLD action planning expert).

    Uses: BridgeData V2, RoboNet, RoboSet, DMControl.
    Section 4.4, Section 8 GPU 2.
    """
    from phi_world_model.experts.a_wm import ActionWorldModel
    from phi_world_model.data.datasets import build_multi_dataset

    _init_wandb(cfg, phase=1, expert_name="A-WM")

    model = ActionWorldModel(
        d_obs=cfg.d_vis,
        d_act=cfg.d_act,
        d_action=cfg.d_action,
        H=cfg.told_horizon,
        ema_decay=cfg.told_ema_decay,
        lambda_r=cfg.told_lambda_r,
        lambda_v=cfg.told_lambda_v,
        lambda_c=cfg.told_lambda_c,
    ).to(device)

    # Compile TOLD encoder (Section 8)
    try:
        model = torch.compile(model, mode="reduce-overhead")
    except Exception:
        pass

    anqs = ANQS(cfg.d_act, cfg.d_act, cfg.anqs_num_bins, cfg.anqs_depth, cfg.anqs_d_model).to(device)
    minsr = MinSROptimizer(list(anqs.parameters()), lr=cfg.lr_anqs, damping=cfg.minsr_damping)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr_phase1, weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler()

    try:
        dataset = build_multi_dataset(cfg, T=cfg.told_horizon + 1)
    except RuntimeError:
        dataset = _make_synthetic_dataset(cfg, size=1000)

    loader = DataLoader(
        dataset, batch_size=cfg.bs_phase1, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
        persistent_workers=cfg.persistent_workers,
    )

    global_step = 0
    for epoch in range(100):
        pbar = tqdm(loader, desc=f"A-WM epoch {epoch}")
        for batch in pbar:
            frames = batch["video_frames"].to(device, non_blocking=True)
            B = frames.shape[0]
            T_actual = frames.shape[1]
            H = min(cfg.told_horizon, T_actual - 1)

            obs = frames.float().reshape(B, T_actual, -1)[:, :H+1, :cfg.d_vis]
            actions_gt = batch.get("actions")
            if actions_gt is None:
                actions_gt = torch.zeros(B, H, cfg.d_action, device=device)
            else:
                actions_gt = actions_gt.to(device)[:, :H]

            rewards = torch.zeros(B, H, device=device)

            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                told_batch = {"obs": obs, "actions": actions_gt, "rewards": rewards}
                loss_told, told_losses = model.compute_told_loss(told_batch)

                z_act = model.forward_encode(obs[:, 0])
                anqs_dist = anqs.forward(z_act.float())
                log_p_anqs = anqs_dist.log_prob(z_act.float())
                log_q = -0.5 * z_act.float().pow(2).sum(-1)
                loss_anqs = (log_q - log_p_anqs).mean().clamp(min=0)
                loss_total = loss_told + cfg.beta_dyn * loss_anqs

            optimizer.zero_grad()
            scaler.scale(loss_total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            model.update_target()
            _minsr_step(anqs, minsr, z_act.float().detach(), cfg)

            global_step += 1
            if global_step % cfg.wandb_log_interval == 0:
                _wandb_log({**told_losses, "loss_total": loss_total.item()}, global_step)
            if global_step % cfg.ckpt_interval_phase1 == 0:
                save_checkpoint(ckpt_dir, "a_wm", model, optimizer, anqs, minsr, cfg, epoch, global_step)


def train_aud_wm(cfg: Config, device: torch.device, ckpt_dir: str) -> None:
    """Train Aud-WM (Conformer audio expert).

    Uses: EPIC-KITCHENS, Ego4D, AudioSet.
    Section 4.5, Section 8 GPU 2.
    """
    from phi_world_model.experts.aud_wm import AudioWorldModel
    from phi_world_model.data.datasets import build_multi_dataset

    _init_wandb(cfg, phase=1, expert_name="Aud-WM")

    model = AudioWorldModel(
        n_mels=cfg.n_mels,
        d_aud=cfg.d_aud,
        conformer_depth=cfg.conformer_depth,
        conformer_heads=cfg.conformer_heads,
        predictor_depth=cfg.aud_predictor_depth,
        tau_av=cfg.tau_av,
        lambda_av=cfg.lambda_av,
    ).to(device)

    anqs = ANQS(cfg.d_aud, cfg.d_aud, cfg.anqs_num_bins, cfg.anqs_depth, cfg.anqs_d_model).to(device)
    minsr = MinSROptimizer(list(anqs.parameters()), lr=cfg.lr_anqs, damping=cfg.minsr_damping)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr_phase1, weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler()

    try:
        dataset = build_multi_dataset(cfg, T=cfg.T)
    except RuntimeError:
        dataset = _make_synthetic_dataset(cfg, size=1000)

    loader = DataLoader(
        dataset, batch_size=cfg.bs_phase1, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
        persistent_workers=cfg.persistent_workers,
    )

    global_step = 0
    for epoch in range(100):
        pbar = tqdm(loader, desc=f"Aud-WM epoch {epoch}")
        for batch in pbar:
            audio = batch.get("audio")
            frames = batch["video_frames"].to(device, non_blocking=True)
            if audio is None:
                audio = torch.zeros(frames.shape[0], 128, cfg.n_mels, device=device)
            else:
                audio = audio.to(device)

            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                h_aud, z_aud = model.forward_encode(audio.float())
                B, T_a, D = h_aud.shape
                # Random masking
                N_mask = max(1, T_a // 4)
                mask_idx = torch.randint(0, T_a, (B, N_mask), device=device)
                z_pred = model.forward_predict(h_aud, mask_idx)
                # Gather targets
                z_target = h_aud.gather(
                    1, mask_idx.unsqueeze(-1).expand(-1, -1, D)
                )

                # Visual features for AV loss (use frame mean as proxy)
                z_vis_proxy = frames.float().mean(dim=[1, 2, 3, 4]).unsqueeze(-1).expand(-1, 256)

                loss_aud, aud_losses = model.compute_audio_loss(
                    z_pred, z_target, z_vis_proxy, z_aud
                )

                anqs_dist = anqs.forward(z_aud.float())
                log_p_anqs = anqs_dist.log_prob(z_aud.float())
                log_q = -0.5 * z_aud.float().pow(2).sum(-1)
                loss_anqs = (log_q - log_p_anqs).mean().clamp(min=0)
                loss_total = loss_aud + cfg.beta_dyn * loss_anqs

            optimizer.zero_grad()
            scaler.scale(loss_total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            _minsr_step(anqs, minsr, z_aud.float().detach(), cfg)

            global_step += 1
            if global_step % cfg.wandb_log_interval == 0:
                _wandb_log({**aud_losses, "loss_total": loss_total.item()}, global_step)
            if global_step % cfg.ckpt_interval_phase1 == 0:
                save_checkpoint(ckpt_dir, "aud_wm", model, optimizer, anqs, minsr, cfg, epoch, global_step)


def train_s_wm(cfg: Config, device: torch.device, ckpt_dir: str) -> None:
    """Train S-WM (VQ-VAE + CLIP semantic expert).

    Uses: Ego4D, HoloAssist, Toyota Smarthome.
    Section 4.6, Section 8 GPU 3.
    """
    from phi_world_model.experts.s_wm import SemanticWorldModel
    from phi_world_model.data.datasets import build_multi_dataset

    _init_wandb(cfg, phase=1, expert_name="S-WM")

    model = SemanticWorldModel(
        K=cfg.vqvae_codebook_size,
        d_vq=cfg.vqvae_codebook_dim,
        d_lam=cfg.lam_d_model,
        d_sem=cfg.d_sem,
        d_dyn=cfg.dyn_transformer_d_model,
        dyn_depth=cfg.dyn_transformer_depth,
        dyn_heads=cfg.dyn_transformer_heads,
        lam_depth=cfg.lam_depth,
        beta_commit=cfg.beta_commit,
        lambda_dyn=cfg.lambda_dyn_s,
        lambda_lam=cfg.lambda_lam,
    ).to(device)

    anqs = ANQS(cfg.d_sem, cfg.d_sem, cfg.anqs_num_bins, cfg.anqs_depth, cfg.anqs_d_model).to(device)
    minsr = MinSROptimizer(list(anqs.parameters()), lr=cfg.lr_anqs, damping=cfg.minsr_damping)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr_phase1, weight_decay=cfg.weight_decay
    )
    scaler = torch.cuda.amp.GradScaler()

    try:
        dataset = build_multi_dataset(cfg, T=cfg.T)
    except RuntimeError:
        dataset = _make_synthetic_dataset(cfg, size=1000)

    loader = DataLoader(
        dataset, batch_size=cfg.bs_phase1 // 2, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
        persistent_workers=cfg.persistent_workers,
    )

    global_step = 0
    for epoch in range(100):
        pbar = tqdm(loader, desc=f"S-WM epoch {epoch}")
        for batch in pbar:
            frames = batch["video_frames"].to(device, non_blocking=True)
            text_prompts = batch.get("text_prompt", [None] * frames.shape[0])

            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                s_batch = {"video_frames": frames.float(), "text_prompt": text_prompts}
                loss_s, s_losses = model.compute_s_loss(s_batch)

                # ANQS: get sem latent
                q_tokens, _, _ = model.forward_tokenize(frames[:, 0].float())
                a_null = torch.zeros(frames.shape[0], cfg.lam_d_model, device=device)
                text_e = model.get_batch_text_embeddings(text_prompts, device)
                _, z_sem = model.forward_dynamics(q_tokens, a_null, text_embed=text_e)

                anqs_dist = anqs.forward(z_sem.float())
                log_p_anqs = anqs_dist.log_prob(z_sem.float())
                log_q = -0.5 * z_sem.float().pow(2).sum(-1)
                loss_anqs = (log_q - log_p_anqs).mean().clamp(min=0)
                loss_total = loss_s + cfg.beta_dyn * loss_anqs

            optimizer.zero_grad()
            scaler.scale(loss_total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                cfg.grad_clip_norm
            )
            scaler.step(optimizer)
            scaler.update()
            _minsr_step(anqs, minsr, z_sem.float().detach(), cfg)

            global_step += 1
            if global_step % cfg.wandb_log_interval == 0:
                _wandb_log({**s_losses, "loss_total": loss_total.item()}, global_step)
            if global_step % cfg.ckpt_interval_phase1 == 0:
                save_checkpoint(ckpt_dir, "s_wm", model, optimizer, anqs, minsr, cfg, epoch, global_step)


# ------------------------------------------------------------------ #
# Shared helpers
# ------------------------------------------------------------------ #

def _minsr_step(anqs: ANQS, minsr: MinSROptimizer, z_data: Tensor, cfg: Config) -> None:
    """Run MinSR optimizer step for ANQS parameters.

    Stays in float32. Section 4.8, Section 8 (precision).
    """
    # Update bin centers periodically
    anqs.update_bin_centers(z_data)

    # Sample from current ANQS prior for QGT estimation
    with torch.no_grad():
        z_samples = anqs.sample(z_data[:8], num_samples=1).squeeze(1)  # [8, D]

    # Compute log_probs with gradient for MinSR
    log_probs = torch.stack([
        anqs.log_prob(z_samples[i:i+1], z_data[i:i+1])
        for i in range(min(8, z_data.shape[0]))
    ])

    # MinSR uses existing gradients on ANQS params, no extra backward needed
    minsr.zero_grad()
    # Re-compute loss gradient w.r.t. ANQS params
    anqs_loss = -log_probs.mean()
    anqs_loss.backward()
    minsr.step(anqs_loss, z_samples, log_probs)


def _compute_grad_norm(model: nn.Module) -> float:
    """Compute gradient L2 norm for logging."""
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_norm += p.grad.data.norm(2).item() ** 2
    return total_norm ** 0.5


def _anqs_entropy(anqs: ANQS, z_data: Tensor, cfg: Config) -> float:
    """Estimate Born distribution entropy (uncertainty quality metric).

    Section 9: anqs_entropy logged to WandB.
    """
    with torch.no_grad():
        try:
            z_s = anqs.sample(z_data[:4], num_samples=32)  # [4, 32, D]
            var = z_s.var(dim=1).mean().item()
            return var
        except Exception:
            return 0.0


def _log_video_prediction(z_pooled: Tensor, step: int) -> None:
    """Create a dummy video log for WandB (placeholder)."""
    import numpy as np
    # Generate 8 synthetic frames for visualization
    frames = np.random.uint8(np.random.randint(0, 255, (8, 224, 224, 3)))
    _wandb_log_video(frames, fps=8, step=step)


class _SyntheticDataset(torch.utils.data.Dataset):
    """Minimal synthetic dataset for testing when real data is unavailable."""

    def __init__(self, cfg: Config, size: int = 1000) -> None:
        self.cfg = cfg
        self.size = size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> dict:
        T = self.cfg.T
        return {
            "video_frames": torch.randn(T, 3, 224, 224),
            "depth": None,
            "audio": torch.randn(128, self.cfg.n_mels),
            "proprioception": None,
            "text_prompt": None,
            "actions": torch.randn(T, self.cfg.d_action),
            "task_id": 0,
            "dataset_name": "synthetic",
        }


def _make_synthetic_dataset(cfg: Config, size: int = 1000) -> _SyntheticDataset:
    print("WARNING: Using synthetic data (no real datasets found).")
    return _SyntheticDataset(cfg, size)


# ------------------------------------------------------------------ #
# Entry point
# ------------------------------------------------------------------ #

_EXPERT_TRAIN_MAP = {
    "V-WM": train_v_wm,
    "P-WM": train_p_wm,
    "T-WM": train_t_wm,
    "A-WM": train_a_wm,
    "Aud-WM": train_aud_wm,
    "S-WM": train_s_wm,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 expert pre-training")
    parser.add_argument(
        "--expert", type=str, required=True,
        help="Comma-separated expert names: V-WM, P-WM, T-WM, A-WM, Aud-WM, S-WM"
    )
    parser.add_argument("--config", type=str, default=None, help="Path to config yaml (optional)")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/phase1")
    args = parser.parse_args()

    cfg = Config()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")
    print(f"Experts: {args.expert}")

    # Enable TF32 / BF16 optimizations (Section 8)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    torch.backends.cudnn.benchmark = True

    experts = [e.strip() for e in args.expert.split(",")]
    for expert_name in experts:
        fn = _EXPERT_TRAIN_MAP.get(expert_name)
        if fn is None:
            print(f"ERROR: Unknown expert '{expert_name}'. Choose from: {list(_EXPERT_TRAIN_MAP.keys())}")
            continue
        print(f"\n{'='*60}\nTraining: {expert_name}\n{'='*60}")
        fn(cfg, device, args.ckpt_dir)

        # Free GPU memory between experts on same GPU
        torch.cuda.empty_cache()
        print(f"Finished {expert_name}. GPU cache cleared.")


if __name__ == "__main__":
    main()
