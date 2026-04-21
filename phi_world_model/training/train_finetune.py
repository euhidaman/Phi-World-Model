"""Phase 3 training: end-to-end fine-tuning + agent head training.

Two sub-phases (Section 6):
    3a: End-to-end fine-tuning of world model (20 epochs, lr=3e-5, expert lr=3e-6).
    3b: Agent head training with frozen world model (30 epochs, lr=1e-4).

Launch command (Section 11):
    torchrun --nproc_per_node=4 -m phi_world_model.training.train_finetune \
        --config config.yaml --fusion-checkpoint checkpoints/phase2/best.pt
"""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

from phi_world_model.config import Config
from phi_world_model.model import PhiWorldModel
from phi_world_model.quantum.minsr import MinSROptimizer
from phi_world_model.training.train_fusion import (
    setup_distributed,
    build_anqs_optimizers,
    compute_world_loss,
    _anqs_minsr_steps,
    _load_expert_checkpoints,
)


def _wandb_init(cfg: Config, phase: str) -> None:
    try:
        import wandb
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        wandb.init(
            entity=cfg.wandb_entity,
            project=cfg.wandb_project,
            name=f"{phase}_{timestamp}",
            config=asdict(cfg),
        )
    except Exception:
        pass


def _wandb_log(metrics: dict, step: int) -> None:
    try:
        import wandb
        wandb.log(metrics, step=step)
    except Exception:
        pass


def build_phase3a_optimizer(
    model: PhiWorldModel, cfg: Config
) -> torch.optim.Optimizer:
    """Build optimizer for Phase 3a: all params, expert lr × 0.1.

    Section 6: Phase 3a
    """
    expert_params = list(model.experts.parameters())
    other_params = [
        p for name, p in model.named_parameters()
        if "experts" not in name and "anqs" not in name and p.requires_grad
    ]
    return torch.optim.AdamW(
        [
            {"params": expert_params, "lr": cfg.lr_phase3 * cfg.expert_lr_scale},
            {"params": other_params,  "lr": cfg.lr_phase3},
        ],
        weight_decay=cfg.weight_decay,
    )


def build_phase3b_optimizer(
    model: PhiWorldModel, cfg: Config
) -> torch.optim.Optimizer:
    """Build optimizer for Phase 3b: TOLD + MPPI only.

    Section 6: Phase 3b
    """
    agent_params = list(model.told.parameters())
    return torch.optim.AdamW(agent_params, lr=cfg.lr_phase3b, weight_decay=cfg.weight_decay)


def freeze_for_phase3b(model: PhiWorldModel) -> None:
    """Freeze all world model parameters; leave TOLD trainable."""
    for name, p in model.named_parameters():
        p.requires_grad_(False)
    for p in model.told.parameters():
        p.requires_grad_(True)


def train_phase3a(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    anqs_optimizers: list[MinSROptimizer],
    cfg: Config,
    device: torch.device,
    is_rank0: bool,
    ckpt_dir: str,
    num_epochs: int,
) -> None:
    """Phase 3a: end-to-end fine-tuning.

    All parameters unlocked. Expert encoders use lower LR (expert_lr_scale=0.1).
    Section 6, Section 4.10 (full system loss).
    """
    scaler = torch.cuda.amp.GradScaler()
    global_step = 0

    for epoch in range(num_epochs):
        if hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(epoch)

        pbar = tqdm(loader, desc=f"Phase3a epoch {epoch}", disable=not is_rank0)
        for batch in pbar:
            frames = batch["video_frames"].to(device, non_blocking=True)

            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                # Full forward pass
                out = model.module.forward(batch)
                expert_latents = out["expert_latents"]
                z_world = out["world_state"]
                future_frames = out["future_frames"]

                # World loss + consistency
                loss_world_total, world_dict = compute_world_loss(
                    expert_latents, z_world, model.module, cfg
                )

                # Reconstruction loss from frame decoder
                # Compute against available future frames (if present) or past frames
                target_frames = frames[:, -cfg.T_f:].float() if frames.shape[1] >= cfg.T_f else frames[:, -1:].float().expand(-1, cfg.T_f, -1, -1, -1)
                loss_recon = F.mse_loss(future_frames.float(), target_frames)

                loss_total = loss_world_total + loss_recon

            optimizer.zero_grad()
            scaler.scale(loss_total).backward()
            scaler.unscale_(optimizer)
            # Clip all grad norms
            all_params = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
            torch.nn.utils.clip_grad_norm_(all_params, cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()

            _anqs_minsr_steps(model.module, anqs_optimizers, expert_latents, z_world, cfg)

            global_step += 1
            pbar.set_postfix(loss=f"{loss_total.item():.4f}")

            if is_rank0 and global_step % cfg.wandb_log_interval == 0:
                metrics = {k: v.item() for k, v in world_dict.items()}
                metrics["loss_recon"] = loss_recon.item()
                metrics["loss_total"] = loss_total.item()
                metrics["gpu_memory_mb"] = torch.cuda.max_memory_allocated(device) / 1e6
                _wandb_log(metrics, global_step)
                print(f"[Phase3a step {global_step}] total={loss_total.item():.4f}")

            if is_rank0 and global_step % cfg.ckpt_interval_phase2 == 0:
                _save_ckpt(model.module, optimizer, cfg, epoch, global_step, ckpt_dir, "phase3a")


def train_phase3b(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    cfg: Config,
    device: torch.device,
    is_rank0: bool,
    ckpt_dir: str,
    num_epochs: int,
) -> None:
    """Phase 3b: agent head (TOLD) training with frozen world model.

    Section 6, Section 4.4 (TOLD loss).
    """
    scaler = torch.cuda.amp.GradScaler()
    global_step = 0

    for epoch in range(num_epochs):
        if hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(epoch)

        pbar = tqdm(loader, desc=f"Phase3b epoch {epoch}", disable=not is_rank0)
        for batch in pbar:
            frames = batch["video_frames"].to(device, non_blocking=True)
            B, T = frames.shape[:2]
            actions = batch.get("actions")
            if actions is None:
                actions = torch.zeros(B, T, cfg.d_action, device=device)
            else:
                actions = actions.to(device)

            with torch.no_grad():
                with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    expert_latents = model.module.encode(batch)
                    z_world = model.module.fuse(expert_latents, None)

            # Build world state trajectory for TOLD loss
            H = cfg.told_horizon
            world_traj = [z_world]
            a_seq = actions[:, :H]
            for h in range(H):
                a_h = a_seq[:, h] if h < a_seq.shape[1] else model.module.told.sample_action(world_traj[-1])
                z_next = model.module.told.forward_dynamics(world_traj[-1], a_h)
                world_traj.append(z_next)
            z_world_traj = torch.stack(world_traj, dim=1)  # [B, H+1, d_world]

            rewards = torch.zeros(B, H, device=device)

            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                loss_agent, agent_dict = model.module.told.compute_agent_loss(
                    z_world_traj, a_seq, rewards
                )

            optimizer.zero_grad()
            scaler.scale(loss_agent).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.module.told.parameters() if p.grad is not None],
                cfg.grad_clip_norm,
            )
            scaler.step(optimizer)
            scaler.update()
            model.module.told.update_target()

            global_step += 1
            pbar.set_postfix(loss=f"{loss_agent.item():.4f}")

            if is_rank0 and global_step % cfg.wandb_log_interval == 0:
                metrics = {k: v.item() for k, v in agent_dict.items()}
                metrics["loss_agent_total"] = loss_agent.item()
                _wandb_log(metrics, global_step)
                print(f"[Phase3b step {global_step}] agent_loss={loss_agent.item():.4f}")

            if is_rank0 and global_step % cfg.ckpt_interval_phase2 == 0:
                _save_ckpt(model.module, optimizer, cfg, epoch, global_step, ckpt_dir, "phase3b")

    # Save final best.pt
    if is_rank0:
        _save_ckpt(model.module, optimizer, cfg, num_epochs, global_step, ckpt_dir, "phase3")
        best_path = Path(ckpt_dir) / "best.pt"
        import shutil
        latest = sorted(Path(ckpt_dir).glob("phase3_*.pt"))[-1]
        shutil.copy(str(latest), str(best_path))
        print(f"Final model saved as: {best_path}")


def _save_ckpt(
    model: PhiWorldModel,
    optimizer: torch.optim.Optimizer,
    cfg: Config,
    epoch: int,
    step: int,
    ckpt_dir: str,
    prefix: str,
) -> None:
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    path = Path(ckpt_dir) / f"{prefix}_epoch{epoch}_step{step}.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": asdict(cfg),
            "epoch": epoch,
            "step": step,
        },
        path,
    )
    print(f"  Checkpoint saved: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3: Fine-tuning")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--fusion-checkpoint", type=str, default=None, required=True)
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/phase3")
    parser.add_argument("--phase3a-epochs", type=int, default=None)
    parser.add_argument("--phase3b-epochs", type=int, default=None)
    args = parser.parse_args()

    local_rank, world_size = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")
    is_rank0 = (local_rank == 0)

    cfg = Config()
    if args.phase3a_epochs:
        cfg.phase3a_epochs = args.phase3a_epochs
    if args.phase3b_epochs:
        cfg.phase3b_epochs = args.phase3b_epochs

    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    torch.backends.cudnn.benchmark = True

    model = PhiWorldModel(cfg).to(device)

    # Load Phase 2 fusion checkpoint
    if is_rank0:
        print(f"Loading fusion checkpoint: {args.fusion_checkpoint}")
    try:
        ckpt = torch.load(args.fusion_checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        if is_rank0:
            print("Fusion checkpoint loaded.")
    except Exception as e:
        if is_rank0:
            print(f"WARNING: Could not load fusion checkpoint: {e}")

    # Compile key modules (Section 8)
    try:
        model.fusion = torch.compile(model.fusion, mode="reduce-overhead")
        model.told = torch.compile(model.told, mode="reduce-overhead")
    except Exception:
        pass

    model = DDP(model, device_ids=[local_rank], gradient_as_bucket_view=True)

    # Dataset
    from phi_world_model.data.datasets import build_multi_dataset
    from phi_world_model.training.train_experts import _make_synthetic_dataset
    try:
        dataset = build_multi_dataset(cfg, T=cfg.T)
    except RuntimeError:
        dataset = _make_synthetic_dataset(cfg, size=5000)

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=local_rank)
    loader = DataLoader(
        dataset,
        batch_size=cfg.bs_phase3,
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        persistent_workers=cfg.persistent_workers,
    )

    anqs_optimizers = build_anqs_optimizers(model.module, cfg)

    # ---------------------------------------------------------------- #
    # Sub-phase 3a: end-to-end fine-tuning
    # ---------------------------------------------------------------- #
    if is_rank0:
        _wandb_init(cfg, "phase3a_finetune")
        print(f"\n{'='*60}\nPhase 3a: End-to-end fine-tuning ({cfg.phase3a_epochs} epochs)\n{'='*60}")

    optimizer_3a = build_phase3a_optimizer(model.module, cfg)
    train_phase3a(
        model, loader, optimizer_3a, anqs_optimizers,
        cfg, device, is_rank0, args.ckpt_dir, cfg.phase3a_epochs,
    )

    torch.cuda.empty_cache()

    # ---------------------------------------------------------------- #
    # Sub-phase 3b: agent head only
    # ---------------------------------------------------------------- #
    if is_rank0:
        _wandb_init(cfg, "phase3b_agent")
        print(f"\n{'='*60}\nPhase 3b: Agent head training ({cfg.phase3b_epochs} epochs)\n{'='*60}")

    freeze_for_phase3b(model.module)
    optimizer_3b = build_phase3b_optimizer(model.module, cfg)
    train_phase3b(
        model, loader, optimizer_3b,
        cfg, device, is_rank0, args.ckpt_dir, cfg.phase3b_epochs,
    )

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
