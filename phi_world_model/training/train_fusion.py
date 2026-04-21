"""Phase 2 training: fusion transformer + ANQS on all 4 GPUs via DDP.

Expert encoders are frozen. Trains only:
    - FusionTransformer
    - CrossConditioningHeads
    - 7 ANQS instances (one per expert + one world-level)

Launch command (Section 11):
    torchrun --nproc_per_node=4 -m phi_world_model.training.train_fusion \
        --config config.yaml --expert-checkpoints checkpoints/phase1/

Section 8, Section 9 (WandB), Section 10 (modified ELBO), Section 12 (validation).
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
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

from phi_world_model.config import Config
from phi_world_model.model import PhiWorldModel
from phi_world_model.quantum.minsr import MinSROptimizer


def setup_distributed() -> tuple[int, int]:
    """Initialize NCCL distributed process group.

    Returns (local_rank, world_size).
    """
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    return local_rank, world_size


def freeze_expert_encoders(model: PhiWorldModel) -> None:
    """Freeze all expert encoder parameters for Phase 2.

    Only FusionTransformer, CrossConditioningHeads, and ANQS instances
    remain trainable. Section 8 (Phase 2).
    """
    for name, param in model.experts.named_parameters():
        param.requires_grad_(False)
    # Unfreeze cross-conditioning heads and fusion
    for param in model.fusion.parameters():
        param.requires_grad_(True)
    for param in model.cross_cond.parameters():
        param.requires_grad_(True)
    for param in model.anqs.parameters():
        param.requires_grad_(True)
    # Freeze world-model TOLD and frame decoder (trained in Phase 3b)
    for param in model.told.parameters():
        param.requires_grad_(False)
    for param in model.frame_decoder.parameters():
        param.requires_grad_(True)  # Train decoder in Phase 2


def build_anqs_optimizers(model: PhiWorldModel, cfg: Config) -> list[MinSROptimizer]:
    """Create one MinSROptimizer per ANQS instance."""
    return [
        MinSROptimizer(list(anqs.parameters()), lr=cfg.lr_anqs, damping=cfg.minsr_damping)
        for anqs in model.anqs.values()
    ]


def compute_world_loss(
    expert_latents: dict[str, Tensor],
    z_world: Tensor,
    model: PhiWorldModel,
    cfg: Config,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compute world-level and consistency losses.

    L_world = ||z_world^t - sg(target_world_state_t)||_2^2
    target = learned projection of concatenated expert latents.

    L_consistency = λ_vis_obj * KL(z_vis || z_obj)
                  + λ_tmp_act * KL(z_tmp || z_act)
                  + λ_aud_vis * KL(z_aud || z_vis)

    Section 4.10
    """
    import torch.nn.functional as F

    # World state target: projection of stacked expert latents
    expert_cat = torch.cat(
        [expert_latents[k] for k in ["vis", "obj", "tmp", "act", "aud", "sem"]], dim=-1
    )  # [B, 6*256]
    world_target = model.world_target_proj(expert_cat).detach()  # sg(target)
    loss_world = F.mse_loss(z_world, world_target)

    # Consistency (treat as unit-variance Gaussians)
    def kl_approx(p: Tensor, q: Tensor) -> Tensor:
        return 0.5 * F.mse_loss(p, q.detach())

    kl_vis_obj = kl_approx(expert_latents["vis"], expert_latents["obj"])
    kl_tmp_act = kl_approx(expert_latents["tmp"], expert_latents["act"])
    kl_aud_vis = kl_approx(expert_latents["aud"], expert_latents["vis"])

    loss_consistency = (
        cfg.lambda_kl_vis_obj * kl_vis_obj
        + cfg.lambda_kl_tmp_act * kl_tmp_act
        + cfg.lambda_kl_aud_vis * kl_aud_vis
    )

    return loss_world + loss_consistency, {
        "loss_world": loss_world,
        "loss_consistency": loss_consistency,
        "loss_kl_vis_obj": kl_vis_obj,
        "loss_kl_tmp_act": kl_tmp_act,
        "loss_kl_aud_vis": kl_aud_vis,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: Fusion training")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--expert-checkpoints", type=str, default="checkpoints/phase1")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/phase2")
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    local_rank, world_size = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")
    is_rank0 = (local_rank == 0)

    cfg = Config()

    # Enable BF16 and CUDA optimizations (Section 8)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    torch.backends.cudnn.benchmark = True

    # Build model
    model = PhiWorldModel(cfg).to(device)

    # Load Phase 1 expert checkpoints if available
    if args.expert_checkpoints:
        _load_expert_checkpoints(model, args.expert_checkpoints, device, is_rank0)

    # Freeze expert encoders (Section 8 Phase 2)
    freeze_expert_encoders(model)

    # Wrap in DDP
    model = DDP(
        model, device_ids=[local_rank],
        gradient_as_bucket_view=True,  # Section 8: memory efficiency
    )

    # Compile FusionTransformer (Section 8 — not ANQS)
    try:
        model.module.fusion = torch.compile(model.module.fusion, mode="reduce-overhead")
    except Exception:
        pass

    # Optimizers: AdamW for non-ANQS, MinSR for ANQS
    trainable_non_anqs = [
        p for name, p in model.named_parameters()
        if p.requires_grad and "anqs" not in name
    ]
    optimizer = torch.optim.AdamW(
        trainable_non_anqs, lr=cfg.lr_phase2, weight_decay=cfg.weight_decay
    )
    anqs_optimizers = build_anqs_optimizers(model.module, cfg)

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
        batch_size=cfg.bs_phase2,
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        persistent_workers=cfg.persistent_workers,
    )

    # WandB (rank 0 only)
    if is_rank0:
        try:
            import wandb
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            wandb.init(
                entity=cfg.wandb_entity,
                project=cfg.wandb_project,
                name=f"phase2_fusion_{timestamp}",
                config=asdict(cfg),
            )
        except ImportError:
            pass

    global_step = 0
    scaler = torch.cuda.amp.GradScaler()

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        pbar = tqdm(loader, desc=f"Fusion epoch {epoch}", disable=not is_rank0)

        for i, batch in enumerate(pbar):
            frames = batch["video_frames"].to(device, non_blocking=True)

            # Gradient accumulation over grad_accum steps
            accumulated = (i + 1) % cfg.grad_accum_phase2 == 0 or (i + 1) == len(loader)

            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                with torch.no_grad():
                    # Frozen expert encoders: encode without gradient
                    expert_latents = model.module.encode(batch)

                # FusionTransformer (trainable): with gradient
                z_world = model.module.fuse(expert_latents, None)

            # Loss computation (outside autocast for numerics)
            loss, loss_dict = compute_world_loss(
                expert_latents, z_world, model.module, cfg
            )
            loss = loss / cfg.grad_accum_phase2

            scaler.scale(loss).backward()

            if accumulated:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_non_anqs, cfg.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

                # MinSR steps for all ANQS instances (float32, Section 8)
                _anqs_minsr_steps(model.module, anqs_optimizers, expert_latents, z_world, cfg)

                global_step += 1
                pbar.set_postfix(loss=f"{loss.item() * cfg.grad_accum_phase2:.4f}")

                # Logging (rank 0 only, Section 9)
                if is_rank0 and global_step % cfg.wandb_log_interval == 0:
                    metrics = {k: v.item() for k, v in loss_dict.items()}
                    metrics["lr"] = optimizer.param_groups[0]["lr"]
                    metrics["gpu_memory_mb"] = torch.cuda.max_memory_allocated(device) / 1e6
                    try:
                        import wandb
                        wandb.log(metrics, step=global_step)
                    except Exception:
                        pass
                    print(
                        f"[Fusion step {global_step}] "
                        f"world={loss_dict['loss_world'].item():.4f} | "
                        f"consist={loss_dict['loss_consistency'].item():.4f}"
                    )

                # Checkpoint (rank 0 only)
                if is_rank0 and global_step % cfg.ckpt_interval_phase2 == 0:
                    _save_fusion_ckpt(model.module, optimizer, cfg, epoch, global_step, args.ckpt_dir)

    dist.destroy_process_group()


def _load_expert_checkpoints(
    model: PhiWorldModel, ckpt_dir: str, device: torch.device, verbose: bool
) -> None:
    """Load Phase 1 expert checkpoints into model."""
    ckpt_dir = Path(ckpt_dir)
    expert_map = {
        "v_wm": model.experts["vis"],
        "p_wm": model.experts["obj"],
        "t_wm": model.experts["tmp"],
        "a_wm": model.experts["act"],
        "aud_wm": model.experts["aud"],
        "s_wm": model.experts["sem"],
    }
    for expert_prefix, expert_module in expert_map.items():
        ckpts = sorted(ckpt_dir.glob(f"{expert_prefix}_*.pt"))
        if not ckpts:
            if verbose:
                print(f"  No checkpoint found for {expert_prefix}, using random init.")
            continue
        latest = ckpts[-1]
        try:
            ckpt = torch.load(str(latest), map_location=device)
            expert_module.load_state_dict(ckpt["model_state_dict"], strict=False)
            if verbose:
                print(f"  Loaded {expert_prefix} from {latest}")
        except Exception as e:
            if verbose:
                print(f"  WARNING: Could not load {expert_prefix}: {e}")


def _anqs_minsr_steps(
    model: PhiWorldModel,
    anqs_optimizers: list[MinSROptimizer],
    expert_latents: dict[str, Tensor],
    z_world: Tensor,
    cfg: Config,
) -> None:
    """Run MinSR steps for all 7 ANQS instances.

    All computations in float32 (Section 8: ANQS precision).
    """
    expert_keys = ["vis", "obj", "tmp", "act", "aud", "sem"]
    latent_tensors = [expert_latents[k].float() for k in expert_keys] + [z_world.float()]

    for i, (anqs_key, z_data) in enumerate(
        zip(list(model.anqs.keys()), latent_tensors)
    ):
        anqs = model.anqs[anqs_key]
        minsr = anqs_optimizers[i]

        anqs.update_bin_centers(z_data.detach())

        with torch.no_grad():
            z_s = anqs.sample(z_data[:4], num_samples=1).squeeze(1)

        log_probs = torch.stack([
            anqs.log_prob(z_s[j:j+1], z_data[j:j+1])
            for j in range(min(4, z_data.shape[0]))
        ])

        minsr.zero_grad()
        anqs_loss = -log_probs.mean()
        anqs_loss.backward()
        minsr.step(anqs_loss, z_s, log_probs)


def _save_fusion_ckpt(
    model: PhiWorldModel,
    optimizer: torch.optim.Optimizer,
    cfg: Config,
    epoch: int,
    step: int,
    ckpt_dir: str,
) -> None:
    """Save Phase 2 fusion checkpoint (rank 0 only)."""
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    path = Path(ckpt_dir) / f"fusion_epoch{epoch}_step{step}.pt"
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
    print(f"  Fusion checkpoint saved: {path}")


if __name__ == "__main__":
    main()
