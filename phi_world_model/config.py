"""Central configuration dataclass for Phi-World-Model (MOSAIC-WM).

Every numerical constant used anywhere in the codebase is defined here.
No magic numbers are permitted in any other file.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Config:
    # ------------------------------------------------------------------ #
    # Model dimensions (all expert pooled outputs share d_expert=256)
    # ------------------------------------------------------------------ #
    d_vis: int = 256          # V-WM pooled output dim
    d_vis_patch: int = 768    # ViT-L patch embedding dim (fixed by ViT-L architecture)
    d_obj: int = 256          # P-WM pooled output dim
    d_tmp: int = 256          # T-WM pooled output dim
    d_act: int = 256          # A-WM pooled output dim
    d_aud: int = 256          # Aud-WM pooled output dim
    d_sem: int = 256          # S-WM pooled output dim
    d_world: int = 1024       # Fusion world state dim
    d_expert: int = 256       # Canonical expert output dim (all experts project to this)

    # ------------------------------------------------------------------ #
    # V-WM (ViT-L + V-JEPA 2) — Section 4.1
    # ------------------------------------------------------------------ #
    vit_model_name: str = "vit_large_patch16_224"  # timm model identifier
    vit_pretrained: bool = True
    vit_patch_size: int = 16
    vit_img_size: int = 224
    # Number of patches per frame: (224/16)^2 = 196
    num_patches: int = 196
    jepa_predictor_depth: int = 6     # MaskedLatentPredictor transformer depth
    jepa_predictor_heads: int = 12    # MaskedLatentPredictor heads
    jepa_mask_ratio: float = 0.75     # Fraction of patches masked during JEPA training

    # ------------------------------------------------------------------ #
    # P-WM (LPWM particle expert) — Section 4.2
    # ------------------------------------------------------------------ #
    num_particles: int = 8            # M foreground particles per frame
    d_particle: int = 64              # Per-particle latent dim: xy(2)+mask(32)+attrs(30)
    d_particle_kp: int = 2            # Keypoint position dims
    d_particle_mask: int = 32         # Mask feature dims
    d_particle_attr: int = 30         # Dynamic attribute dims
    d_bg: int = 128                   # Background latent dim
    # d_obj = concat([mean(z_fg), z_bg]) = 64 + 128 = 192, projected to 256
    d_obj_concat: int = 192           # Raw concat dim before projection to d_obj
    p_wm_context_depth: int = 3       # Context module transformer depth
    p_wm_dynamics_depth: int = 4      # Dynamics module transformer depth
    beta_static: float = 0.1          # KL weight for static prior (Eq. 4.2)
    beta_dynamic: float = 1.0         # KL weight for dynamic prior (Eq. 4.2)

    # ------------------------------------------------------------------ #
    # T-WM (DreamerV3 RSSM) — Section 4.3
    # ------------------------------------------------------------------ #
    d_h: int = 512                    # GRU deterministic hidden state dim
    rssm_cat_classes: int = 32        # Straight-through categorical classes
    rssm_cat_dims: int = 32           # Straight-through categorical dims
    # d_z = rssm_cat_classes * rssm_cat_dims = 1024, projected to d_tmp=256
    d_z: int = 1024                   # Raw stochastic state dim before projection
    beta_kl: float = 0.5              # KL loss weight (DreamerV3 convention)
    kl_free_nats: float = 1.0         # Free nats threshold (DreamerV3 convention)
    kl_balance_alpha: float = 0.8     # KL balancing: α*KL[sg(q)||p] + (1-α)*KL[q||sg(p)]

    # ------------------------------------------------------------------ #
    # A-WM (TD-MPC2 TOLD) — Section 4.4
    # ------------------------------------------------------------------ #
    told_horizon: int = 5             # H: planning horizon steps
    told_lambda_r: float = 1.0        # Reward loss weight
    told_lambda_v: float = 0.5        # Value loss weight
    told_lambda_c: float = 1.0        # Consistency loss weight
    told_ema_decay: float = 0.995     # EMA decay for target Q network
    d_action: int = 8                 # Default action dim (overrideable per task)

    # ------------------------------------------------------------------ #
    # Aud-WM (Conformer + masked audio prediction) — Section 4.5
    # ------------------------------------------------------------------ #
    n_mels: int = 128                 # Mel spectrogram bins
    hop_length: int = 512             # STFT hop length
    n_fft: int = 1024                 # STFT FFT size
    audio_sr: int = 16000             # Audio sample rate
    conformer_depth: int = 6          # Conformer encoder depth
    conformer_d_model: int = 256      # Conformer hidden dim
    conformer_heads: int = 8          # Conformer attention heads
    aud_predictor_depth: int = 4      # Masked audio predictor transformer depth
    tau_av: float = 0.07              # AV contrastive temperature
    lambda_av: float = 0.1            # AV contrastive loss weight

    # ------------------------------------------------------------------ #
    # S-WM (Genie 2 / VQ-VAE / CLIP) — Section 4.6
    # ------------------------------------------------------------------ #
    vqvae_codebook_size: int = 512    # K: VQ-VAE codebook size
    vqvae_codebook_dim: int = 256     # Codebook vector dimension
    vqvae_token_hw: int = 14          # Spatial tokens per side: 224/16=14
    beta_commit: float = 0.25         # VQ-VAE commitment loss weight
    lam_depth: int = 4                # LAM transformer depth
    lam_d_model: int = 128            # LAM hidden dim
    dyn_transformer_depth: int = 6    # DynTransformer depth
    dyn_transformer_d_model: int = 512  # DynTransformer hidden dim
    dyn_transformer_heads: int = 8    # DynTransformer heads
    clip_model_name: str = "ViT-B/32" # CLIP model variant (frozen)
    d_clip_text: int = 512            # CLIP text embedding dim
    lambda_dyn_s: float = 1.0         # Dynamics prediction loss weight
    lambda_lam: float = 0.5           # LAM loss weight

    # ------------------------------------------------------------------ #
    # ANQS (Neural Quantum State) — Section 4.7
    # ------------------------------------------------------------------ #
    anqs_num_bins: int = 8            # Discretization bins per latent dimension
    anqs_d_model: int = 256           # ANQS transformer hidden dim
    anqs_depth: int = 4               # ANQS transformer depth
    anqs_heads: int = 8               # ANQS transformer attention heads
    anqs_kl_samples: int = 16         # MC samples for KL estimation

    # ------------------------------------------------------------------ #
    # MinSR (geometry-aware ANQS optimizer) — Section 4.8
    # ------------------------------------------------------------------ #
    minsr_damping: float = 1e-3       # λ_damp: damping for (S_θ + λI)^{-1}
    lr_anqs: float = 1e-3             # Learning rate for ANQS parameters only

    # ------------------------------------------------------------------ #
    # Fusion Transformer — Section 4.9
    # ------------------------------------------------------------------ #
    fusion_num_experts: int = 6       # Number of expert streams
    fusion_heads: int = 8             # Cross-attention heads
    fusion_depth: int = 4             # Fusion transformer depth
    fusion_ffn_mult: int = 4          # FFN hidden = d_world * fusion_ffn_mult = 4096

    # ------------------------------------------------------------------ #
    # Loss coefficients — Section 4.10
    # ------------------------------------------------------------------ #
    beta_dyn: float = 1.0             # KL weight: posterior vs ANQS prior
    beta_ctx: float = 0.1             # KL weight: context module (P-WM, S-WM only)
    # Expert loss weights in total system loss
    w_vis: float = 1.0
    w_obj: float = 1.0
    w_tmp: float = 1.0
    w_act: float = 1.0
    w_aud: float = 0.5
    w_sem: float = 0.5
    # Consistency loss (cross-expert KL)
    lambda_kl_vis_obj: float = 0.01
    lambda_kl_tmp_act: float = 0.01
    lambda_kl_aud_vis: float = 0.01

    # ------------------------------------------------------------------ #
    # MPPI planner — Section 4.11
    # ------------------------------------------------------------------ #
    mppi_num_samples: int = 512       # N: action trajectory samples
    mppi_horizon: int = 5             # H: planning horizon
    mppi_gamma: float = 0.99          # Discount factor
    mppi_tau: float = 0.05            # Temperature for softmax reweighting
    mppi_iterations: int = 6          # T_plan: number of MPPI refinement iterations
    # Uncertainty gating thresholds
    mppi_unc_threshold: float = 0.5   # Born spread above which to widen τ
    mppi_tau_scale_unc: float = 2.0   # Factor to multiply τ under high uncertainty
    mppi_horizon_unc: int = 3         # Shortened horizon under high uncertainty

    # ------------------------------------------------------------------ #
    # Cross-expert consistency verification — Section 5
    # ------------------------------------------------------------------ #
    tau_safe: float = 0.2             # All consistent, proceed normally
    tau_soft: float = 0.5             # Soft warning: multiply uncertainty by 1.5
    tau_hard: float = 2.0             # Hard inconsistency: re-anchor z_world

    # ------------------------------------------------------------------ #
    # Sequence and frame settings
    # ------------------------------------------------------------------ #
    T: int = 16                       # Input sequence length (frames)
    T_f: int = 8                      # Future prediction horizon
    img_h: int = 224                  # Input image height
    img_w: int = 224                  # Input image width

    # ------------------------------------------------------------------ #
    # Training hyperparameters
    # ------------------------------------------------------------------ #
    bs_phase1: int = 32               # Batch size per GPU in Phase 1
    bs_phase2: int = 8                # Batch size per GPU in Phase 2
    bs_phase3: int = 4                # Batch size per GPU in Phase 3
    grad_accum_phase2: int = 4        # Gradient accumulation for effective bs=32

    lr_phase1: float = 1e-4
    lr_phase2: float = 1e-4
    lr_phase3: float = 3e-5
    expert_lr_scale: float = 0.1      # Expert encoder LR multiplier in Phase 3
    weight_decay: float = 1e-4        # AdamW weight decay (all non-ANQS params)
    grad_clip_norm: float = 1.0       # Max gradient norm for clipping

    # Phase 3 sub-phases
    phase3a_epochs: int = 20
    phase3b_epochs: int = 30
    lr_phase3b: float = 1e-4          # TOLD/MPPI-only training LR

    # ------------------------------------------------------------------ #
    # Hardware settings
    # ------------------------------------------------------------------ #
    num_gpus: int = 4
    precision: str = "bfloat16"
    num_workers: int = 8              # DataLoader workers per GPU
    pin_memory: bool = True
    persistent_workers: bool = True

    # ------------------------------------------------------------------ #
    # WandB settings
    # ------------------------------------------------------------------ #
    wandb_entity: str = "babylm-ntust"
    wandb_project: str = "phi-world-model"
    wandb_log_interval: int = 100     # Log every N training steps
    wandb_video_interval: int = 1000  # Log predicted video every N steps
    wandb_fps: int = 8                # FPS for logged video predictions

    # ------------------------------------------------------------------ #
    # Checkpoint settings
    # ------------------------------------------------------------------ #
    ckpt_interval_phase1: int = 1000  # Save checkpoint every N steps (Phase 1)
    ckpt_interval_phase2: int = 500   # Save checkpoint every N steps (Phase 2+)
    ckpt_dir: str = "checkpoints"

    # ------------------------------------------------------------------ #
    # ImageNet normalization constants (used in preprocessing)
    # ------------------------------------------------------------------ #
    imagenet_mean: List[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    imagenet_std: List[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])

    # ------------------------------------------------------------------ #
    # Dataset root paths
    # ------------------------------------------------------------------ #
    data_root: str = "./data"
    nuscenes_path: str = "./data/nuscenes"
    epic_kitchens_path: str = "./data/epic_kitchens"
    ego4d_path: str = "./data/ego4d"
    scannet_path: str = "./data/scannet"
    bridge_v2_path: str = "./data/bridge_v2"
    robonet_path: str = "./data/robonet"
    argoverse2_path: str = "./data/argoverse2"
    waymo_path: str = "./data/waymo"
    audioset_path: str = "./data/audioset"
    holoassist_path: str = "./data/holoassist"
    toyota_smarthome_path: str = "./data/toyota_smarthome"
    roboset_path: str = "./data/roboset"

    # Sampling weights for MultiDataset (sum need not equal 1; normalized internally)
    dataset_weights: Dict[str, float] = field(default_factory=lambda: {
        "nuscenes": 1.0,
        "epic_kitchens": 1.0,
        "ego4d": 1.0,
        "scannet": 0.8,
        "bridge_v2": 0.8,
        "robonet": 0.6,
        "argoverse2": 0.8,
        "waymo": 0.8,
        "audioset": 0.5,
        "holoassist": 0.6,
        "toyota_smarthome": 0.6,
        "roboset": 0.8,
    })

    # ------------------------------------------------------------------ #
    # Proprioception normalization statistics (set from dataset stats)
    # ------------------------------------------------------------------ #
    prop_mean: Optional[List[float]] = None  # Filled after computing training stats
    prop_std: Optional[List[float]] = None

    # ------------------------------------------------------------------ #
    # Inference settings
    # ------------------------------------------------------------------ #
    inference_device: str = "cuda"
    target_latency_ms: float = 50.0   # Target forward pass latency at bfloat16 B=1
