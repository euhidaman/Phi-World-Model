# Phi-World-Model (MOSAIC-WM)

**Modular Object-Superposition Amplitude Integrated Composition World Model**

A composable physical world model with six specialized expert world models fused through a quantum-amplitude latent core (QLC) implemented as a classical Neural Quantum State (NQS) with Born-rule prior.

## Architecture

- **V-WM** — Visual Spatial Expert (ViT-L + V-JEPA 2)
- **P-WM** — Particle Object Expert (LPWM)
- **T-WM** — Temporal Flow Expert (DreamerV3 RSSM)
- **A-WM** — Action Planning Expert (TD-MPC2 TOLD)
- **Aud-WM** — Audio Context Expert (Conformer + masked prediction)
- **S-WM** — Semantic Intent Expert (Genie 2 / VQ-VAE / CLIP)
- **QLC** — Quantum Latent Core (classical ANQS NQS + MinSR)
- **Fusion** — Cross-attention fusion transformer
- **TOLD + MPPI** — Agent planning

## Setup

```bash
pip install -e .
```

## Usage

### Download datasets
```bash
python -m phi_world_model.data.download --all --data-root ./data
```

### Phase 1 — Expert pre-training
```bash
CUDA_VISIBLE_DEVICES=0 python -m phi_world_model.training.train_experts --expert V-WM --config config.yaml &
CUDA_VISIBLE_DEVICES=1 python -m phi_world_model.training.train_experts --expert P-WM,T-WM --config config.yaml &
CUDA_VISIBLE_DEVICES=2 python -m phi_world_model.training.train_experts --expert A-WM,Aud-WM --config config.yaml &
CUDA_VISIBLE_DEVICES=3 python -m phi_world_model.training.train_experts --expert S-WM --config config.yaml &
wait
```

### Phase 2 — Fusion training
```bash
torchrun --nproc_per_node=4 -m phi_world_model.training.train_fusion --config config.yaml \
  --expert-checkpoints checkpoints/phase1/
```

### Phase 3 — Fine-tuning
```bash
torchrun --nproc_per_node=4 -m phi_world_model.training.train_finetune --config config.yaml \
  --fusion-checkpoint checkpoints/phase2/best.pt
```

### Inference
```bash
python -m phi_world_model.inference.infer \
  --video examples/input.mp4 \
  --text "pick up the red cup" \
  --output results/ \
  --checkpoint checkpoints/phase3/best.pt
```

### Interactive Demo
```bash
python -m phi_world_model.inference.demo \
  --checkpoint checkpoints/phase3/best.pt \
  --port 7860
```
Then open http://localhost:7860 in any browser.

## Hardware
Designed for 4× NVIDIA H100 SXM5 80GB (NVLink). Target inference latency: 50ms at bfloat16, B=1.

## WandB
Training monitored at wandb.ai/babylm-ntust/phi-world-model
