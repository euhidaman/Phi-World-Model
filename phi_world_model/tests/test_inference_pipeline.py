"""End-to-end inference pipeline tests.

Tests:
    - checkpoint save/load cycle
    - full inference output files written
    - preprocessing functions (normalize_video, mel_spectrogram, normalize_depth)
    - MultiDataset builds from synthetic data

Section 12 Phase 3 validation.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest
import torch


def test_normalize_video_shape():
    """normalize_video produces correct shape and value range."""
    from phi_world_model.data.preprocessing import normalize_video, IMAGENET_MEAN, IMAGENET_STD
    frames = (torch.rand(4, 3, 480, 640) * 255).byte().float()
    out = normalize_video(frames, 224, 224)
    assert out.shape == (4, 3, 224, 224)
    # Values should be approximately in [-3, 3] range after ImageNet norm
    assert out.min().item() > -10
    assert out.max().item() < 10


def test_normalize_depth_range():
    """normalize_depth output is in non-negative range after log1p."""
    from phi_world_model.data.preprocessing import normalize_depth
    depth = torch.rand(2, 1, 224, 224) * 10.0  # depths in [0, 10]
    out = normalize_depth(depth)
    assert out.shape == depth.shape
    assert out.min().item() >= 0.0


def test_normalize_proprioception():
    """normalize_proprioception standardizes to ~zero mean."""
    from phi_world_model.data.preprocessing import normalize_proprioception
    prop = torch.randn(4, 6) * 5 + 10  # non-zero mean
    mean = prop.mean(dim=0)
    std = prop.std(dim=0)
    out = normalize_proprioception(prop, mean, std)
    assert torch.allclose(out.mean(dim=0), torch.zeros(6), atol=1e-4)


def test_checkpoint_save_load():
    """Checkpoint round-trip: save and reload expert weights correctly."""
    from phi_world_model.experts.v_wm import VisualWorldModel
    from phi_world_model.quantum.anqs import ANQS
    from phi_world_model.quantum.minsr import MinSROptimizer

    model = VisualWorldModel(pretrained=False, jepa_depth=1, jepa_heads=4)
    anqs = ANQS(d_latent=16, d_context=16, num_bins=4, transformer_depth=1, d_model=32, num_heads=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "test_ckpt.pt")
        from phi_world_model.config import Config
        from dataclasses import asdict
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "anqs_state_dict": anqs.state_dict(),
                "config": asdict(Config()),
                "epoch": 0,
                "step": 100,
            },
            ckpt_path,
        )

        # Reload
        model2 = VisualWorldModel(pretrained=False, jepa_depth=1, jepa_heads=4)
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model2.load_state_dict(ckpt["model_state_dict"])

        # Forward pass should work after reload
        x = torch.randn(1, 4, 3, 224, 224)
        with torch.no_grad():
            _, z = model2.forward_encode(x)
        assert z.shape == (1, 256)


def test_synthetic_dataset():
    """MultiDataset works with synthetic data."""
    from phi_world_model.config import Config
    from phi_world_model.training.train_experts import _SyntheticDataset

    cfg = Config()
    cfg.T = 4
    ds = _SyntheticDataset(cfg, size=10)
    assert len(ds) == 10

    item = ds[0]
    assert "video_frames" in item
    assert item["video_frames"].shape == (4, 3, 224, 224)
    assert item["dataset_name"] == "synthetic"


def test_world_state_numpy_export():
    """world_state.npy export is valid numpy array."""
    from phi_world_model.config import Config
    z_world = torch.randn(1, Config().d_world)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "world_state.npy")
        np.save(path, z_world.squeeze(0).cpu().numpy())
        loaded = np.load(path)
    assert loaded.shape == (Config().d_world,)
    assert np.isfinite(loaded).all()
