"""Visualization utilities for Phi-World-Model outputs.

Called by inference/infer.py and inference/demo.py.
All functions handle batch dimension B=1 (squeeze before processing).

Functions:
    render_video(frames, output_path, fps)
    draw_particle_overlay(frames, particles) → annotated Tensor
    plot_uncertainty(uncertainty, output_path)

Section 6 (inference/demo.py spec), Section 11 (output files).
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from torch import Tensor


def render_video(
    frames: Tensor,
    output_path: str,
    fps: int = 8,
) -> None:
    """Write frames to a video file using OpenCV.

    frames: [T, 3, H, W] or [B, T, 3, H, W] float32 in [-1, 1] (ImageNet-normalized)
    Denormalizes from ImageNet stats, converts to uint8, writes with cv2.VideoWriter.

    Parameters
    ----------
    frames      : [T, 3, H, W] float32 in [-1, 1].
    output_path : Path to output .mp4 file.
    fps         : Frames per second (default 8).

    Section 6 visualization spec.
    """
    try:
        import cv2
    except ImportError as e:
        raise ImportError(
            "opencv-python is required for video rendering. "
            "Install: pip install opencv-python"
        ) from e

    # Squeeze batch dimension if present
    if frames.dim() == 5:
        frames = frames.squeeze(0)  # [T, 3, H, W]

    if frames.dim() != 4:
        raise ValueError(f"Expected [T, 3, H, W] or [B, T, 3, H, W], got {frames.shape}")

    T, C, H, W = frames.shape
    frames_np = _denormalize_frames(frames)  # [T, H, W, 3] uint8

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (W, H))
    if not out.isOpened():
        raise RuntimeError(f"cv2.VideoWriter could not open: {output_path}")

    for t in range(T):
        frame_bgr = cv2.cvtColor(frames_np[t], cv2.COLOR_RGB2BGR)
        out.write(frame_bgr)

    out.release()


def draw_particle_overlay(
    frames: Tensor,
    particles: Dict,
) -> Tensor:
    """Draw bounding boxes and particle IDs on video frames.

    Each particle m with position (x, y) gets a bounding box and label.
    Colors from matplotlib tab20 colormap (distinct per particle ID).

    Parameters
    ----------
    frames    : [T, 3, H, W] or [B, T, 3, H, W] float32.
    particles : dict containing:
                    "positions" : [T, M, 2] or [B, T, M, 2] float32 ∈ [-1, 1]

    Returns
    -------
    annotated_frames : [T, 3, H, W] float32 (same scale as input).

    Section 6 visualization spec.
    """
    try:
        import cv2
    except ImportError as e:
        raise ImportError("opencv-python required for overlay rendering.") from e

    # Handle batch dim
    if frames.dim() == 5:
        frames = frames.squeeze(0)
    T, C, H, W = frames.shape

    positions = particles.get("positions")
    if positions is None:
        return frames

    if positions.dim() == 4:
        positions = positions.squeeze(0)  # [T, M, 2]

    # Get distinct colors from matplotlib tab20 (20 colors)
    colors = _get_tab20_colors()

    frames_np = _denormalize_frames(frames)  # [T, H, W, 3] uint8
    annotated = frames_np.copy()

    M = positions.shape[1]
    box_size = max(W // 20, 10)  # Bounding box half-size in pixels

    for t in range(T):
        for m in range(M):
            px_norm, py_norm = positions[t, m, 0].item(), positions[t, m, 1].item()
            # Convert normalized [-1, 1] → pixel coordinates
            cx = int((px_norm + 1.0) / 2.0 * (W - 1))
            cy = int((py_norm + 1.0) / 2.0 * (H - 1))

            x1 = max(0, cx - box_size)
            y1 = max(0, cy - box_size)
            x2 = min(W - 1, cx + box_size)
            y2 = min(H - 1, cy + box_size)

            color = colors[m % len(colors)]
            cv2.rectangle(annotated[t], (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated[t], f"P{m}",
                (x1, max(0, y1 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA
            )

    # Convert back to float tensor
    out = torch.from_numpy(annotated).permute(0, 3, 1, 2).float()  # [T, 3, H, W]
    out = _renormalize_frames(out)
    return out


def plot_uncertainty(
    uncertainty: Tensor,
    output_path: str,
    title: str = "Uncertainty over future timesteps",
) -> None:
    """Plot per-timestep uncertainty as a bar chart.

    Bar colors:
        Red    for uncertainty > 0.5
        Yellow for 0.2 < uncertainty ≤ 0.5
        Green  for uncertainty ≤ 0.2

    Parameters
    ----------
    uncertainty : [T_f] or [B, T_f] — per-timestep uncertainty scalar.
    output_path : Path to output .png file.

    Section 6 visualization spec.
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use("Agg")
    except ImportError as e:
        raise ImportError("matplotlib is required for uncertainty plots.") from e

    if uncertainty.dim() == 2:
        uncertainty = uncertainty.squeeze(0)

    u_np = uncertainty.detach().cpu().float().numpy()
    T_f = len(u_np)
    t_vals = list(range(T_f))

    colors = []
    for u in u_np:
        if u > 0.5:
            colors.append("red")
        elif u > 0.2:
            colors.append("orange")
        else:
            colors.append("green")

    fig, ax = plt.subplots(figsize=(max(6, T_f), 4))
    bars = ax.bar(t_vals, u_np, color=colors, edgecolor="black", linewidth=0.5)
    ax.axhline(y=0.2, color="green", linestyle="--", linewidth=1, alpha=0.7, label="τ_safe=0.2")
    ax.axhline(y=0.5, color="orange", linestyle="--", linewidth=1, alpha=0.7, label="τ_soft=0.5")
    ax.set_xlabel("Future timestep t")
    ax.set_ylabel("Uncertainty")
    ax.set_title(title)
    ax.set_xticks(t_vals)
    ax.set_xticklabels([f"t+{i+1}" for i in t_vals])
    ax.legend(loc="upper right")
    ax.set_ylim(0, max(1.0, float(u_np.max()) * 1.1))
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ #
# Internal helpers
# ------------------------------------------------------------------ #

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _denormalize_frames(frames: Tensor) -> np.ndarray:
    """Convert ImageNet-normalized float frames to uint8 numpy [T, H, W, 3].

    frames: [T, 3, H, W] float32 in ImageNet normalized range.
    """
    # [T, 3, H, W] → [T, H, W, 3]
    arr = frames.detach().cpu().float().permute(0, 2, 3, 1).numpy()
    # Denormalize
    arr = arr * _IMAGENET_STD[None, None, None, :] + _IMAGENET_MEAN[None, None, None, :]
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return arr


def _renormalize_frames(frames: Tensor) -> Tensor:
    """Re-apply ImageNet normalization after overlay drawing.

    frames: [T, 3, H, W] float in [0, 255]
    """
    frames_01 = frames / 255.0
    mean = torch.tensor(_IMAGENET_MEAN, device=frames.device).view(1, 3, 1, 1)
    std  = torch.tensor(_IMAGENET_STD,  device=frames.device).view(1, 3, 1, 1)
    return (frames_01 - mean) / std


def _get_tab20_colors() -> list[tuple[int, int, int]]:
    """Return 20 distinct BGR colors from matplotlib tab20 colormap."""
    try:
        import matplotlib.pyplot as plt
        cmap = plt.cm.get_cmap("tab20")
        colors = []
        for i in range(20):
            r, g, b, _ = cmap(i)
            colors.append((int(b * 255), int(g * 255), int(r * 255)))  # BGR for OpenCV
        return colors
    except Exception:
        # Fallback: 8 hardcoded BGR colors
        return [
            (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
            (0, 255, 255), (255, 0, 255), (128, 0, 128), (255, 128, 0),
        ]
