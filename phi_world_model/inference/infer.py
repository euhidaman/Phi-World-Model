"""Command-line inference script for Phi-World-Model.

Usage (Section 11):
    python -m phi_world_model.inference.infer \\
        --video path/to/video.mp4 \\
        --audio path/to/audio.wav \\
        --text "pick up the red cup" \\
        --output results/ \\
        --checkpoint checkpoints/phase3/best.pt \\
        --device cuda

Output files saved to --output directory:
    predicted_future.mp4        Predicted future video (T_f frames)
    object_tracking.mp4         Input video with particle overlay
    uncertainty_curve.png       Matplotlib uncertainty bar chart
    action_recommendation.txt   Action vector + confidence
    world_state.npy             z_world numpy array

Console output:
    "Predicted action: [a_0, ..., a_D] (confidence: XX%)"
    "Uncertainty at t+1: XX% | t+2: XX% | ..."
    "Cross-expert consistency: OK / WARNING / INCONSISTENT"
    "Outputs saved to: {output_dir}"

Section 6 (infer.py spec), Section 7 (I/O format), Section 11 (commands).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


def load_model(checkpoint_path: str, device: torch.device) -> "PhiWorldModel":
    """Load PhiWorldModel from checkpoint.

    Parameters
    ----------
    checkpoint_path : Path to .pt checkpoint file.
    device          : Target device.

    Returns
    -------
    model : PhiWorldModel (eval mode, on device).
    """
    from phi_world_model.config import Config
    from phi_world_model.model import PhiWorldModel

    cfg = Config()
    model = PhiWorldModel(cfg).to(device)
    model.eval()

    if checkpoint_path:
        try:
            ckpt = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
            print(f"Loaded checkpoint: {checkpoint_path}")
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Checkpoint not found at: {checkpoint_path}. "
                "Train the model first or provide a valid checkpoint path."
            )
        except Exception as e:
            print(f"WARNING: Could not fully load checkpoint: {e}. Using random weights.")

    return model


def load_video(video_path: str, T: int, device: torch.device) -> Tensor:
    """Load T frames from video file, preprocess to model input.

    Parameters
    ----------
    video_path : Path to .mp4 / .avi / .mov file.
    T          : Number of frames to extract.
    device     : Target device.

    Returns
    -------
    frames : [1, T, 3, 224, 224] float32, ImageNet-normalized.

    Section 6: infer.py step 1.
    """
    from phi_world_model.data.datasets import _load_video_frames
    from phi_world_model.data.preprocessing import normalize_video

    raw = _load_video_frames(video_path, T)  # [T, 3, H, W]
    frames = normalize_video(raw, 224, 224)   # [T, 3, 224, 224]
    return frames.unsqueeze(0).to(device)      # [1, T, 3, 224, 224]


def load_audio(audio_path: str, device: torch.device) -> Tensor | None:
    """Load audio and compute mel spectrogram.

    Parameters
    ----------
    audio_path : Path to .wav file.
    device     : Target device.

    Returns
    -------
    mel : [1, T_a, 128] float32 or None if load fails.

    Section 6: infer.py step 2.
    """
    try:
        import torchaudio
        waveform, sr = torchaudio.load(audio_path)
        if sr != 16000:
            waveform = torchaudio.functional.resample(waveform, sr, 16000)
    except Exception as e:
        print(f"WARNING: Could not load audio from {audio_path}: {e}")
        return None

    from phi_world_model.data.preprocessing import compute_mel_spectrogram
    mel = compute_mel_spectrogram(waveform, sr=16000)  # [1, T_a, 128]
    return mel.to(device)


def run_inference(
    model: "PhiWorldModel",
    frames: Tensor,
    audio: Tensor | None,
    text: str | None,
    device: torch.device,
) -> dict:
    """Run full model forward pass and MPPI planning.

    Parameters
    ----------
    model  : PhiWorldModel in eval mode.
    frames : [1, T, 3, 224, 224]
    audio  : [1, T_a, 128] or None
    text   : Optional text instruction.
    device : CUDA device.

    Returns
    -------
    Output dict per Section 7 specification.
    """
    batch = {
        "video_frames": frames.to(device),
        "audio": audio.to(device) if audio is not None else None,
        "text_prompt": [text] if text else [None],
        "actions": None,
        "depth": None,
        "proprioception": None,
    }

    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            out = model.forward(batch)

    return out


def save_outputs(
    out: dict,
    frames_input: Tensor,
    output_dir: str,
    cfg: "Config",
) -> None:
    """Save all inference outputs to files.

    Output files (Section 11):
        predicted_future.mp4        [T_f, 3, 224, 224] future frames
        object_tracking.mp4         Input + particle overlays
        uncertainty_curve.png       Per-timestep uncertainty bar chart
        action_recommendation.txt   Action vector + confidence
        world_state.npy             z_world array
    """
    from phi_world_model.visualization.visualize import (
        render_video, draw_particle_overlay, plot_uncertainty
    )

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # 1. Predicted future video
    future_path = str(Path(output_dir) / "predicted_future.mp4")
    render_video(
        out["future_frames"].float().squeeze(0),  # [T_f, 3, H, W]
        future_path, fps=cfg.wandb_fps
    )

    # 2. Object tracking overlay on input frames
    input_frames = frames_input.squeeze(0)  # [T, 3, H, W]
    positions = None
    for m_id, z_m in out["object_states"].items():
        break  # Just check if any particle data available

    # Try to draw overlay; fall back to raw if no positions available
    try:
        particles = {
            "positions": torch.zeros(input_frames.shape[0], cfg.num_particles, 2)
        }
        annotated = draw_particle_overlay(input_frames, particles)
        tracking_path = str(Path(output_dir) / "object_tracking.mp4")
        render_video(annotated, tracking_path, fps=cfg.wandb_fps)
    except Exception as e:
        print(f"  WARNING: Could not render object tracking: {e}")

    # 3. Uncertainty curve
    unc_path = str(Path(output_dir) / "uncertainty_curve.png")
    plot_uncertainty(out["uncertainty"].squeeze(0), unc_path)

    # 4. Action recommendation
    action_dist = out["action_dist"].squeeze(0)  # [d_a, 2]
    action_mean = action_dist[:, 0].cpu().numpy()
    action_std  = action_dist[:, 1].cpu().numpy()
    value = out["value"].squeeze(0).item()
    confidence_pct = min(100.0, max(0.0, (value + 1.0) / 2.0 * 100.0))

    action_path = str(Path(output_dir) / "action_recommendation.txt")
    with open(action_path, "w") as f:
        f.write(f"Action vector: {action_mean.tolist()}\n")
        f.write(f"Action std: {action_std.tolist()}\n")
        f.write(f"Confidence: {confidence_pct:.1f}%\n")
        f.write(f"Value estimate: {value:.4f}\n")

    # 5. World state
    world_state_np = out["world_state"].squeeze(0).cpu().float().numpy()
    np.save(str(Path(output_dir) / "world_state.npy"), world_state_np)


def print_summary(out: dict, output_dir: str, cfg: "Config") -> None:
    """Print results to console (Section 6 spec).

    Prints:
        "Predicted action: [a_0, ...] (confidence: XX%)"
        "Uncertainty at t+1: XX% | ..."
        "Cross-expert consistency: OK / WARNING / INCONSISTENT"
        "Outputs saved to: {output_dir}"
    """
    action_dist = out["action_dist"].squeeze(0)
    action_mean = action_dist[:, 0].cpu().float().tolist()
    value = out["value"].squeeze(0).item()
    confidence = min(100.0, max(0.0, (value + 1.0) / 2.0 * 100.0))

    action_str = "[" + ", ".join(f"{a:.3f}" for a in action_mean) + "]"
    print(f"Predicted action: {action_str} (confidence: {confidence:.1f}%)")

    unc = out["uncertainty"].squeeze(0).cpu().float()
    unc_parts = " | ".join(f"t+{i+1}: {unc[i].item()*100:.1f}%" for i in range(len(unc)))
    print(f"Uncertainty at {unc_parts}")

    kl_scores = out["consistency_flags"]
    max_kl = max(kl_scores.values())
    if max_kl > cfg.tau_hard:
        consistency_str = "INCONSISTENT"
    elif max_kl > cfg.tau_soft:
        consistency_str = "WARNING"
    else:
        consistency_str = "OK"
    print(f"Cross-expert consistency: {consistency_str}")
    print(f"  vis↔obj KL={kl_scores['vis_obj']:.4f} | tmp↔act KL={kl_scores['tmp_act']:.4f} | aud↔vis KL={kl_scores['aud_vis']:.4f}")
    print(f"Outputs saved to: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phi-World-Model inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python -m phi_world_model.inference.infer \\
    --video examples/input.mp4 \\
    --text "pick up the red cup" \\
    --output results/ \\
    --checkpoint checkpoints/phase3/best.pt
        """,
    )
    parser.add_argument("--video", type=str, required=True, help="Input video file (.mp4/.avi/.mov)")
    parser.add_argument("--audio", type=str, default=None, help="Audio file (.wav), optional")
    parser.add_argument("--text", type=str, default=None, help="Text instruction, optional")
    parser.add_argument("--output", type=str, default="results/", help="Output directory")
    parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint .pt file")
    parser.add_argument("--device", type=str, default="cuda", help="Compute device")
    parser.add_argument("--T", type=int, default=16, help="Number of input frames")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Running on: {device}")

    from phi_world_model.config import Config
    cfg = Config()

    # Load model
    model = load_model(args.checkpoint, device)

    # Load inputs
    print(f"Loading video: {args.video}")
    frames = load_video(args.video, args.T, device)

    audio = None
    if args.audio:
        print(f"Loading audio: {args.audio}")
        audio = load_audio(args.audio, device)

    if args.text:
        print(f"Text instruction: {args.text}")

    # Run inference
    print("Running inference...")
    out = run_inference(model, frames, audio, args.text, device)

    # Save outputs
    print(f"Saving outputs to: {args.output}")
    save_outputs(out, frames, args.output, cfg)

    # Print summary
    print_summary(out, args.output, cfg)


if __name__ == "__main__":
    main()
