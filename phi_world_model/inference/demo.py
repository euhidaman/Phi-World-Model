"""Gradio web interface for interactive Phi-World-Model demo.

Usage (Section 11):
    python -m phi_world_model.inference.demo \\
        --checkpoint checkpoints/phase3/best.pt \\
        --port 7860
    Then open http://localhost:7860 in any browser.

Interface:
    Input:  Video upload (mp4/avi/mov), optional text, audio toggle
    Output: Side-by-side videos, uncertainty bar chart, action text, consistency indicator

Section 6 (demo.py spec).
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np
import torch


def _run_inference_for_demo(
    video_path: str,
    text_instruction: str | None,
    use_audio: bool,
    model,
    cfg,
    device: torch.device,
) -> tuple:
    """Run inference and return (future_video_path, tracking_video_path, fig, action_text, consistency_text)."""
    from phi_world_model.inference.infer import load_video, load_audio, run_inference
    from phi_world_model.visualization.visualize import (
        render_video, draw_particle_overlay, plot_uncertainty
    )
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Load inputs
    frames = load_video(video_path, cfg.T, device)

    audio = None
    if use_audio:
        # Try to extract audio from video
        try:
            import torchaudio
            waveform, sr = torchaudio.load(video_path)
            from phi_world_model.data.preprocessing import compute_mel_spectrogram
            audio = compute_mel_spectrogram(waveform, sr=sr).to(device)
        except Exception:
            audio = None

    # Run inference
    out = run_inference(model, frames, audio, text_instruction or None, device)

    # Save to temp files
    tmpdir = tempfile.mkdtemp()

    # Future video
    future_path = os.path.join(tmpdir, "predicted_future.mp4")
    try:
        render_video(out["future_frames"].float().squeeze(0), future_path, fps=cfg.wandb_fps)
    except Exception:
        future_path = None

    # Tracking video
    tracking_path = os.path.join(tmpdir, "object_tracking.mp4")
    try:
        input_frames = frames.squeeze(0)
        particles = {"positions": torch.zeros(cfg.T, cfg.num_particles, 2)}
        annotated = draw_particle_overlay(input_frames, particles)
        render_video(annotated, tracking_path, fps=cfg.wandb_fps)
    except Exception:
        tracking_path = None

    # Uncertainty figure
    unc = out["uncertainty"].squeeze(0).cpu().float().numpy()
    T_f = len(unc)
    colors = ["red" if u > 0.5 else "orange" if u > 0.2 else "green" for u in unc]
    fig, ax = plt.subplots(figsize=(max(6, T_f), 3))
    ax.bar(range(T_f), unc, color=colors)
    ax.axhline(0.2, color="green", linestyle="--", alpha=0.7, label="τ_safe")
    ax.axhline(0.5, color="orange", linestyle="--", alpha=0.7, label="τ_soft")
    ax.set_xticks(range(T_f))
    ax.set_xticklabels([f"t+{i+1}" for i in range(T_f)], fontsize=9)
    ax.set_ylabel("Uncertainty")
    ax.set_title("Prediction Uncertainty over Future Timesteps")
    ax.legend(fontsize=8)
    plt.tight_layout()

    # Action text
    action_dist = out["action_dist"].squeeze(0).cpu().float()
    action_mean = action_dist[:, 0].numpy()
    value = out["value"].squeeze(0).item()
    conf = min(100.0, max(0.0, (value + 1.0) / 2.0 * 100.0))
    action_text = (
        f"**Recommended Action**\n"
        f"Vector: `{[f'{a:.3f}' for a in action_mean]}`\n"
        f"Confidence: **{conf:.1f}%**\n"
        f"Value estimate: `{value:.4f}`"
    )

    # Consistency indicator
    kl = out["consistency_flags"]
    max_kl = max(kl.values())
    if max_kl > cfg.tau_hard:
        status = "🔴 INCONSISTENT"
    elif max_kl > cfg.tau_soft:
        status = "🟡 WARNING"
    else:
        status = "🟢 OK"
    consistency_text = (
        f"Cross-Expert Consistency: {status}\n"
        f"vis↔obj KL: `{kl['vis_obj']:.4f}`\n"
        f"tmp↔act KL: `{kl['tmp_act']:.4f}`\n"
        f"aud↔vis KL: `{kl['aud_vis']:.4f}`"
    )

    return future_path, tracking_path, fig, action_text, consistency_text


def build_interface(model, cfg, device):
    """Build Gradio interface using gr.Blocks().

    Section 6 (demo.py spec).
    """
    try:
        import gradio as gr
    except ImportError as e:
        raise ImportError(
            "gradio>=4.0.0 is required for the demo. Install: pip install gradio"
        ) from e

    with gr.Blocks(title="Phi-World-Model Demo", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
# Phi-World-Model (MOSAIC-WM) Interactive Demo
**Modular Object-Superposition Amplitude Integrated Composition World Model**

Upload a video clip to predict future states, track objects, and get action recommendations.
"""
        )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Inputs")
                video_input = gr.Video(label="Input Video", sources=["upload"])
                text_input = gr.Textbox(
                    label="Text Instruction (optional)",
                    placeholder="e.g. pick up the red cup",
                    lines=1,
                )
                use_audio = gr.Checkbox(label="Analyze audio", value=False)
                run_btn = gr.Button("Run World Model", variant="primary")

            with gr.Column(scale=2):
                gr.Markdown("### Outputs")
                with gr.Row():
                    predicted_video = gr.Video(label="Predicted Future (T_f frames)", interactive=False)
                    tracking_video  = gr.Video(label="Object Tracking", interactive=False)
                unc_plot = gr.Plot(label="Uncertainty over Future Timesteps")
                with gr.Row():
                    action_output      = gr.Markdown(label="Action Recommendation")
                    consistency_output = gr.Markdown(label="Consistency Score")

        def _run(video_path, text, audio_flag):
            if video_path is None:
                return None, None, None, "Upload a video first.", "—"
            try:
                fut, trk, fig, act_txt, cons_txt = _run_inference_for_demo(
                    video_path, text or None, audio_flag, model, cfg, device
                )
                return fut, trk, fig, act_txt, cons_txt
            except Exception as e:
                return None, None, None, f"Error: {str(e)}", "—"

        run_btn.click(
            fn=_run,
            inputs=[video_input, text_input, use_audio],
            outputs=[predicted_video, tracking_video, unc_plot, action_output, consistency_output],
        )

        gr.Examples(
            examples=[["examples/input.mp4", "pick up the red cup", False]],
            inputs=[video_input, text_input, use_audio],
            label="Example Inputs",
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Phi-World-Model Gradio Demo")
    parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint .pt file")
    parser.add_argument("--port", type=int, default=7860, help="Gradio server port")
    parser.add_argument("--device", type=str, default="cuda", help="Compute device")
    parser.add_argument("--share", action="store_true", help="Create public Gradio link")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Running demo on: {device}")

    from phi_world_model.config import Config
    from phi_world_model.inference.infer import load_model

    cfg = Config()
    model = load_model(args.checkpoint, device)

    demo = build_interface(model, cfg, device)

    print(f"Starting demo at: http://localhost:{args.port}")
    demo.launch(server_port=args.port, share=args.share, server_name="0.0.0.0")


if __name__ == "__main__":
    main()
