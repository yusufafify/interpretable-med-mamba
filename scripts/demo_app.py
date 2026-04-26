"""Gradio demo — drag-and-drop autonomous medical-image diagnosis with
Claude Opus 4.7 clinical reasoning.

The pipeline shown in the UI:
    upload image
    --> averaged-norm preprocessing (modality-agnostic)
    --> autonomous routing via SupCon-trained prototypes
    --> classification head for the routed modality
    --> SSM-GradCAM overlay
    --> Opus 4.7 multimodal call -> structured clinical explanation

Run::

    python scripts/demo_app.py --checkpoint runs/medical_mamba/checkpoint_best.pt

Then open the printed http://localhost:7860 URL.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    import gradio as gr
except ImportError as e:
    raise ImportError(
        "The demo app requires Gradio. Install it with: pip install gradio"
    ) from e

from medical_mamba.data.constants import DATASET_META
from medical_mamba.llm import CLASS_NAMES, ClinicalExplainer
from medical_mamba.models.medical_vmamba import build_model
from medical_mamba.xai.gradcam import SSMGradCAM
from medical_mamba.xai.visualize import overlay_heatmap


# ─────────────────────────────────────────────────────────────────────────────
# Setup helpers (run once at startup)
# ─────────────────────────────────────────────────────────────────────────────

def _averaged_norm() -> Tuple[list, list]:
    means = [DATASET_META[n]["mean"] for n in DATASET_META]
    stds  = [DATASET_META[n]["std"]  for n in DATASET_META]
    avg_mean = [sum(m[i] for m in means) / len(means) for i in range(3)]
    avg_std  = [sum(s[i] for s in stds)  / len(stds)  for i in range(3)]
    return avg_mean, avg_std


_AVG_MEAN, _AVG_STD = _averaged_norm()


def _make_transform() -> T.Compose:
    return T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=_AVG_MEAN, std=_AVG_STD),
    ])


def _denormalize(tensor: torch.Tensor) -> np.ndarray:
    img = tensor.detach().cpu().clone()
    if img.dim() == 4:
        img = img.squeeze(0)
    mean = torch.tensor(_AVG_MEAN)[:, None, None]
    std  = torch.tensor(_AVG_STD)[:, None, None]
    img = img * std + mean
    img = img.clamp(0, 1).permute(1, 2, 0).numpy()
    return (img * 255).astype(np.uint8)


def _build_model_from_checkpoint(checkpoint_path: str, device: torch.device):
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    task_names = state["task_names"]
    cfg        = state["config"]
    task_configs = [(name, DATASET_META[name]["num_classes"]) for name in task_names]

    model = build_model(
        task_configs = task_configs,
        model_size   = cfg.get("model_size", "tiny"),
        patch_size   = cfg.get("patch_size", 8),
        head_dropout = cfg.get("head_dropout", 0.1),
    )
    model.load_state_dict(state["model_state_dict"], strict=False)
    model.prototypes_computed = state.get("prototypes_computed", False)
    if not model.prototypes_computed:
        raise RuntimeError(
            "Checkpoint has no prototypes — autonomous routing unavailable."
        )
    model.to(device).eval()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Inference function (called per UI submission)
# ─────────────────────────────────────────────────────────────────────────────

def make_predict_fn(model, explainer: Optional[ClinicalExplainer], device: torch.device):
    transform = _make_transform()

    def predict(image: Image.Image, run_claude: bool):
        if image is None:
            return None, "_(no image uploaded)_", "_(no explanation yet)_"

        if image.mode != "RGB":
            image = image.convert("RGB")
        tensor = transform(image).unsqueeze(0).to(device)

        # 1. Autonomous routing
        task_name, class_idx, confidence = model.predict(tensor)
        class_name = CLASS_NAMES[task_name][class_idx]

        with torch.no_grad():
            features, _ = model.backbone(tensor)
            probs = model.heads[task_name](features).softmax(dim=-1)
        topk = torch.topk(probs[0], k=min(3, probs.shape[-1]))
        top_k_list = [
            {"class": CLASS_NAMES[task_name][int(i)], "prob": float(p)}
            for p, i in zip(topk.values.tolist(), topk.indices.tolist())
        ]

        # 2. GradCAM overlay
        cam     = SSMGradCAM(model)
        heatmap = cam(tensor, class_idx=class_idx, task_name=task_name)
        display = _denormalize(tensor)
        overlay = overlay_heatmap(display, heatmap)

        prediction_md = (
            f"### Autonomous routing\n\n"
            f"**Identified modality:** `{task_name}`  \n"
            f"**Predicted class:** **{class_name}**  \n"
            f"**Confidence:** {confidence:.1%}\n\n"
            f"**Top-3 alternatives:**\n"
            + "".join(f"- {r['class']} — {r['prob']:.1%}\n" for r in top_k_list)
        )

        # 3. Opus 4.7 clinical reasoning (optional — costs an API call)
        if not run_claude or explainer is None:
            note = (
                "_Opus 4.7 explanation skipped._"
                if not run_claude
                else "_ANTHROPIC_API_KEY not set — set it in `.env` and restart._"
            )
            return overlay, prediction_md, note

        try:
            explanation = explainer.explain(
                image      = display,
                overlay    = overlay,
                task_name  = task_name,
                class_idx  = class_idx,
                confidence = confidence,
                top_k      = top_k_list,
            )
            claude_md = "### Opus 4.7 clinical reasoning\n\n" + explanation.as_markdown()
        except Exception as e:
            claude_md = f"_Opus 4.7 call failed: `{e}`_"

        return overlay, prediction_md, claude_md

    return predict


# ─────────────────────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────────────────────

def build_ui(predict_fn, has_claude_key: bool) -> gr.Blocks:
    with gr.Blocks(title="MedMamba — Autonomous Diagnosis with Opus 4.7") as ui:
        gr.Markdown(
            "# MedMamba — Autonomous Diagnosis with Opus 4.7\n"
            "Drop a medical image. The model decides which modality it is "
            "(pathology, dermoscopy, blood smear, or retinal OCT) using its "
            "Supervised-Contrastive prototypes, runs the matching head, "
            "produces a Grad-CAM heatmap, and asks Claude Opus 4.7 to explain "
            "what it's looking at — all without you having to specify the "
            "modality.\n\n"
            f"_Built with Claude Code (Opus 4.7)._"
            + ("" if has_claude_key else
               "\n\n⚠️ `ANTHROPIC_API_KEY` not set — Opus 4.7 reasoning disabled.")
        )

        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(type="pil", label="Medical image (any of the 4 modalities)")
                run_claude = gr.Checkbox(
                    value=has_claude_key,
                    label="Run Opus 4.7 clinical reasoning",
                    interactive=has_claude_key,
                )
                btn = gr.Button("Diagnose", variant="primary")
            with gr.Column(scale=1):
                out_overlay = gr.Image(label="SSM-GradCAM overlay", type="numpy")

        out_pred = gr.Markdown()
        out_explain = gr.Markdown()

        btn.click(
            fn      = predict_fn,
            inputs  = [inp, run_claude],
            outputs = [out_overlay, out_pred, out_explain],
        )

    return ui


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Gradio demo for MedMamba + Opus 4.7")
    parser.add_argument("--checkpoint", type=str,
                        default="runs/medical_mamba/checkpoint_best.pt")
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--share",  action="store_true",
                        help="Expose a public Gradio share URL.")
    parser.add_argument("--port",   type=int, default=7860)
    args = parser.parse_args()

    if not Path(args.checkpoint).is_file():
        raise FileNotFoundError(
            f"Checkpoint not found at {args.checkpoint}. "
            "Pass --checkpoint with the right path."
        )

    device = torch.device(args.device)
    model  = _build_model_from_checkpoint(args.checkpoint, device)

    has_claude_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    explainer = ClinicalExplainer() if has_claude_key else None

    predict_fn = make_predict_fn(model, explainer, device)
    ui = build_ui(predict_fn, has_claude_key)
    ui.launch(server_port=args.port, share=args.share, inbrowser=True)


if __name__ == "__main__":
    main()
