"""End-to-end autonomous diagnosis + Opus 4.7 clinical reasoning, single image.

Pipeline:
    1. Load checkpoint, rebuild model.
    2. Apply averaged val-transforms (no modality assumption).
    3. Run autonomous routing -> (task, class, confidence).
    4. Run SSM-GradCAM -> saliency heatmap.
    5. Send original image + overlay + prediction to Opus 4.7.
    6. Write report.json + overlay.png + original.png to --output dir.

Usage
-----
    python scripts/explain_with_claude.py \\
        --checkpoint runs/medical_mamba/checkpoint_best.pt \\
        --image      path/to/sample.png \\
        --output     outputs/clinical_reports/sample/

Requires ``ANTHROPIC_API_KEY`` in the environment (or in a local ``.env``
file loaded via python-dotenv).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from medical_mamba.data.constants import DATASET_META
from medical_mamba.data.transforms import get_val_transforms
from medical_mamba.llm import CLASS_NAMES, ClinicalExplainer
from medical_mamba.models.medical_vmamba import build_model
from medical_mamba.xai.gradcam import SSMGradCAM
from medical_mamba.xai.visualize import overlay_heatmap


def _averaged_val_transform(img_size: int = 224) -> T.Compose:
    """Modality-agnostic val transform (averaged norm across all 4 datasets)."""
    means = [DATASET_META[n]["mean"] for n in DATASET_META]
    stds  = [DATASET_META[n]["std"]  for n in DATASET_META]
    avg_mean = [sum(m[i] for m in means) / len(means) for i in range(3)]
    avg_std  = [sum(s[i] for s in stds)  / len(stds)  for i in range(3)]
    return T.Compose([
        T.Resize(256),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(mean=avg_mean, std=avg_std),
    ])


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
    model.to(device).eval()
    return model


def _denormalize_for_display(tensor: torch.Tensor) -> np.ndarray:
    """Recover a uint8 (H, W, 3) display image from an averaged-norm tensor."""
    means = [DATASET_META[n]["mean"] for n in DATASET_META]
    stds  = [DATASET_META[n]["std"]  for n in DATASET_META]
    avg_mean = torch.tensor([sum(m[i] for m in means) / len(means) for i in range(3)])
    avg_std  = torch.tensor([sum(s[i] for s in stds)  / len(stds)  for i in range(3)])
    img = tensor.detach().cpu().clone()
    if img.dim() == 4:
        img = img.squeeze(0)
    img = img * avg_std[:, None, None] + avg_mean[:, None, None]
    img = img.clamp(0, 1).permute(1, 2, 0).numpy()
    return (img * 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous diagnosis + Opus 4.7 explanation")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image",      type=str, required=True)
    parser.add_argument("--output",     type=str, default="outputs/clinical_reports/")
    parser.add_argument("--task",       type=str, default=None,
                        help="Optional task override (bypasses autonomous routing).")
    parser.add_argument("--device",     type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model",      type=str, default=None,
                        help="Override Anthropic model id.")
    args = parser.parse_args()

    device = torch.device(args.device)
    model  = _build_model_from_checkpoint(args.checkpoint, device)

    if args.task is not None:
        transform = get_val_transforms(args.task, img_size=224)
    else:
        transform = _averaged_val_transform(img_size=224)

    pil = Image.open(args.image).convert("RGB")
    tensor = transform(pil).unsqueeze(0).to(device)

    # 1. Autonomous routing
    if args.task is not None:
        if args.task not in model.heads:
            raise KeyError(f"Unknown task '{args.task}'. Registered: {model.task_names}")
        with torch.no_grad():
            features, _ = model.backbone(tensor)
            logits      = model.heads[args.task](features)
            probs       = logits.softmax(dim=-1)
        task_name  = args.task
        class_idx  = int(logits.argmax(dim=-1).item())
        confidence = float(probs.max().item())
    else:
        if not model.prototypes_computed:
            raise RuntimeError(
                "This checkpoint has no domain prototypes — pass --task to bypass."
            )
        task_name, class_idx, confidence = model.predict(tensor)
        with torch.no_grad():
            features, _ = model.backbone(tensor)
            probs       = model.heads[task_name](features).softmax(dim=-1)

    # Top-k for the explainer prompt
    topk = torch.topk(probs[0], k=min(3, probs.shape[-1]))
    top_k_list = [
        {"class": CLASS_NAMES[task_name][int(idx)], "prob": float(p)}
        for p, idx in zip(topk.values.tolist(), topk.indices.tolist())
    ]
    class_name = CLASS_NAMES[task_name][class_idx]

    print(f"Routed to:  {task_name}")
    print(f"Predicted:  {class_name}  (class {class_idx}, conf {confidence:.1%})")
    print(f"Top-3:      " + ", ".join(f"{r['class']} ({r['prob']:.1%})" for r in top_k_list))

    # 2. GradCAM overlay
    cam     = SSMGradCAM(model)
    heatmap = cam(tensor, class_idx=class_idx, task_name=task_name)
    if args.task is None:
        display_img = _denormalize_for_display(tensor)
    else:
        from medical_mamba.xai.visualize import denormalize
        display_img = denormalize(
            tensor,
            mean=DATASET_META[task_name]["mean"],
            std =DATASET_META[task_name]["std"],
        )
    overlay = overlay_heatmap(display_img, heatmap)

    # 3. Opus 4.7 clinical reasoning
    print("\nCalling Opus 4.7 for clinical reasoning…")
    explainer = ClinicalExplainer(model=args.model)
    explanation = explainer.explain(
        image      = display_img,
        overlay    = overlay,
        task_name  = task_name,
        class_idx  = class_idx,
        confidence = confidence,
        top_k      = top_k_list,
    )

    # 4. Save artefacts
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(display_img).save(out_dir / "original.png")
    Image.fromarray(overlay).save(out_dir / "overlay.png")

    report = {
        "image":      str(Path(args.image).resolve()),
        "task":       task_name,
        "class_idx":  class_idx,
        "class_name": class_name,
        "confidence": confidence,
        "top_k":      top_k_list,
        "explanation": {
            "focus_region":    explanation.focus_region,
            "finding":         explanation.finding,
            "differential":    explanation.differential,
            "confidence_note": explanation.confidence_note,
            "follow_up":       explanation.follow_up,
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))

    print(f"\n--- Opus 4.7 Clinical Reasoning ---\n")
    print(explanation.as_markdown())
    print(f"Saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
