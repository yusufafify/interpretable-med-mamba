"""Claude Opus 4.7 clinical reasoning over autonomous-routing predictions.

Takes the model's autonomous prediction (predicted modality, class index,
confidence) plus the SSM-GradCAM heatmap overlay and produces a structured
clinician-style explanation: focus region, finding, differential, and
calibrated confidence note.

The integration uses Opus 4.7's multimodal API: both the original image and
the GradCAM overlay are sent simultaneously, so the model's explanation
references actual visual features rather than hallucinating from the class
name alone.
"""

from __future__ import annotations

import base64
import io
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

import numpy as np
from PIL import Image

try:
    import anthropic
except ImportError as e:
    raise ImportError(
        "The clinical reasoning layer requires the `anthropic` package. "
        "Install it with: pip install anthropic"
    ) from e


# ─────────────────────────────────────────────────────────────────────────────
# Class name maps (standard MedMNIST+ taxonomies)
# ─────────────────────────────────────────────────────────────────────────────

CLASS_NAMES: Dict[str, List[str]] = {
    "pathmnist": [
        "adipose tissue",
        "background",
        "debris",
        "lymphocytes",
        "mucus",
        "smooth muscle",
        "normal colon mucosa",
        "cancer-associated stroma",
        "colorectal adenocarcinoma epithelium",
    ],
    "dermamnist": [
        "actinic keratoses / intraepithelial carcinoma",
        "basal cell carcinoma",
        "benign keratosis-like lesions",
        "dermatofibroma",
        "melanoma",
        "melanocytic nevi",
        "vascular lesions",
    ],
    "bloodmnist": [
        "basophil",
        "eosinophil",
        "erythroblast",
        "immature granulocytes",
        "lymphocyte",
        "monocyte",
        "neutrophil",
        "platelet",
    ],
    "octmnist": [
        "choroidal neovascularization (CNV)",
        "diabetic macular edema (DME)",
        "drusen",
        "normal retina",
    ],
}

MODALITY_DESCRIPTION: Dict[str, str] = {
    "pathmnist":  "histopathology slide (colorectal H&E)",
    "dermamnist": "dermatoscopic skin-lesion image",
    "bloodmnist": "peripheral blood smear (microscopy)",
    "octmnist":   "retinal optical coherence tomography (OCT) cross-section",
}

VOCAB_HINTS: Dict[str, str] = {
    "pathmnist":  "Use histopathology vocabulary: glandular architecture, stroma, nuclear pleomorphism, mitotic figures, infiltration patterns.",
    "dermamnist": "Use dermoscopic vocabulary: pigment network, dots/globules, streaks, blue-white veil, asymmetry, ABCD criteria.",
    "bloodmnist": "Use cytomorphological vocabulary: nuclear:cytoplasmic ratio, granulation, chromatin pattern, nuclear lobation, cytoplasmic basophilia.",
    "octmnist":   "Use retinal-OCT vocabulary: hyperreflective lesions, intraretinal/subretinal fluid, retinal layer disruption, RPE changes, choroidal vessels.",
}


# ─────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ClinicalExplanation:
    """Structured Opus 4.7 explanation of an autonomous prediction.

    Attributes
    ----------
    focus_region :
        Where the GradCAM heatmap is concentrated, in anatomical terms.
    finding :
        The visual feature(s) that appear to drive the prediction.
    differential :
        Plausible alternative diagnoses given what is visible.
    confidence_note :
        Calibrated, clinician-style hedging — flags cases where the model's
        softmax confidence and the heatmap's spatial coherence disagree.
    follow_up :
        Suggested next steps (e.g. recommended manual review, additional
        imaging, biopsy correlation).
    raw :
        The original parsed JSON object from Opus 4.7. Useful for debugging
        when keys above are empty.
    """

    focus_region:    str
    finding:         str
    differential:    str
    confidence_note: str
    follow_up:       str
    raw:             Dict[str, Any]

    def as_markdown(self) -> str:
        """Render the explanation as a readable Markdown block."""
        return (
            f"**Focus region**\n{self.focus_region}\n\n"
            f"**Finding**\n{self.finding}\n\n"
            f"**Differential**\n{self.differential}\n\n"
            f"**Confidence note**\n{self.confidence_note}\n\n"
            f"**Suggested follow-up**\n{self.follow_up}\n"
        )


# ─────────────────────────────────────────────────────────────────────────────
# The explainer
# ─────────────────────────────────────────────────────────────────────────────

class ClinicalExplainer:
    """Wrap an Anthropic client and produce ``ClinicalExplanation``s.

    Parameters
    ----------
    api_key :
        Anthropic API key. If ``None``, falls back to the
        ``ANTHROPIC_API_KEY`` environment variable.
    model :
        Model id. Defaults to Opus 4.7 (``claude-opus-4-7``). Overridable via
        the ``ANTHROPIC_MODEL`` environment variable.
    max_tokens :
        Cap on the response length. Default 800 — enough for a structured
        clinical explanation, short enough to keep latency low.
    """

    def __init__(
        self,
        api_key:    Optional[str] = None,
        model:      Optional[str] = None,
        max_tokens: int = 800,
    ) -> None:
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY not set. Add it to your .env or pass "
                "api_key= explicitly."
            )
        self.client     = anthropic.Anthropic(api_key=key)
        self.model      = model or os.environ.get("ANTHROPIC_MODEL", "claude-opus-4-7")
        self.max_tokens = max_tokens

    # ── Public API ──────────────────────────────────────────────────────

    def explain(
        self,
        image:        Union[np.ndarray, Image.Image],
        overlay:      Union[np.ndarray, Image.Image],
        task_name:    str,
        class_idx:    int,
        confidence:   float,
        top_k:        Optional[List[Dict[str, Any]]] = None,
    ) -> ClinicalExplanation:
        """Produce a structured clinical explanation.

        Parameters
        ----------
        image :
            Original RGB image (H, W, 3) uint8 or PIL.
        overlay :
            GradCAM heatmap blended onto the image (same shape, uint8).
        task_name :
            One of the registered MedMNIST+ tasks.
        class_idx :
            Argmax class index from the head.
        confidence :
            Softmax probability of the predicted class.
        top_k :
            Optional list of ``{"class": str, "prob": float}`` for the top-k
            alternatives. Helps Opus 4.7 reason about close calls.
        """
        if task_name not in CLASS_NAMES:
            raise KeyError(
                f"Unknown task '{task_name}'. Registered: {list(CLASS_NAMES)}"
            )

        class_name = CLASS_NAMES[task_name][class_idx]

        prompt = self._build_prompt(
            task_name  = task_name,
            class_name = class_name,
            confidence = confidence,
            top_k      = top_k,
        )

        response = self.client.messages.create(
            model      = self.model,
            max_tokens = self.max_tokens,
            messages   = [{
                "role": "user",
                "content": [
                    {"type": "image", "source": _image_to_source(image)},
                    {"type": "image", "source": _image_to_source(overlay)},
                    {"type": "text",  "text":   prompt},
                ],
            }],
        )

        text   = _extract_text(response)
        parsed = _parse_json_response(text)

        return ClinicalExplanation(
            focus_region    = parsed.get("focus_region", "").strip(),
            finding         = parsed.get("finding", "").strip(),
            differential    = parsed.get("differential", "").strip(),
            confidence_note = parsed.get("confidence_note", "").strip(),
            follow_up       = parsed.get("follow_up", "").strip(),
            raw             = parsed,
        )

    # ── Prompt construction ─────────────────────────────────────────────

    def _build_prompt(
        self,
        task_name:  str,
        class_name: str,
        confidence: float,
        top_k:      Optional[List[Dict[str, Any]]],
    ) -> str:
        modality   = MODALITY_DESCRIPTION[task_name]
        vocab_hint = VOCAB_HINTS[task_name]
        all_classes = ", ".join(CLASS_NAMES[task_name])

        topk_block = ""
        if top_k:
            lines = [
                f"  - {row['class']}: {row['prob']:.1%}"
                for row in top_k
            ]
            topk_block = "Top-k alternatives the head considered:\n" + "\n".join(lines) + "\n\n"

        return f"""You are assisting a clinician interpreting an automated medical image classifier's output.

You are shown TWO images:
  1. The original {modality}.
  2. The same image with a Grad-CAM-style heatmap overlaid in warm colours, showing where the model's attention concentrated when making its prediction.

The classifier's autonomous routing identified the modality as **{modality}** ({task_name}) and predicted the class:

  • Predicted class: **{class_name}**
  • Softmax confidence: {confidence:.1%}
  • All possible classes for this modality: {all_classes}

{topk_block}{vocab_hint}

Your job: produce a structured, clinician-style explanation. Be specific about visual features you can actually see in the image — do NOT generalise from the class name alone. If the heatmap is diffuse, scattered, or focused on background tissue, explicitly say so and downgrade your confidence note accordingly. If the model's softmax confidence is high but the heatmap is incoherent, that is a known failure mode worth flagging.

Respond with **only** a single JSON object — no prose before or after — with exactly these keys (all strings):

{{
  "focus_region":    "Where the heatmap is concentrated, in anatomical / structural terms (e.g. 'concentrated on the basal lamina at the lesion edge', 'diffuse across the central macular region').",
  "finding":         "What visual feature(s) appear to drive the prediction — describe what you actually see, not what the class name implies.",
  "differential":    "Plausible alternative diagnoses given what is visible. Reference 1–3 of the available classes.",
  "confidence_note": "Calibrated hedging. If softmax confidence and heatmap coherence agree, say so. If they disagree, flag the discrepancy explicitly.",
  "follow_up":       "Concrete next step(s) — e.g. 'biopsy correlation recommended', 'manual review of macular region', 'consider repeating with higher-resolution acquisition'."
}}
"""


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _image_to_source(image: Union[np.ndarray, Image.Image]) -> Dict[str, str]:
    """Convert an image to the Anthropic API's base64 image source format."""
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8:
            image = (np.clip(image, 0, 1) * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
        pil = Image.fromarray(image)
    elif isinstance(image, Image.Image):
        pil = image
    else:
        raise TypeError(f"Unsupported image type: {type(image)}")

    if pil.mode != "RGB":
        pil = pil.convert("RGB")

    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    encoded = base64.standard_b64encode(buf.getvalue()).decode("utf-8")
    return {
        "type":       "base64",
        "media_type": "image/png",
        "data":       encoded,
    }


def _extract_text(response: Any) -> str:
    """Pull the text block out of an Anthropic response."""
    parts = []
    for block in response.content:
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "\n".join(parts).strip()


def _parse_json_response(text: str) -> Dict[str, Any]:
    """Best-effort JSON parse — tolerates fenced code blocks and stray prose."""
    text = text.strip()
    if text.startswith("```"):
        text = text.lstrip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end   = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
    return {
        "focus_region":    "(failed to parse Opus 4.7 response as JSON)",
        "finding":         text[:600],
        "differential":    "",
        "confidence_note": "",
        "follow_up":       "",
    }
