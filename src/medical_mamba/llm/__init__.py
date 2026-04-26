"""Opus 4.7-powered clinical reasoning layer.

Wraps the autonomous-routing prediction (task + class + confidence) and the
SSM-GradCAM heatmap into a structured clinician-style explanation produced
by Claude Opus 4.7.
"""

from medical_mamba.llm.clinical_explainer import (
    CLASS_NAMES,
    ClinicalExplanation,
    ClinicalExplainer,
)

__all__ = ["CLASS_NAMES", "ClinicalExplanation", "ClinicalExplainer"]
