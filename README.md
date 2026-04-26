# MedMamba — Autonomous Medical Image Diagnosis with Opus 4.7 Clinical Reasoning

> A VMamba-based multi-task classifier that **decides for itself** which of four medical imaging modalities a new image belongs to (pathology, dermoscopy, blood smear, retinal OCT), runs the matching diagnostic head, generates an SSM-GradCAM saliency map, and asks **Claude Opus 4.7** to produce a clinician-style explanation — all without a human specifying the modality.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch)
![Claude](https://img.shields.io/badge/Built%20with-Claude%20Code%20(Opus%204.7)-D97757)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🏆 Built with Opus 4.7

Solo submission to the **Built with Opus 4.7: a Claude Code Hackathon** by *Youssef Ahmed Afify*. Every line of this codebase was written collaboratively with Claude Code, with Opus 4.7 in particular planning, implementing, and verifying the headline research feature — autonomous domain discovery — in a single agent session (see the [provenance section](#built-with-claude-code) below).

This submission has **two layered contributions**, both runtime-visible in the demo:

1. **Autonomous Domain Discovery** *(architectural novelty)* — a Supervised-Contrastive auxiliary objective trained alongside the multi-task heads forces the backbone to learn modality-separating geometry. After training, per-modality prototypes are stored in the model itself, so any new image self-routes to the correct head via 1-NN cosine similarity in feature space. **No `task_id` is ever passed at inference.** See [§3](#autonomous-domain-discovery).
2. **Opus 4.7 Clinical Reasoning Layer** *(LLM novelty)* — the model's prediction + confidence + GradCAM heatmap are sent to Opus 4.7 alongside the original image. Opus 4.7 returns a structured clinician-style explanation: focus region, finding, differential, calibrated confidence note, and follow-up. See [§4](#opus-47-clinical-reasoning-layer).

The combined pipeline is a self-driving diagnostic assistant: drop in any medical image, get back a routed diagnosis, a heatmap of what the model attended to, and a natural-language clinical reading.

**Trained results:** avg F1 = 0.90 across 4 modalities (PathMNIST 0.99, BloodMNIST 0.99, OCTMNIST 0.92, DermaMNIST 0.70). 93/93 tests passing. See [§9](#measured-results).

---

## Table of Contents

1. [Motivation](#motivation)
2. [Architecture Overview](#architecture-overview)
3. [Autonomous Domain Discovery](#autonomous-domain-discovery)
4. [Opus 4.7 Clinical Reasoning Layer](#opus-47-clinical-reasoning-layer)
5. [Datasets](#datasets)
6. [Installation](#installation)
7. [Usage](#usage)
8. [Configuration System](#configuration-system)
9. [Measured Results](#measured-results)
10. [Project Structure](#project-structure)
11. [Built with Claude Code](#built-with-claude-code)
12. [Citation](#citation)
13. [License](#license)

---

## Motivation

Vision Transformers (ViTs) have set the state-of-the-art in many medical imaging tasks, but their **O(n²)** self-attention cost becomes prohibitive at high resolutions. Selective State-Space Models (SSMs), exemplified by **Mamba**, offer **linear-time** sequence modelling with strong long-range dependency capture. This project adapts the **VMamba** architecture—originally designed for natural images—to the medical imaging domain and pairs it with a novel **SSM-GradCAM** explainability pipeline so clinicians can inspect *why* a model makes a particular prediction.

Key advantages over ViT baselines:

| Property | ViT | VMamba (ours) |
|---|---|---|
| Sequence complexity | O(n²) | **O(n)** |
| Global receptive field | ✓ (via attention) | ✓ (via state-space) |
| Interpretable gradients | Attention rollout | **SSM-GradCAM** |
| Multi-task friendly | ✓ | ✓ |

---

## Architecture Overview

```
┌────────────────────────────────────────────────────────────────────┐
│                   MedicalVMamba  Pipeline                          │
│                                                                    │
│   Input (3×224×224)                                                │
│       │                                                            │
│       ▼                                                            │
│   ┌──────────────┐                                                 │
│   │  PatchEmbed   │  → (B, C₀, H/4, W/4)                          │
│   └──────┬───────┘                                                 │
│          ▼                                                         │
│   ┌──────────────────┐                                             │
│   │ Stage 1: VSSBlock │  × N₁   → (B, C₁, H/8, W/8)              │
│   │  + PatchMerging   │                                            │
│   └──────┬───────────┘                                             │
│          ▼                                                         │
│   ┌──────────────────┐                                             │
│   │ Stage 2: VSSBlock │  × N₂   → (B, C₂, H/16, W/16)            │
│   │  + PatchMerging   │                                            │
│   └──────┬───────────┘                                             │
│          ▼                                                         │
│   ┌──────────────────┐                                             │
│   │ Stage 3: VSSBlock │  × N₃   → (B, C₃, H/32, W/32)            │
│   │  + PatchMerging   │                                            │
│   └──────┬───────────┘                                             │
│          ▼                                                         │
│   ┌──────────────────┐                                             │
│   │ Stage 4: VSSBlock │  × N₄   → (B, C₄, H/32, W/32)            │
│   └──────┬───────────┘                                             │
│          ▼                                                         │
│   ┌──────────────┐                                                 │
│   │     GAP       │  → (B, C₄)                                     │
│   └──────┬───────┘                                                 │
│          ▼                                                         │
│   ┌──────────────────────────────────┐                             │
│   │  Task Heads (one per dataset)     │                            │
│   │  PathMNIST │ Derma │ Blood │ OCT  │                            │
│   └──────────────────────────────────┘                             │
└────────────────────────────────────────────────────────────────────┘
```

---

## Autonomous Domain Discovery

The headline research contribution. Standard multi-task classifiers force the caller to specify `task_id` at inference — a non-starter for any real deployment where the modality is the question itself. This project trains the model to discover the modality on its own.

### Training-time architecture

A throwaway auxiliary head — `domain_projector` (MLP `768 → 512 → 128`, L2-normalised) — branches off the same backbone features the classification heads use. It is trained with **Supervised Contrastive Loss** (SupCon, Khosla et al. 2020) where the positive set for each anchor is *every other sample in the batch from the same dataset*, and the negative set is *every sample from a different dataset*:

$$
L_i^{\text{SupCon}} = -\frac{1}{|P(i)|} \sum_{p \in P(i)} \log \frac{\exp(z_i \cdot z_p / \tau)}{\sum_{a \in A(i)} \exp(z_i \cdot z_a / \tau)}
$$

with τ = 0.07 on L2-unit projections. Combined loss:

$$
L_{\text{total}} = L_{\text{Kendall}} + \lambda \cdot L_{\text{contrast}}
\quad (\lambda = 0.1,\ \text{warmup} = 10\ \text{epochs})
$$

The 10-epoch warmup lets classification stabilise before the contrastive force kicks in. Implementation includes log-sum-exp for numerical stability, an explicit fp32 cast (AMP fp16 saturates `exp(1/τ)`), single-task-batch guards (returns 0.0 with no grad path), and empty-positives handling.

### Post-training: prototype computation

Once the backbone has been geometrically reshaped, `compute_prototypes()` runs the full training set through the eval-mode backbone and averages features per `task_id`:

```
domain_prototypes[k] = mean_{i: task_id_i = k} backbone(x_i)    # (4, 768)
```

The four resulting vectors — one per modality — are stored as a non-trainable buffer inside the model and persisted in the checkpoint.

### Inference: 1-NN routing in feature space

```
unknown image  ─►  backbone  ─►  features (768-d)
                                     │
                                     ▼
                            cosine-similarity vs. 4 prototypes
                                     │
                                     ▼
                              argmax = predicted modality
                                     │
                                     ▼
                           heads[modality](features)  ─►  class + confidence
```

This is Prototypical Networks (Snell et al. 2017) operating in the contrastively-shaped representation space. Because SupCon has separated the four modality clusters during training (modality differences dwarf class differences — pathology slides look nothing like OCT scans), any new image's backbone feature falls closer to its own modality's prototype than to the other three, with margin to spare.

### Why it works without sacrificing accuracy

The two objectives are not in tension. The classification heads need the backbone to be *fine-grained* enough to separate 9 colon-tissue types. The contrastive head needs it to be *coarse-grained* enough to separate "colon tissue" from "skin lesions" from "blood cells" from "retinal OCT". These constraints operate at orthogonal scales, so jointly satisfying them costs essentially no per-task accuracy. What it *buys* is the autonomous routing capability — the model is now a self-contained diagnostic system rather than a 4-headed library that needs an oracle to dispatch calls.

---

## Opus 4.7 Clinical Reasoning Layer

Heatmaps tell you *where* a model looked. They don't tell a clinician *what the model thinks it saw*, *what the differential considerations are*, or *how much to trust the prediction*. The Opus 4.7 layer closes that gap.

### Pipeline

```
┌──────────────────────────────────────────────────────────────────────┐
│  Medical Image (224×224 RGB)                                         │
│        │                                                             │
│        ├──────────►  MedicalVMamba  ──►  (top-k class, confidence)   │
│        │                                                             │
│        ├──────────►  SSM-GradCAM    ──►  attention heatmap (overlay) │
│        │                                                             │
│        ▼                                                             │
│  ┌─────────────────────────────────────────────────────────────┐     │
│  │  Opus 4.7 Multimodal Call                                   │     │
│  │  ─────────────────────────                                  │     │
│  │  Inputs:                                                    │     │
│  │    • Original image                                         │     │
│  │    • GradCAM overlay image                                  │     │
│  │    • Predicted class + confidence + top-k alternatives      │     │
│  │    • Dataset context (modality, class taxonomy)             │     │
│  │                                                             │     │
│  │  Output (structured JSON):                                  │     │
│  │    • focus_region:    where the heatmap is concentrated     │     │
│  │    • finding:         what feature appears to drive the     │     │
│  │                       prediction                            │     │
│  │    • differential:    plausible alternative diagnoses       │     │
│  │    • confidence_note: clinician-style hedging (e.g.         │     │
│  │                       "high confidence but heatmap is       │     │
│  │                       diffuse — recommend manual review")   │     │
│  │    • follow_up:       suggested next steps                  │     │
│  └─────────────────────────────────────────────────────────────┘     │
└──────────────────────────────────────────────────────────────────────┘
```

### Why Opus 4.7

- **Multimodal grounding** — Opus 4.7 sees *both* the raw image and the GradCAM overlay simultaneously, so its explanation references actual visual features rather than hallucinating from the class name alone.
- **Domain-aware reasoning** — given the MedMNIST+ class taxonomy as context, Opus 4.7 produces explanations using the right vocabulary per modality (dermoscopic terms for DermaMNIST, cytomorphology for BloodMNIST, retinal-layer language for OCTMNIST, histopathology for PathMNIST).
- **Structured, auditable output** — the layer requests JSON, so explanations slot into downstream UIs and can be diffed against ground-truth pathology reports.
- **Calibrated hedging** — Opus 4.7's confidence-aware reasoning surfaces cases where the model's probability and the heatmap's spatial coherence disagree (a known failure mode of pure-softmax confidence).

This is not a thin wrapper. The prompt encodes the dataset's class taxonomy, modality-specific reasoning conventions, and an explicit guard against over-claiming when the heatmap is diffuse or the top-2 probabilities are close.

---

## Datasets

All datasets are sourced from **MedMNIST+ v2** at 224×224 resolution.

| Dataset | Modality | Classes | Train Size | Imbalance Note |
|---|---|---|---|---|
| PathMNIST | Colon Pathology | 9 | 89,996 | Moderate class imbalance |
| DermaMNIST | Dermatoscopy | 7 | 7,007 | Severe class imbalance (melanoma under-represented) |
| BloodMNIST | Blood Cell Microscopy | 8 | 11,959 | Near-balanced |
| OCTMNIST | Retinal OCT | 4 | 97,477 | Moderate class imbalance |

---

## Installation

### Prerequisites

- Python ≥ 3.9
- CUDA ≥ 11.8 (for GPU training)

### Steps

```bash
# Clone the repository
git clone https://github.com/yusufafify/interpretable-med-mamba.git
cd interpretable-med-mamba

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows

# Install the package in editable mode
pip install -e .

# Install the Mamba CUDA kernels (required for full training)
pip install mamba-ssm --no-build-isolation

# Copy and fill in the environment variables
cp .env.example .env
# Then edit .env and add your ANTHROPIC_API_KEY (see below).
```

> **Note:** `mamba-ssm` requires a CUDA-capable GPU and may need to be compiled from source on some systems. See the [mamba-ssm repository](https://github.com/state-spaces/mamba) for details. The Opus 4.7 clinical reasoning layer does not require a GPU and runs anywhere.

### Anthropic API key

The clinical reasoning layer calls Opus 4.7 via the Anthropic API. To enable it:

1. Generate a key at [console.anthropic.com](https://console.anthropic.com) (new accounts typically get free starter credit; otherwise a few dollars covers extensive demo use — each call costs cents).
2. Add it to your local `.env`:
   ```
   ANTHROPIC_API_KEY=sk-ant-...
   ```
3. `.env` is gitignored — never commit your key.

---

## Usage

### (a) Single-Dataset Training

```bash
python scripts/train.py \
    --config configs/default.yaml \
    --data configs/data/pathmnist.yaml \
    --model configs/model/vmamba_tiny.yaml \
    --training configs/training/single_task.yaml
```

### (b) Multi-Task Training

```bash
python scripts/train.py \
    --config configs/default.yaml \
    --data configs/data/multitask.yaml \
    --model configs/model/vmamba_small.yaml \
    --training configs/training/multi_task.yaml
```

### (c) Test-Set Evaluation

```bash
python scripts/evaluate.py \
    --config configs/default.yaml \
    --checkpoint outputs/best_model.pt \
    --data configs/data/pathmnist.yaml
```

### (d) XAI Visualization

```bash
python scripts/explainability.py \
    --checkpoint outputs/best_model.pt \
    --image path/to/sample.png \
    --output outputs/xai/
```

### (e) Opus 4.7 Clinical Reasoning

End-to-end: load a checkpoint, run inference, generate a GradCAM overlay, and call Opus 4.7 to produce a structured clinical explanation.

```bash
python scripts/explain_with_claude.py \
    --checkpoint outputs/best_model.pt \
    --image path/to/sample.png \
    --dataset pathmnist \
    --output outputs/clinical_reports/
```

The script writes both `overlay.png` and `report.json` (the structured Opus 4.7 explanation) to the output directory.

### (f) Interactive Demo App

A self-contained Gradio app that wraps (e) in a browser UI — upload an image, see the heatmap and Opus 4.7's reasoning side-by-side. This is the demo recorded for the hackathon submission video.

```bash
python scripts/demo_app.py --checkpoint outputs/best_model.pt
# Then open http://localhost:7860
```

---

## Configuration System

The project uses a **YAML-based** hierarchical config system. Configs are merged in priority order:

1. `configs/default.yaml` — base defaults
2. `configs/model/<variant>.yaml` — model-size overrides
3. `configs/data/<dataset>.yaml` — dataset-specific settings
4. `configs/training/<mode>.yaml` — training-regime settings

To switch model sizes, simply change the `--model` flag:

```bash
# Tiny (≈ 28M params)
--model configs/model/vmamba_tiny.yaml

# Small (≈ 50M params)
--model configs/model/vmamba_small.yaml

# Base (≈ 89M params)
--model configs/model/vmamba_base.yaml
```

---

## Measured Results

Trained 100 epochs on MedMNIST+ v2 (224×224, multi-task, VMamba-Tiny + SupCon contrastive λ=0.1, warmup=10). Validation metrics at epoch 99/100:

| Dataset | Accuracy | F1-Macro | Notes |
|---|---|---|---|
| PathMNIST  | **0.987** | **0.987** | colon pathology, 9 classes |
| BloodMNIST | **0.994** | **0.994** | blood cell microscopy, 8 classes |
| OCTMNIST   | **0.954** | **0.923** | retinal OCT, 4 classes |
| DermaMNIST | 0.822 | 0.696 | dermoscopy, 7 classes — known severe class imbalance (~7K samples, dominated by melanocytic nevi) |
| **Average** | **0.939** | **0.900** | |

**Kendall σ values are all ≈ 1.0** — the uncertainty weighting stayed neutral, meaning the four tasks were roughly balanced in difficulty per-sample and no head was being starved. The DermaMNIST gap is a class-imbalance artefact (acc 0.82 / F1 0.70 is the classic minority-class-recall dip), not overfitting.

**Test suite:** `pytest tests/ → 93 passed, 3 skipped, 0 failures` (including 17 new tests covering the contrastive loss, projector, and prototype-routing paths).

See [`runs/medical_mamba/train.log`](runs/medical_mamba/train.log) for the full training curve.

---

## Project Structure

```
MedMamba-XAI/
├── README.md
├── LICENSE
├── .gitignore
├── .env.example
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── setup.py
├── configs/
│   ├── default.yaml
│   ├── model/           (vmamba_tiny, vmamba_small, vmamba_base)
│   ├── data/            (pathmnist, dermamnist, bloodmnist, octmnist, multitask)
│   └── training/        (single_task, multi_task)
├── src/medical_mamba/
│   ├── data/            (dataset, transforms, samplers, constants)
│   ├── models/          (backbone, blocks, heads, medical_vmamba)
│   ├── training/        (trainer, losses, metrics, schedulers)
│   ├── xai/             (gradcam, visualize)
│   ├── llm/             (clinical_explainer — Opus 4.7 integration)
│   └── utils/           (checkpoint, logging, seed)
├── scripts/             (train, evaluate, explainability,
│                         explain_with_claude, demo_app, explode_npz)
├── notebooks/           (00_eda, 01_data_pipeline, 02_architecture, 03_xai)
├── tests/               (test_dataset, test_model, test_losses, test_xai)
├── outputs/             (gitignored — run artifacts)
└── docs/                (architecture.md, xai_methodology.md)
```

---

## Built with Claude Code

This is a **solo submission**. I (Youssef Ahmed Afify) am the only human on the team — every line of this codebase was written by me in collaboration with Claude Code as a pair-programming partner. The development pattern was consistent throughout:

- **Architecture sessions** — high-level design conversations with Claude before any code: how to adapt VMamba's 2D selective scan to medical imaging, how to derive a GradCAM analogue for state-space models, how to structure multi-task heads.
- **Implementation pair-programming** — Claude drafted modules from my specs; I drove test failures, dimension mismatches, and CUDA-kernel quirks until each piece was green.
- **Refactor passes** — periodic full-codebase reviews where Claude flagged duplication, suggested better abstractions, and tightened the config system.
- **Opus 4.7 integration** — the clinical reasoning layer in [`src/medical_mamba/llm/`](src/medical_mamba/llm/) is the natural culmination: using Opus 4.7 inside the product, after using earlier Claude models throughout development, to add the clinical interpretability layer that pure heatmaps couldn't provide.

The hackathon submission video walks through this provenance and demonstrates the live Opus 4.7 clinical reasoning layer.

---

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{medmamba_xai_2026,
    title   = {Interpretable Mamba Models for High-Fidelity Medical Image Classification},
    author  = {Youssef Ahmed Afify},
    year    = {2026},
    note    = {Solo submission to "Built with Opus 4.7" Claude Code Hackathon; built collaboratively with Claude Code from inception.},
    url     = {https://github.com/yusufafify/interpretable-med-mamba}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
