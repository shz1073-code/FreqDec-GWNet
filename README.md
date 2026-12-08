# FreqDec-GWNet

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Fluoroscopy%20Perception-EE4C2C.svg)](https://pytorch.org/)

**Frequency-Guided Sequence-Relative Physiological Motion Decoupling for Real-Time Fluoroscopy Guidewire Segmentation & ECG-Free Roadmapping.**

> **Part of the [Interventional-X](https://github.com/shz1073-code/interventional-x) Multimodal Medical AI Suite** — `FreqDec-GWNet` serves as the real-time low-contrast X-ray guidewire perception and physiological motion decoupling front-end.

---

## Key Highlights

- **Real-Time Low-Contrast Guidewire Observation**: Lightweight `FAST-LiteNet`-derived Ghost encoder with FFT frequency-domain channel gating for thin guidewires under low-dose X-ray fluoroscopy.
- **Physiological Motion Decoupling**: Decouples low-frequency respiratory/cardiac background motion from active operator guidewire advancement via a dedicated GRU/Mamba temporal state core and sequence-relative incremental motion fields.
- **End-to-End Fluoroscopy Benchmark** (`cmu_seq_001`, 150 frames, single RTX 4090):
  - **Dice**: `87.14%`
  - **IoU**: `77.44%`
  - **Read-to-Output Latency**: **P50 `8.64 ms`** / **P95 `9.20 ms`** (>100 FPS real-time fluoroscopy budget)

---

## Architecture Overview

1. **Frequency-Guided Local Guidewire Front-End** (`src/freqdec_gwnet/models/fast_litenet.py`, `frequency.py`, `ghost_encoder.py`): High-frequency structure enhancement and lightweight multi-scale segmentation.
2. **Global Physiological State Core** (`src/freqdec_gwnet/models/global_state_branch.py`, `losses/physiological_priors.py`): Full-sequence anchor-supervised low-frequency physiological phase/state modeling.
3. **Sequence-Relative Motion Decoupling** (`src/freqdec_gwnet/models/relative_motion_field.py`, `utils/motion_decoupling.py`, `utils/cycle_consistency.py`): Separates active instrument displacement from background respiratory/cardiac drift for ECG-free roadmapping.
4. **Robustness & Stress Evaluation** (`scripts/evaluate_drift.py`, `evaluate_dropped_frame.py`, `evaluate_inter_burst.py`): Evaluates dropped-frame continuity, inter-burst stability, and drift metrics.

---

## Repository Layout

```text
configs/                 Stage-wise YAML configs (Stage 1 Seg, Stage 2 State, Stage 3 Joint)
src/freqdec_gwnet/
  ├── data/              Sequence window loaders, physics-based fluoro augmentation, state labels
  ├── losses/            Segmentation, motion, and physiological prior losses
  ├── models/            FAST-LiteNet front-end, FFT frequency blocks, global state & motion fields
  └── utils/             Patch tracking, cycle consistency, drift metrics, motion decoupling
scripts/                 Training, ablation, drift, dropped-frame, and paper-metric entry points
tests/                   Unit tests for models, motion conventions, data paths, and protocols
docs/                    Design references and method notes
```

---

## Quickstart

```bash
git clone https://github.com/shz1073-code/FreqDec-GWNet.git
cd FreqDec-GWNet
pip install -r requirements.txt

# Run unit tests (synthetic datasets; real-data checks auto-skip if local data is absent)
PYTHONPATH=src pytest tests -q

# Stage 1: Guidewire segmentation training & evaluation
PYTHONPATH=src python scripts/train_stage1_seg.py --data-root ./data/ori_data
PYTHONPATH=src python scripts/evaluate_segmentation.py --data-root ./data/ori_data
```

---

## Related Repositories

- **[Interventional-X](https://github.com/shz1073-code/interventional-x)** — Flagship multimodal interventional video understanding & evidence-grounded medical agent harness.
- **[vLLM Multimodal Drift Lab](https://github.com/shz1073-code/vllm-multimodal-drift-lab)** — Single-GPU RTX 4090 vLLM LoRA serving (`split_k=1`), 2x2 serving drift attribution, and frozen-vision temporal Pareto toolkit.
- **[Agent Eval Harness](https://github.com/shz1073-code/agent-eval-harness)** — Zero-dependency statistical evaluation, CN/EN source-leakage CI linter, and bilingual CJK RAG ablation library.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
