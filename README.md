# FreqDec-GWNet

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Fluoroscopy-EE4C2C.svg)](https://pytorch.org/)

**Real-time low-contrast X-ray guidewire segmentation and physiological motion decoupling for ECG-free fluoroscopic roadmapping.**

<p align="center">
  <img src="assets/architecture_overview.png" alt="FreqDec-GWNet Architecture" width="100%">
</p>

## Overview

In interventional fluoroscopy, thin guidewires move on top of continuous low-frequency respiratory and cardiac background motion. `FreqDec-GWNet` splits perception into two lightweight parts instead of using a heavy end-to-end Mamba segmenter:

1. **Local guidewire front-end** (`src/freqdec_gwnet/models/fast_litenet.py`, `frequency.py`): a `FAST-LiteNet` Ghost encoder with FFT frequency-domain channel gating tuned for faint linear wire structures.
2. **Global physiological state branch** (`global_state_branch.py`, `relative_motion_field.py`): a GRU/Mamba temporal core supervised by sequence anchors to estimate low-frequency physiological phase and decouple background drift from active wire advancement.

### Fluoroscopy Sequence Benchmark (`cmu_seq_001`, 150 frames, RTX 4090)

| Metric | Result |
|---|---:|
| Guidewire **Dice** | **87.14%** |
| Guidewire **IoU** | **77.44%** |
| Read-to-Output Latency (**P50 / P95**) | **8.64 ms / 9.20 ms** (>100 FPS) |

---

## Quickstart

```bash
git clone https://github.com/shz1073-code/FreqDec-GWNet.git
cd FreqDec-GWNet
pip install -r requirements.txt

# Run unit tests (uses synthetic sequences; real-data tests auto-skip if unmounted)
PYTHONPATH=src pytest tests -q

# Stage 1 segmentation training & evaluation
PYTHONPATH=src python scripts/train_stage1_seg.py --data-root ./data/ori_data
PYTHONPATH=src python scripts/evaluate_segmentation.py --data-root ./data/ori_data
```

## Directory Structure

```text
configs/                 Stage 1 (seg), Stage 2 (state), and Stage 3 (joint) YAML configs
src/freqdec_gwnet/
  ├── data/              Sequence window loaders, fluoroscopy physics augmentation, state labels
  ├── losses/            Segmentation, motion, and physiological prior losses
  ├── models/            FAST-LiteNet front-end, FFT gate, global state & relative motion fields
  └── utils/             Patch tracking, cycle consistency, drift metrics, motion decoupling
scripts/                 Training, ablation, dropped-frame, and inter-burst evaluation scripts
tests/                   Model, protocol, and motion-convention unit tests
```

## Related Repositories

`FreqDec-GWNet` serves as the real-time guidewire perception module alongside:
- **[Interventional-X](https://github.com/shz1073-code/interventional-x)** — Multimodal fluoroscopy video understanding & grounded medical agent stack.
- **[vLLM Multimodal Drift Lab](https://github.com/shz1073-code/vllm-multimodal-drift-lab)** — Single-GPU vLLM LoRA serving drift audit & frozen-vision temporal tools.
- **[agent-eval-harness](https://github.com/shz1073-code/agent-eval-harness)** — Zero-dependency statistical eval, leakage CI lint, and release gates.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
