# PCTE: Progressive Cross-Target Teachers for CLIP MTDA

Single-source, multiple-target unsupervised domain adaptation (MTDA) on frozen CLIP backbones (`RN50`, `RN101`, `ViT-*`), supporting **Office-Home** (4 domains, 65 classes), **Office-31** (3 domains, 31 classes), **DomainNet-126** (4 domains, 126 classes via folder or `*.txt` filelist), and custom multi-domain datasets.

> Historical Office-Home baseline, reliability, follow-up, and VLM comparison reports are preserved in [`reports/`](reports/), with the pre-cleanup codebase tagged at `archive/officehome-v1` and archived scripts stored under [`archive/`](archive/) and [`scripts/archive/`](scripts/archive/).

---

## Repository Layout

```text
PCTE/
├── train.py                     # Unified single-run CLI (Zero-Shot / Source-Only / A,B,C / R0M,R1..R6 / DAPrompt,AD-CLIP)
├── mtda/
│   ├── data/                    # DatasetSpec registry (OfficeHome / Office31 / DomainNet126), label-free datasets, feature cache
│   ├── models/                  # Backbone-agnostic CLIP loader (RN50 / RN101 / ViT) & prompt generators
│   ├── engine/                  # SPL, cross-target teachers, E2H N-target schedule, trainers, evaluator, runner
│   └── competitors/             # DAPrompt & AD-CLIP MTDA harnesses (RN50 / RN101)
├── scripts/
│   ├── run_matrix.py            # Multi-GPU experiment matrix scheduler
│   ├── summarize.py             # Dataset- & backbone-aware summary aggregator
│   ├── setup_vlm_competitors.py # Clone/install external DAPrompt & AD-CLIP adapters
│   └── archive/                 # Historical Office-Home analysis/validation/plotting scripts
├── tests/                       # Synthetic regression suite (no data download required)
├── archive/                     # Upstream CRPL & legacy phase entry points
├── clip_custom/                 # Bundled CLIP implementation
├── docs/ & reports/             # Experiment protocols, execution logs, and historical Office-Home tables
```

---

## Quick Start

### 1. Run Unit Tests

```bash
python -m pytest -q
```

### 2. Single-Run Training (`train.py`)

```bash
# PCTE main method (R4) on Office-31 with RN101 (auto-spaces 2-target admission at 1/3 and 2/3)
python train.py --method R4 --dataset office31 --source Amazon \
  --data-root /path/to/office31 --clip-checkpoint RN101 --device cuda:0

# PCTE (R4) on DomainNet-126 with filelists (e.g. <data-root>/image_list/*_train.txt + *_test.txt)
python train.py --method R4 --dataset domainnet126 --split all --source Real \
  --data-root /path/to/domainnet --list-dir /path/to/domainnet/image_list \
  --clip-checkpoint /path/to/RN50.pt --device cuda:0

# VLM Competitors (DAPrompt / AD-CLIP) on RN50 or RN101
python scripts/setup_vlm_competitors.py
python train.py --method DAPrompt --dataset office31 --source Amazon \
  --data-root /path/to/office31 --clip-checkpoint RN101 --device cuda:0
python train.py --method ADCLIP-Registered --dataset office31 --source Amazon \
  --data-root /path/to/office31 --clip-checkpoint RN101 --device cuda:0
```

### 3. Multi-GPU Matrix & Summary

```bash
# Run B, R4, DAPrompt, ADCLIP-Registered across all sources of Office-31 on RN101
python scripts/run_matrix.py --dataset office31 --data-root /path/to/office31 \
  --clip-checkpoint RN101 --methods B R4 DAPrompt ADCLIP-Registered \
  --seeds 41 42 43 --devices cuda:0 cuda:1

# Summarize completed runs grouped by (dataset, backbone)
python scripts/summarize.py --runs-dir runs --output-dir reports/summary
```

---

## Core Design Contracts

- **Label-free targets**: `UnlabeledImages` holds only image paths and transforms; target labels enter solely inside `evaluate.py` / `competitors/offline.py`.
- **Frozen CLIP**: only prompt/adapter parameters receive gradients; CLIP stays in `float32` eval mode.
- **N-target progressive admission**: if `--admission-fractions` is omitted, `BudgetSchedule` automatically spaces admission milestones evenly across `M` targets (`i / (M + 1)` -> `(0.25, 0.5, 0.75)` for 3 targets, `(1/3, 2/3)` for 2 targets).
- **Fixed final budget**: checkpoint evaluation uses the fixed final budget (`--steps`, default `1000`), never target-accuracy selection.
