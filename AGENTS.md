# Repository Guidelines

## Project Structure & Module Organization

This repository implements **PCTE** (Progressive Cross-Target Teacher Ensemble) for single-source, multiple-target domain adaptation (MTDA) on frozen CLIP, along with SPL baselines (`A`, `B`, `C`, `Source-Only`, `Zero-Shot`) and VLM competitor adapters (`DAPrompt`, `AD-CLIP`).

- `train.py`: unified CLI entry point supporting all methods, CLIP backbones (`RN50`, `RN101`, `ViT-*`), and datasets (`officehome`, `office31`, `domainnet126`, `auto`).
- `mtda/data/`: dataset registry (`registry.py`), label-free target datasets & batch streams (`datasets.py`), and visual feature caching (`cache.py`).
- `mtda/models/`: backbone-agnostic frozen CLIP loader (`clip_loader.py`) and prompt generators (`prompts.py`).
- `mtda/engine/`: SPL loss (`spl.py`), cross-target teachers (`teachers.py`), E2H progressive scheduling (`schedule.py`), training steps (`training.py`), evaluation (`evaluate.py`), optional diagnostics (`diagnostics.py`), and unified run lifecycle (`runner.py`).
- `mtda/competitors/`: `DAPrompt` and `AD-CLIP` adapters supporting multi-dataset and RN50/RN101 backbones.
- `scripts/`: `run_matrix.py`, `summarize.py`, `setup_vlm_competitors.py`, plus `scripts/archive/` for legacy Office-Home analysis scripts.
- `archive/`: archived upstream CRPL entry points (`archive/upstream_crpl/`), legacy entry points (`archive/legacy_entrypoints/`), and follow-up provenance code (`archive/reliability_followup/`). The pre-cleanup Office-Home snapshot is tagged as `archive/officehome-v1`.
- Preserve bundled `clip_custom/`, `docs/`, and `reports/`. Keep datasets, pretrained weights, and `runs/` outside Git.

## Build, Test, and Development Commands

Use a Python environment with PyTorch, torchvision, and `requirements-mtda.txt`.

- `python -m pytest -q`: run synthetic regression tests without downloading data.
- `python train.py --help`: inspect unified single-run CLI options.
- `python scripts/run_matrix.py --help`: inspect multi-GPU experiment matrix runner.
- `python scripts/summarize.py --runs-dir runs --output-dir reports/summary`: aggregate completed runs by dataset and backbone.

## Coding Style & Naming Conventions

Use four-space indentation, `snake_case` for functions/modules, and `PascalCase` for classes. Keep tensor shapes and domain identities explicit. Prefer small modules and clear assertions.

## Testing & Contract Guidelines

Target training datasets (`UnlabeledImages`) must never expose class labels to trainers. Freeze CLIP (`requires_grad_(False)` + `.eval()`) and optimize only prompt/adapter parameters. Never select checkpoints using target accuracy; evaluate fixed final budgets across complete target datasets.
