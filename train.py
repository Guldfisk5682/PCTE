#!/usr/bin/env python3
"""Unified CLI for PCTE, SPL baselines (A/B/C), Source-Only, Zero-Shot, and VLM competitors."""

import argparse
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from mtda.competitors.experiment import COMPETITOR_METHODS
from mtda.data import DATASET_ALIASES
from mtda.engine import ALL_METHODS, TEACHER_GRAPHS


def build_parser():
    methods = [*ALL_METHODS, *COMPETITOR_METHODS]
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--method", choices=methods, default="R4")
    cli.add_argument("--dataset", choices=sorted(set(DATASET_ALIASES.values()) | {"auto"}), default="auto")
    cli.add_argument("--data-root", required=True)
    cli.add_argument("--list-dir", help="directory with DomainNet-126 *.txt image lists")
    cli.add_argument("--split", choices=["all", "train", "test"], default="all")
    cli.add_argument("--clip-checkpoint", required=True, help="path to .pt checkpoint or CLIP model name (e.g. RN50, RN101)")
    cli.add_argument("--source", help="source domain name (supports aliases)")
    cli.add_argument("--targets", nargs="+", help="optional target domain subset (method C requires 1)")
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--steps", type=int, default=1000, help="effective optimizer updates per domain branch")
    cli.add_argument("--batch-size", type=int, default=30)
    cli.add_argument("--m1", type=int, default=16)
    cli.add_argument("--m2", type=int, default=16)
    cli.add_argument("--learning-rate", type=float, default=0.003)
    cli.add_argument("--lambda-target", type=float, default=0.5)
    cli.add_argument("--ot-weight", type=float, default=0.5, help="OT clustering weight for --method CRPL (>= 0)")
    cli.add_argument("--damp-tau", type=float, default=0.6, help="pseudo-label confidence threshold for DAMP/CMKUDA")
    cli.add_argument("--damp-u", type=float, default=1.0, help="unsupervised pseudo-label weight for DAMP/CMKUDA")
    cli.add_argument("--damp-n-ctx", type=int, default=32, help="prompt context tokens for DAMP/CMKUDA")
    cli.add_argument("--damp-decoder-layers", type=int, default=6, help="ContextDecoder transformer layers for DAMP/CMKUDA")
    cli.add_argument("--adapter-dim", type=int, default=256, help="bottleneck dimension for PromptCoupledVisualAdapter in PCTE_A")
    cli.add_argument("--adapter-lr", type=float, default=0.001, help="learning rate for shared cross-modal module in PCTE_A/PCTE_B")
    cli.add_argument("--im-weight", type=float, default=0.3, help="target IM loss weight for PCTE_A/PCTE_B (>= 0)")
    cli.add_argument("--pseudo-weight", type=float, default=0.5, help="confidence-filtered pseudo-label CE weight for PCTE_A/PCTE_B (>= 0)")
    cli.add_argument("--pseudo-threshold", type=float, default=0.6, help="ensemble confidence threshold for pseudo-label CE in PCTE_A/PCTE_B")
    cli.add_argument("--pcte-decoder-layers", type=int, default=2, help="ContextDecoder transformer layers for PCTE_B")
    cli.add_argument("--pcte-prompt-variant", choices=["A", "B"], default="B", help="prompt sharing variant for PCTE_A/PCTE_B (A shared class vs B isolated)")
    cli.add_argument("--ind-weight", type=float, default=0.0, help="instance discrimination loss weight for PCTE_B (>= 0)")
    cli.add_argument("--self-mix-max", type=float, default=0.0, help="max entropy-gated self-bootstrap mixing weight in [0, 1] for PCTE_B")
    cli.add_argument("--self-mix-gamma", type=float, default=2.0, help="entropy attenuation rate for PCTE_B self-bootstrap mixing (>= 0)")
    cli.add_argument("--teacher-refresh-interval", type=int, default=0, help="refresh admitted teacher snapshots every N steps (0 disables)")
    cli.add_argument("--domain-prior", action="store_true", help="blend domain-aware static CLIP text prior into PCTE_B teacher ensemble")
    cli.add_argument("--run-tag", default=None, help="optional suffix appended to PCTE_A/PCTE_B output method label")
    cli.add_argument("--threshold", type=float, default=0.7)
    cli.add_argument("--beta", type=float, default=10.0)
    cli.add_argument("--refresh-interval", type=int, default=200)
    cli.add_argument("--admission-fractions", nargs="+", type=float, help="progressive admission fractions (auto-spaced by target count if omitted)")
    cli.add_argument("--teacher-graph", choices=TEACHER_GRAPHS, default="full", help="cross-target teacher topology: none (source only, no cross-target teachers), full (bidirectional), e2h (strict unidirectional), entropy_gate, ratio_gate, soft_asym, or gated_asym")
    cli.add_argument("--entropy-margin", type=float, default=0.1, help="max H(teacher)-H(student) tolerance for --teacher-graph entropy_gate")
    cli.add_argument("--entropy-ratio", type=float, default=1.5, help="max H(teacher)/H(student) ratio for --teacher-graph ratio_gate / gated_asym (>= 1.0)")
    cli.add_argument("--asym-alpha", type=float, default=3.0, help="exponential attenuation rate for --teacher-graph soft_asym / gated_asym (>= 0)")
    cli.add_argument("--max-norm-entropy", type=float, default=0.2, help="max H(teacher)/ln(K) threshold for reverse peers in --teacher-graph gated_asym ((0, 1])")
    cli.add_argument("--target-order", nargs="+", help="manual target difficulty order")
    cli.add_argument("--order-mode", choices=["auto", "zero_shot"], default="auto")
    cli.add_argument("--order-file", help="optional cached E2H order JSON path")
    cli.add_argument("--order-teacher-root", help="optional directory of pre-trained source_only checkpoints")
    cli.add_argument("--order-teacher-seed", type=int, default=42)
    cli.add_argument("--order-steps", type=int, help="override steps for inline source_only ordering probe")
    cli.add_argument("--prepare-order-only", action="store_true")
    cli.add_argument("--prepare-cache-only", action="store_true")
    cli.add_argument("--save-diagnostics", action="store_true", help="save snapshot predictions and full unlabeled inference bundles")
    cli.add_argument("--output-dir", default="runs")
    cli.add_argument("--cache-dir", default="runs/feature_cache")
    cli.add_argument("--adclip-repo", default="/home/tangxunchi/workspace/AD-CLIP")
    cli.add_argument("--daprompt-repo", default="/home/tangxunchi/workspace/DAPrompt")
    cli.add_argument("--text-microbatch", type=int, default=16)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--cpu-threads", type=int, default=4)
    cli.add_argument("--feature-batch-size", type=int, default=128)
    cli.add_argument("--eval-batch-size", type=int, default=512)
    cli.add_argument("--eval-every", type=int, default=None, help="evaluation interval (default: 0 for AD-CLIP, 200 otherwise)")
    cli.add_argument("--evaluation-limit", type=int, default=0, help="smoke-only cap for competitor eval samples")
    cli.add_argument("--log-every", type=int, default=100)
    cli.add_argument("--checkpoint-every", type=int, default=200)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--stop-after", type=int)
    return cli


def main():
    cli = build_parser()
    args = cli.parse_args()
    if not args.prepare_cache_only and not args.source:
        cli.error("--source is required unless --prepare-cache-only is passed")
    if args.eval_every is None:
        args.eval_every = 0 if args.method.startswith("ADCLIP") else 200
    positive_ints = (
        "steps", "batch_size", "m1", "m2", "refresh_interval", "cpu_threads",
        "feature_batch_size", "eval_batch_size", "log_every", "checkpoint_every", "text_microbatch",
        "damp_n_ctx", "damp_decoder_layers", "adapter_dim", "pcte_decoder_layers",
    )
    for name in positive_ints:
        if getattr(args, name) < 1:
            cli.error(f"--{name.replace('_', '-')} must be positive")
    if args.workers < 0 or args.eval_every < 0 or args.evaluation_limit < 0 or args.teacher_refresh_interval < 0:
        cli.error("workers, refresh, and evaluation intervals cannot be negative")
    if (
        args.learning_rate <= 0
        or args.adapter_lr <= 0
        or args.lambda_target < 0
        or args.ot_weight < 0
        or args.damp_u < 0
        or not 0.0 < args.damp_tau <= 1.0
        or args.im_weight < 0
        or args.pseudo_weight < 0
        or not 0.0 < args.pseudo_threshold <= 1.0
        or args.ind_weight < 0
        or not 0.0 <= args.self_mix_max <= 1.0
        or args.self_mix_gamma < 0
        or args.beta < 0
        or args.entropy_margin < 0
        or args.entropy_ratio < 1.0
        or args.asym_alpha < 0
        or not 0.0 < args.max_norm_entropy <= 1.0
        or not 0 < args.threshold <= 1
    ):
        cli.error("invalid learning rate, loss scale, OT/DAMP/PCTE-AB setting, beta, entropy gate/ratio/alpha/norm-entropy, or threshold")
    if args.stop_after is not None and args.stop_after < 1:
        cli.error("--stop-after must be positive")

    if args.method in COMPETITOR_METHODS:
        from mtda.competitors.experiment import run
        run(args)
    else:
        from mtda.engine import run_experiment
        run_experiment(args)


if __name__ == "__main__":
    main()
