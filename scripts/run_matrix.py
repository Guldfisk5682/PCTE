#!/usr/bin/env python3
"""Unified multi-GPU experiment matrix runner for any dataset, backbone, and method set."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from mtda.competitors.experiment import COMPETITOR_METHODS
from mtda.data import DATASET_ALIASES, resolve_dataset
from mtda.engine import ALL_METHODS, TEACHER_GRAPHS
from mtda.engine.runner import _method_label

ZONE = timezone(timedelta(hours=8))


def build_jobs(domains, methods, sources, seeds):
    jobs = []
    for seed in seeds:
        for method in methods:
            for source in sources:
                if method == "C":
                    for target in domains:
                        if target != source:
                            jobs.append((method, source, target, seed))
                else:
                    jobs.append((method, source, None, seed))
    return jobs


def main():
    all_choices = [*ALL_METHODS, *COMPETITOR_METHODS]
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", choices=sorted(set(DATASET_ALIASES.values()) | {"auto"}), default="auto")
    cli.add_argument("--data-root", required=True)
    cli.add_argument("--list-dir")
    cli.add_argument("--split", choices=["all", "train", "test"], default="all")
    cli.add_argument("--clip-checkpoint", required=True)
    cli.add_argument("--methods", nargs="+", choices=all_choices, default=["B", "R4"])
    cli.add_argument("--sources", nargs="+", help="subset of source domains (defaults to all domains in dataset)")
    cli.add_argument("--seeds", nargs="+", type=int, default=[42])
    cli.add_argument("--devices", nargs="+", default=["cuda:0"])
    cli.add_argument("--steps", type=int, default=1000)
    cli.add_argument("--batch-size", type=int, default=30)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--output-dir", default="runs")
    cli.add_argument("--cache-dir", default="runs/feature_cache")
    cli.add_argument("--adclip-repo", default="/home/tangxunchi/workspace/AD-CLIP")
    cli.add_argument("--daprompt-repo", default="/home/tangxunchi/workspace/DAPrompt")
    cli.add_argument("--order-mode", choices=["auto", "zero_shot"], default="auto")
    cli.add_argument("--order-teacher-root", help="optional directory of pre-trained source_only checkpoints")
    cli.add_argument("--teacher-graph", choices=TEACHER_GRAPHS, default="full")
    cli.add_argument("--entropy-margin", type=float, default=0.1)
    cli.add_argument("--entropy-ratio", type=float, default=1.5)
    cli.add_argument("--asym-alpha", type=float, default=3.0)
    cli.add_argument("--max-norm-entropy", type=float, default=0.2)
    cli.add_argument("--ot-weight", type=float, default=0.5)
    cli.add_argument("--damp-tau", type=float, default=0.6)
    cli.add_argument("--damp-u", type=float, default=1.0)
    cli.add_argument("--adapter-dim", type=int, default=256)
    cli.add_argument("--adapter-lr", type=float, default=0.001)
    cli.add_argument("--im-weight", type=float, default=0.3)
    cli.add_argument("--pseudo-weight", type=float, default=0.5)
    cli.add_argument("--pseudo-threshold", type=float, default=0.6)
    cli.add_argument("--pcte-decoder-layers", type=int, default=2)
    cli.add_argument("--pcte-prompt-variant", choices=["A", "B"], default="B")
    cli.add_argument("--ind-weight", type=float, default=0.0)
    cli.add_argument("--self-mix-max", type=float, default=0.0)
    cli.add_argument("--self-mix-gamma", type=float, default=2.0)
    cli.add_argument("--teacher-refresh-interval", type=int, default=0)
    cli.add_argument("--domain-prior", action="store_true")
    cli.add_argument("--run-tag", default=None)
    cli.add_argument("--eval-every", type=int, default=None)
    cli.add_argument("--save-diagnostics", action="store_true")
    cli.add_argument("--resume-failed", action="store_true")
    cli.add_argument("--dry-run", action="store_true")
    args = cli.parse_args()

    if len(set(args.devices)) != len(args.devices) or len(set(args.seeds)) != len(args.seeds):
        cli.error("devices and seeds must be unique")
    if (
        args.entropy_margin < 0
        or args.entropy_ratio < 1.0
        or args.asym_alpha < 0
        or not 0.0 < args.max_norm_entropy <= 1.0
        or args.ot_weight < 0
        or args.damp_u < 0
        or not 0.0 < args.damp_tau <= 1.0
        or args.adapter_dim < 1
        or args.pcte_decoder_layers < 1
        or args.adapter_lr <= 0
        or args.im_weight < 0
        or args.pseudo_weight < 0
        or not 0.0 < args.pseudo_threshold <= 1.0
        or args.ind_weight < 0
        or not 0.0 <= args.self_mix_max <= 1.0
        or args.self_mix_gamma < 0
        or args.teacher_refresh_interval < 0
    ):
        cli.error("invalid entropy gate/ratio/alpha/norm-entropy or OT/DAMP/PCTE-AB hyperparameter")
    if args.eval_every is not None and args.eval_every < 0:
        cli.error("--eval-every cannot be negative")

    resolved = resolve_dataset(args.data_root, dataset=args.dataset, list_dir=args.list_dir, split=args.split)
    sources = (
        [resolved.resolve_domain(s) for s in args.sources]
        if args.sources
        else list(resolved.domain_names)
    )
    if len(set(sources)) != len(sources):
        cli.error("sources must be unique")

    jobs = build_jobs(resolved.domain_names, args.methods, sources, args.seeds)
    if args.dry_run:
        print(json.dumps({"dataset": resolved.name, "domains": resolved.domain_names, "jobs": jobs}, indent=2))
        return

    common = [
        "--dataset", args.dataset,
        "--data-root", str(Path(args.data_root).resolve()),
        "--clip-checkpoint", args.clip_checkpoint,
        "--steps", str(args.steps),
        "--batch-size", str(args.batch_size),
        "--workers", str(args.workers),
        "--output-dir", args.output_dir,
        "--cache-dir", args.cache_dir,
        "--adclip-repo", args.adclip_repo,
        "--daprompt-repo", args.daprompt_repo,
        "--order-mode", args.order_mode,
        "--teacher-graph", args.teacher_graph,
        "--entropy-margin", str(args.entropy_margin),
        "--entropy-ratio", str(args.entropy_ratio),
        "--asym-alpha", str(args.asym_alpha),
        "--max-norm-entropy", str(args.max_norm_entropy),
        "--ot-weight", str(args.ot_weight),
        "--damp-tau", str(args.damp_tau),
        "--damp-u", str(args.damp_u),
        "--adapter-dim", str(args.adapter_dim),
        "--adapter-lr", str(args.adapter_lr),
        "--im-weight", str(args.im_weight),
        "--pseudo-weight", str(args.pseudo_weight),
        "--pseudo-threshold", str(args.pseudo_threshold),
        "--pcte-decoder-layers", str(args.pcte_decoder_layers),
        "--pcte-prompt-variant", args.pcte_prompt_variant,
        "--ind-weight", str(args.ind_weight),
        "--self-mix-max", str(args.self_mix_max),
        "--self-mix-gamma", str(args.self_mix_gamma),
        "--teacher-refresh-interval", str(args.teacher_refresh_interval),
    ]
    if args.domain_prior:
        common += ["--domain-prior"]
    if args.run_tag:
        common += ["--run-tag", args.run_tag]
    if args.list_dir:
        common += ["--list-dir", args.list_dir]
    if args.split != "all":
        common += ["--split", args.split]
    if args.order_teacher_root:
        common += ["--order-teacher-root", args.order_teacher_root]
    if args.eval_every is not None:
        common += ["--eval-every", str(args.eval_every)]
    if args.save_diagnostics:
        common += ["--save-diagnostics"]

    # Precompute frozen visual feature caches once up front
    if any(m not in COMPETITOR_METHODS for m in args.methods):
        subprocess.run(
            [sys.executable, str(PROJECT / "train.py"), *common, "--method", "R4",
             "--device", args.devices[0], "--prepare-cache-only"],
            cwd=PROJECT,
            check=True,
        )

    devices = queue.Queue()
    for dev in args.devices:
        devices.put(dev)
    lock = threading.Lock()
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    status_file = root / f"matrix_status_{resolved.name}.json"
    states = {}

    def record(key, **kwargs):
        with lock:
            states.setdefault(key, {}).update(kwargs)
            status_file.write_text(json.dumps({"dataset": resolved.name, "jobs": states}, indent=2) + "\n")

    def execute(job):
        method, source, target, seed = job
        label = _method_label(SimpleNamespace(
            method=method,
            teacher_graph=args.teacher_graph,
            entropy_margin=args.entropy_margin,
            entropy_ratio=args.entropy_ratio,
            asym_alpha=args.asym_alpha,
            max_norm_entropy=args.max_norm_entropy,
            run_tag=args.run_tag,
        ))
        key = f"{label}/{source}" + (f"->{target}" if target else "") + f"/seed_{seed}"
        device = devices.get()
        try:
            cmd = [
                sys.executable, str(PROJECT / "train.py"), *common,
                "--method", method, "--source", source, "--seed", str(seed), "--device", device,
            ]
            if target:
                cmd += ["--targets", target]
            if args.resume_failed:
                # Only pass --resume if checkpoint exists; train.py handles fresh vs completed
                pass
            record(key, state="running", device=device, started=datetime.now(ZONE).isoformat())
            print(f"START {key} on {device}", flush=True)
            tic = time.monotonic()
            proc = subprocess.run(cmd, cwd=PROJECT, capture_output=True, text=True)
            if proc.returncode != 0 and args.resume_failed and "requires --resume" in (proc.stderr + proc.stdout):
                proc = subprocess.run([*cmd, "--resume"], cwd=PROJECT, capture_output=True, text=True)
            elapsed = time.monotonic() - tic
            if proc.returncode == 0:
                record(key, state="complete", elapsed_seconds=elapsed)
                print(f"DONE {key} ({elapsed:.1f}s)", flush=True)
                return 0
            combined = proc.stdout + proc.stderr
            if "preserved" in combined:
                record(key, state="skipped_completed")
                print(f"SKIP {key}", flush=True)
                return 0
            record(key, state="failed", exit_code=proc.returncode, tail=combined[-1000:])
            print(f"FAILED {key}:\n{combined[-1500:]}", flush=True)
            return proc.returncode
        finally:
            devices.put(device)

    with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
        codes = list(pool.map(execute, jobs))
    if any(codes):
        raise SystemExit("Some matrix jobs failed; inspect matrix_status JSON.")
    print(f"COMPLETE: {len(jobs)} matrix jobs for {resolved.name}", flush=True)


if __name__ == "__main__":
    main()
