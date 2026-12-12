"""Unified experiment lifecycle for Zero-Shot, Source-Only, SPL (A/B/C), and PCTE (R0M..R6)."""

from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import torch

from mtda.data import BatchStream, build_visual_cache, resolve_dataset, resolve_domain
from mtda.models import (
    CoupledPCTEModel,
    MTDAPromptGenerator,
    PromptModel,
    SourcePredictor,
    SpatialPCTEModel,
    load_frozen_clip,
)
from mtda.utils import file_sha, git_head, implementation_digest, restore_rng, rng_state, seed_everything, write_json
from .cross_modal import (
    CoupledTeacherSnapshot,
    CrossModalBranchOptimizers,
    CrossModalTeacherRegistry,
    SpatialTeacherSnapshot,
    evaluate_coupled_targets,
    evaluate_spatial_pcte_targets,
    load_image_batch,
    pcte_a_step,
    pcte_b_step,
)
from .diagnostics import bank_diagnostics, full_inference
from .evaluate import evaluate_targets
from .schedule import MODES, VARIANTS, BudgetSchedule, difficulty_order
from .teachers import (
    SourceCentroidBank,
    TeacherRegistry,
    TeacherSnapshot,
    predict_cache,
    rebuild_target_bank,
)
from .training import (
    BranchOptimizers,
    controlled_step,
    crpl_step,
    freeze_target,
    source_parameters,
    source_step,
    train_step,
)

ENHANCED_METHODS = ("PCTE_A", "PCTE_B")
ALL_METHODS = ("zero_shot", "source_only", "A", "B", "C", "CRPL", *VARIANTS, *ENHANCED_METHODS)

SPL_HISTORY_FIELDS = [
    "step",
    "source_loss",
    "target_loss",
    "loss",
    "confidence",
    "observed_classes",
    "classes",
    "samples",
    "lr",
    "elapsed_seconds",
    "target_losses",
]

PCTE_HISTORY_FIELDS = (
    "source",
    "target",
    "variant",
    "seed",
    "step",
    "stage",
    "teacher_version",
    "source_ce",
    "target_spl",
    "total_loss",
    "lr",
    "source_lr",
    "source_update_count",
    "target_update_count",
    "optimizer_step_calls",
    "source_samples",
    "target_samples",
    "elapsed_seconds",
)


PCTE_AB_HISTORY_FIELDS = (
    "source",
    "method",
    "seed",
    "step",
    "teacher_version",
    "source_ce",
    "target_spl",
    "target_conf_ce",
    "target_im",
    "total_loss",
    "prompt_lr",
    "adapter_lr",
    "elapsed_seconds",
)


def append_event(path, record):
    with Path(path).open("a", buffering=1) as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_checkpoint(path, state):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def trim_history(csv_path, fields, max_step):
    if not Path(csv_path).exists():
        return
    with Path(csv_path).open() as handle:
        rows = [row for row in csv.DictReader(handle) if int(row["step"]) <= max_step]
    with Path(csv_path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def trim_jsonl_artifacts(root, step):
    for name in ("diagnostics.jsonl", "evaluations.jsonl", "events.jsonl"):
        path = root / name
        if path.exists():
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows if r["step"] <= step))
    for directory in ("inference", "bank_snapshots", "teacher_snapshots"):
        subdir = root / directory
        if subdir.exists():
            for path in subdir.glob("*.pt"):
                record = torch.load(path, map_location="cpu", weights_only=True)
                if record["step"] > step:
                    path.unlink()


def _stream_seed(seed, domain):
    return int.from_bytes(hashlib.sha256(f"{seed}:batch:{domain}".encode()).digest()[:8], "big") % (2**63)


def _record_environment(root, args, preprocess, backbone):
    import numpy as np
    import sys
    import torchvision

    env = {
        "python": sys.version,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "device": args.device,
        "gpu": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None,
        "backbone": backbone,
        "command": [sys.executable, *sys.argv],
        "cpu_threads": args.cpu_threads,
        "workers": args.workers,
        "feature_batch_size": args.feature_batch_size,
        "eval_batch_size": args.eval_batch_size,
        "preprocess": str(preprocess),
    }
    env_path = root / "environment.json"
    prior = []
    if env_path.exists():
        old = json.loads(env_path.read_text())
        prior = old.get("invocations", [old.get("command")] if "command" in old else [])
    env["invocations"] = [*prior, env["command"]]
    write_json(env_path, env)


def _build_caches(resolved, domains_to_load, clip_model, preprocess, cache_dir,
                  weight_sha, batch_size, workers, backbone):
    caches = {}
    for domain in domains_to_load:
        print(f"Loading frozen visual features: {domain} ({backbone})", flush=True)
        dataset = resolved.unlabeled_dataset(domain, preprocess)
        caches[domain] = build_visual_cache(
            dataset, domain, clip_model, cache_dir, weight_sha, batch_size, workers, backbone=backbone
        )
    return caches


def _resolve_targets(resolved, source, args):
    available = [d for d in resolved.domain_names if d != source]
    if getattr(args, "targets", None):
        targets = [resolve_domain(t, resolved.domain_names) for t in args.targets]
    else:
        targets = available
    if source in targets or len(set(targets)) != len(targets) or not targets:
        raise ValueError("targets must be nonempty, unique, and exclude source")
    if args.method == "C" and len(targets) != 1:
        raise ValueError("method C requires exactly one target via --targets")
    return targets


def _method_label(args):
    graph = getattr(args, "teacher_graph", "full")
    is_teacher_pcte = (args.method in VARIANTS and MODES[args.method] != "base") or args.method in ENHANCED_METHODS
    label = args.method
    if is_teacher_pcte and graph != "full":
        if graph == "entropy_gate":
            margin = getattr(args, "entropy_margin", 0.1)
            label = f"{args.method}_eg{margin:g}"
        elif graph == "ratio_gate":
            ratio = getattr(args, "entropy_ratio", 1.5)
            label = f"{args.method}_rg{ratio:g}"
        elif graph == "soft_asym":
            alpha = getattr(args, "asym_alpha", 3.0)
            label = f"{args.method}_sa{alpha:g}"
        elif graph == "gated_asym":
            alpha = getattr(args, "asym_alpha", 3.0)
            tau = getattr(args, "max_norm_entropy", 0.2)
            label = f"{args.method}_ga{alpha:g}_h{tau:g}"
        else:
            label = f"{args.method}_{graph}"
    tag = getattr(args, "run_tag", None)
    if tag and args.method in ENHANCED_METHODS:
        clean_tag = str(tag).strip().replace(" ", "_")
        if clean_tag:
            label = f"{label}_{clean_tag}"
    return label


def _run_dir(args, dataset_name, backbone, source, targets):
    base = Path(args.output_dir) / dataset_name / backbone.replace("/", "_").replace("@", "_") / _method_label(args)
    label = source.replace(" ", "_")
    if args.method == "C":
        label = f"{label}_to_{targets[0].replace(' ', '_')}"
    return base / label / f"seed_{args.seed}"


def _obtain_order(args, model, caches, source_cache, source_labels, source, target_caches,
                  weight_sha, dataset_name, backbone):
    manual = (
        [resolve_domain(d, target_caches) for d in args.target_order]
        if getattr(args, "target_order", None)
        else None
    )
    if manual is not None:
        return difficulty_order(target_caches, model.base_features, model.forward_source_text(),
                                model.scale, args.threshold, manual=manual)

    order_path = (
        Path(args.order_file)
        if getattr(args, "order_file", None)
        else Path(args.output_dir) / dataset_name / backbone.replace("/", "_").replace("@", "_") / "orders" / f"{source.replace(' ', '_')}_seed_{args.seed}.json"
    )
    order_mode = getattr(args, "order_mode", "auto")
    expected_common = {
        "source": source,
        "checkpoint_sha256": weight_sha,
        "order_mode": order_mode,
        "cache_fingerprints": {d: c.fingerprint for d, c in target_caches.items()},
    }
    if order_path.exists():
        record = json.loads(order_path.read_text())
        if all(record.get(k) == v for k, v in expected_common.items()):
            return record

    if order_mode == "zero_shot":
        with torch.no_grad():
            record = difficulty_order(target_caches, model.base_features, model.base_features,
                                      model.scale, args.threshold, manual=None)
        record.update({**expected_common, "order_source": "zero_shot"})
        write_json(order_path, record)
        return record

    # Check if an external completed source_only run checkpoint exists
    teacher_ckpt = None
    if getattr(args, "order_teacher_root", None):
        candidate = Path(args.order_teacher_root) / source.replace(" ", "_") / f"seed_{args.order_teacher_seed}" / "last.pt"
        if candidate.is_file():
            teacher_ckpt = candidate

    saved_class = model.prompts.class_context(source).detach().clone()
    saved_domain = model.prompts.domain_context(source).detach().clone()
    source_meta = {}
    try:
        if teacher_ckpt is not None:
            state = torch.load(teacher_ckpt, map_location="cpu", weights_only=False)
            if state["config"]["source"] != source or state["config"]["checkpoint_sha256"] != weight_sha:
                raise ValueError("ordering source-only teacher protocol mismatch")
            if state["config"]["classnames"] != list(model.prompts.classnames):
                raise ValueError("ordering source-only teacher class order mismatch")
            src_prompts = state["prompts"]
            class_key = "class_contexts.shared" if "class_contexts.shared" in src_prompts else f"class_contexts.{model.prompts.domain_keys[source]}"
            dom_key = f"domain_contexts.{model.prompts.domain_keys[source]}"
            with torch.no_grad():
                model.prompts.class_context(source).copy_(src_prompts[class_key])
                model.prompts.domain_context(source).copy_(src_prompts[dom_key])
            source_meta = {
                "order_source": "external_source_only",
                "ordering_teacher_checkpoint": str(teacher_ckpt.resolve()),
                "ordering_teacher_sha256": file_sha(teacher_ckpt),
            }
        else:
            # Lightweight in-memory source-only probe (never touches target prompts or target labels)
            probe_steps = getattr(args, "order_steps", None) or args.steps
            probe_params = source_parameters(model)
            probe_opt = torch.optim.AdamW(probe_params, lr=args.learning_rate, weight_decay=0.01)
            probe_sched = torch.optim.lr_scheduler.CosineAnnealingLR(probe_opt, T_max=probe_steps)
            probe_bank = SourceCentroidBank(len(model.prompts.classnames), source_cache.z_pre.shape[-1]).to(model.scale.device)
            probe_stream = BatchStream(source_cache.z_pre, args.batch_size, _stream_seed(args.seed, source), source_labels)
            for _ in range(probe_steps):
                source_step(model, probe_bank, probe_opt, probe_stream.next_batch())
                probe_sched.step()
            # Re-enable gradients on all prompt parameters before restoring initial weights
            model.prompts.requires_grad_(True)
            source_meta = {"order_source": "inline_source_only_probe", "order_probe_steps": probe_steps}

        with torch.no_grad():
            source_text = model.forward_source_text()
            record = difficulty_order(target_caches, model.base_features, source_text, model.scale, args.threshold)
    finally:
        with torch.no_grad():
            model.prompts.class_context(source).copy_(saved_class)
            model.prompts.domain_context(source).copy_(saved_domain)
        model.prompts.requires_grad_(True)

    record.update({**expected_common, **source_meta})
    write_json(order_path, record)
    return record


def run_experiment(args):
    from clip_custom import clip

    torch.set_num_threads(args.cpu_threads)
    seed_everything(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("requested CUDA device is unavailable")

    resolved = resolve_dataset(
        args.data_root,
        dataset=args.dataset,
        list_dir=getattr(args, "list_dir", None),
        split=getattr(args, "split", "all"),
    )
    source = resolved.resolve_domain(args.source or resolved.domain_names[0])
    targets = _resolve_targets(resolved, source, args)
    names = list(resolved.classnames)

    clip_model, preprocess, backbone, checkpoint, weight_sha = load_frozen_clip(args.clip_checkpoint, device=args.device)
    if args.prepare_cache_only:
        _build_caches(
            resolved, resolved.domain_names, clip_model, preprocess, args.cache_dir,
            weight_sha, args.feature_batch_size, args.workers, backbone,
        )
        print(json.dumps({"event": "cache_ready", "dataset": resolved.name, "backbone": backbone}), flush=True)
        return None

    domains_needed = [source] if args.method == "source_only" else [source, *targets]
    caches = _build_caches(
        resolved, domains_needed, clip_model, preprocess, args.cache_dir,
        weight_sha, args.feature_batch_size, args.workers, backbone,
    )

    root = _run_dir(args, resolved.name, backbone, source, targets)
    if (root / "metrics.json").exists():
        raise FileExistsError(f"completed run is preserved: {root}")
    if (root / "config.json").exists() and not args.resume:
        raise FileExistsError(f"existing run requires --resume: {root}")

    base_tokens = clip.tokenize([f"A photo of a {name.replace('_', ' ')}" for name in names]).to(args.device)
    if args.method in ENHANCED_METHODS:
        prompt_variant = str(getattr(args, "pcte_prompt_variant", "B"))
    elif args.method in VARIANTS:
        prompt_variant = "B"
    elif args.method in ("source_only", "zero_shot", "CRPL"):
        prompt_variant = "A"
    else:
        prompt_variant = args.method
    prompts = MTDAPromptGenerator(
        names, clip_model, clip.tokenize, source, targets, prompt_variant, args.seed, args.m1, args.m2
    ).to(args.device)
    if args.method == "PCTE_A":
        model = CoupledPCTEModel(
            clip_model,
            prompts,
            base_tokens,
            adapter_dim=int(getattr(args, "adapter_dim", 256)),
        ).to(args.device)
    elif args.method == "PCTE_B":
        model = SpatialPCTEModel(
            clip_model,
            prompts,
            base_tokens,
            decoder_layers=int(getattr(args, "pcte_decoder_layers", 2)),
            tokenize=clip.tokenize,
            use_domain_prior=bool(getattr(args, "domain_prior", False)),
        ).to(args.device)
    else:
        model = PromptModel(clip_model, prompts, base_tokens).to(args.device)

    # 1) Zero-Shot evaluation only
    if args.method == "zero_shot":
        root.mkdir(parents=True, exist_ok=True)
        _record_environment(root, args, preprocess, backbone)
        eval_caches = {d: caches[d] for d in targets}
        results = evaluate_targets(SourcePredictor(model), resolved, eval_caches, targets, args.eval_batch_size)
        for t in results:
            results[t]["accuracy"] = results[t]["zero_shot"]
        metrics = {
            "status": "complete",
            "method": "zero_shot",
            "dataset": resolved.name,
            "backbone": backbone,
            "source": source,
            "targets": results,
            "macro_accuracy": sum(r["accuracy"] for r in results.values()) / len(results),
            "checkpoint_sha256": weight_sha,
        }
        write_json(root / "metrics.json", metrics)
        print(json.dumps({"event": "complete", "run": str(root), "macro_accuracy": metrics["macro_accuracy"]}), flush=True)
        return root

    # 2) Source-Only training (never accesses target images until final evaluation)
    if args.method == "source_only":
        return _run_source_only(args, resolved, caches, model, clip_model, preprocess, backbone, checkpoint, weight_sha, source, targets, names, root)

    # 3) SPL Baselines (A / B / C) and CRPL (CVPR 2025)
    if args.method in ("A", "B", "C", "CRPL"):
        return _run_spl_baseline(args, resolved, caches, model, preprocess, backbone, checkpoint, weight_sha, source, targets, names, root)

    # 4) Cross-modal PCTE enhancements (PCTE_A / PCTE_B)
    if args.method in ENHANCED_METHODS:
        return _run_cross_modal_pcte(
            args, resolved, caches, model, preprocess, backbone, checkpoint, weight_sha, source, targets, names, root
        )

    # 5) PCTE & Controlled Variants (R0M, R1..R6)
    return _run_pcte(args, resolved, caches, model, preprocess, backbone, checkpoint, weight_sha, source, targets, names, root)


def _run_source_only(args, resolved, caches, model, clip_model, preprocess, backbone, checkpoint, weight_sha, source, targets, names, root):
    parameters = source_parameters(model)
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps)
    bank = SourceCentroidBank(len(names), caches[source].z_pre.shape[-1]).to(args.device)
    source_labels = resolved.labeled_dataset(source, preprocess).labels
    streams = {source: BatchStream(caches[source].z_pre, args.batch_size, _stream_seed(args.seed, source), source_labels)}
    config = {
        "method": "source_only",
        "dataset": resolved.name,
        "layout": resolved.layout,
        "backbone": backbone,
        "source": source,
        "targets": targets,
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "m1": args.m1,
        "m2": args.m2,
        "learning_rate": args.learning_rate,
        "optimizer": "AdamW",
        "weight_decay": 0.01,
        "scheduler": "cosine_per_update",
        "data_root": str(resolved.data_root),
        "clip_checkpoint": str(checkpoint),
        "checkpoint_sha256": weight_sha,
        "feature_fingerprints": {source: caches[source].fingerprint},
        "classnames": names,
        "precision": "float32",
        "target_training_ground_truth": False,
        "checkpoint_selection": "fixed final budget",
        "implementation_sha256": implementation_digest(),
        "upstream_sha": git_head(),
    }
    root.mkdir(parents=True, exist_ok=True)
    fields = ["step", "source_loss", "lr", "elapsed_seconds"]
    start_step, prior_elapsed = 0, 0.0
    if args.resume:
        saved = torch.load(root / "last.pt", map_location="cpu", weights_only=False)
        if saved["config"] != config:
            raise ValueError("resume configuration differs from saved checkpoint")
        model.prompts.load_state_dict(saved["prompts"])
        bank.load_state_dict(saved["bank"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        streams[source].load_state_dict(saved["streams"][source])
        restore_rng(saved["rng"])
        start_step, prior_elapsed = saved["step"], saved["elapsed_seconds"]
        trim_history(root / "history.csv", fields, start_step)
    else:
        write_json(root / "config.json", config)
    _record_environment(root, args, preprocess, backbone)

    stop = min(args.steps, args.stop_after) if args.stop_after else args.steps
    if stop < start_step:
        raise ValueError("stop-after precedes checkpoint")
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(args.device)
    started = time.monotonic()

    with (root / "history.csv").open("a", newline="", buffering=1) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if handle.tell() == 0:
            writer.writeheader()
        for step in range(start_step + 1, stop + 1):
            loss = source_step(model, bank, optimizer, streams[source].next_batch())
            scheduler.step()
            elapsed = prior_elapsed + time.monotonic() - started
            writer.writerow({"step": step, "source_loss": loss, "lr": optimizer.param_groups[0]["lr"], "elapsed_seconds": elapsed})
            if step == 1 or step % args.log_every == 0 or step == stop:
                print(json.dumps({"event": "progress", "method": "source_only", "source": source,
                                  "step": step, "total_steps": args.steps, "loss": loss, "elapsed_seconds": elapsed}), flush=True)
            if step % args.checkpoint_every == 0 or step == stop:
                save_checkpoint(root / "last.pt", {
                    "prompts": model.prompts.state_dict(), "bank": bank.state_dict(),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "streams": {source: streams[source].state_dict()}, "rng": rng_state(),
                    "step": step, "config": config, "elapsed_seconds": elapsed,
                })
    if stop != args.steps:
        print(json.dumps({"event": "paused", "step": stop, "run": str(root)}), flush=True)
        return root

    target_caches = _build_caches(
        resolved, targets, clip_model, preprocess, args.cache_dir,
        weight_sha, args.feature_batch_size, args.workers, backbone,
    )
    results = evaluate_targets(SourcePredictor(model), resolved, target_caches, targets, args.eval_batch_size)
    metrics = {
        "status": "complete",
        "step": stop,
        "config": config,
        "targets": results,
        "macro_accuracy": sum(v["accuracy"] for v in results.values()) / len(results),
        "training_seconds": prior_elapsed + time.monotonic() - started,
        "peak_memory_bytes": torch.cuda.max_memory_allocated(args.device) if args.device.startswith("cuda") else 0,
        "bank": bank.diagnostics(),
    }
    write_json(root / "metrics.json", metrics)
    print(json.dumps({"event": "complete", "run": str(root), "macro_accuracy": metrics["macro_accuracy"]}), flush=True)
    return root


def _run_spl_baseline(args, resolved, caches, model, preprocess, backbone, checkpoint, weight_sha, source, targets, names, root):
    optimizer = torch.optim.AdamW(model.prompts.parameters(), lr=args.learning_rate, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps)
    bank = SourceCentroidBank(len(names), caches[source].z_pre.shape[-1]).to(args.device)
    source_labels = resolved.labeled_dataset(source, preprocess).labels
    streams = {
        domain: BatchStream(
            caches[domain].z_pre, args.batch_size, _stream_seed(args.seed, domain),
            source_labels if domain == source else None,
        )
        for domain in [source, *targets]
    }
    config = {
        "method": args.method,
        "variant": args.method,
        "dataset": resolved.name,
        "layout": resolved.layout,
        "backbone": backbone,
        "source": source,
        "targets": targets,
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "m1": args.m1,
        "m2": args.m2,
        "learning_rate": args.learning_rate,
        "lambda_target": args.lambda_target,
        **({"ot_weight": getattr(args, "ot_weight", 0.5)} if args.method == "CRPL" else {}),
        "optimizer": "AdamW",
        "weight_decay": 0.01,
        "scheduler": "cosine_per_update",
        "data_root": str(resolved.data_root),
        "clip_checkpoint": str(checkpoint),
        "checkpoint_sha256": weight_sha,
        "feature_fingerprints": {d: c.fingerprint for d, c in caches.items()},
        "classnames": names,
        "precision": "float32",
        "target_training_ground_truth": False,
        "checkpoint_selection": "fixed final budget",
        "implementation_sha256": implementation_digest(),
        "upstream_sha": git_head(),
    }
    root.mkdir(parents=True, exist_ok=True)
    start_step, prior_elapsed = 0, 0.0
    if args.resume:
        saved = torch.load(root / "last.pt", map_location="cpu", weights_only=False)
        if saved["config"] != config:
            raise ValueError("resume configuration differs from saved checkpoint")
        model.prompts.load_state_dict(saved["prompts"])
        bank.load_state_dict(saved["bank"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        for d, s in streams.items():
            s.load_state_dict(saved["streams"][d])
        restore_rng(saved["rng"])
        start_step, prior_elapsed = saved["step"], saved["elapsed_seconds"]
        trim_history(root / "history.csv", SPL_HISTORY_FIELDS, start_step)
    else:
        write_json(root / "config.json", config)
    _record_environment(root, args, preprocess, backbone)

    stop = min(args.steps, args.stop_after) if args.stop_after else args.steps
    if stop < start_step:
        raise ValueError("stop-after precedes checkpoint")
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(args.device)
    started = time.monotonic()

    with (root / "history.csv").open("a", newline="", buffering=1) as handle:
        writer = csv.DictWriter(handle, fieldnames=SPL_HISTORY_FIELDS)
        if handle.tell() == 0:
            writer.writeheader()
        for step in range(start_step + 1, stop + 1):
            target_batch_dict = {d: streams[d].next_batch() for d in targets}
            if args.method == "CRPL":
                stats = crpl_step(
                    model, bank, optimizer, streams[source].next_batch(),
                    target_batch_dict, args.lambda_target, getattr(args, "ot_weight", 0.5),
                )
            else:
                stats = train_step(
                    model, bank, optimizer, streams[source].next_batch(),
                    target_batch_dict, args.lambda_target,
                )
            scheduler.step()
            elapsed = prior_elapsed + time.monotonic() - started
            writer.writerow({
                "step": step,
                "source_loss": stats["source_loss"],
                "target_loss": stats["target_loss"],
                "loss": stats["loss"],
                "confidence": stats["confidence"],
                "observed_classes": stats["observed_classes"],
                "classes": stats["classes"],
                "samples": stats["samples"],
                "lr": optimizer.param_groups[0]["lr"],
                "elapsed_seconds": elapsed,
                "target_losses": json.dumps(stats["target_losses"]),
            })
            if step == 1 or step % args.log_every == 0 or step == stop:
                log_payload = {
                    "event": "progress", "method": args.method, "source": source,
                    "step": step, "total_steps": args.steps, "loss": stats["loss"], "elapsed_seconds": elapsed,
                }
                if "ot_loss" in stats:
                    log_payload["ot_loss"] = stats["ot_loss"]
                print(json.dumps(log_payload), flush=True)
            if step % args.checkpoint_every == 0 or step == stop:
                save_checkpoint(root / "last.pt", {
                    "prompts": model.prompts.state_dict(), "bank": bank.state_dict(),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "streams": {d: s.state_dict() for d, s in streams.items()}, "rng": rng_state(),
                    "step": step, "config": config, "elapsed_seconds": elapsed,
                })
    if stop != args.steps:
        print(json.dumps({"event": "paused", "step": stop, "run": str(root)}), flush=True)
        return root

    results = evaluate_targets(model, resolved, caches, targets, args.eval_batch_size)
    metrics = {
        "status": "complete",
        "step": stop,
        "config": config,
        "targets": results,
        "macro_accuracy": sum(v["accuracy"] for v in results.values()) / len(results),
        "training_seconds": prior_elapsed + time.monotonic() - started,
        "peak_memory_bytes": torch.cuda.max_memory_allocated(args.device) if args.device.startswith("cuda") else 0,
        "bank": bank.diagnostics(),
    }
    write_json(root / "metrics.json", metrics)
    print(json.dumps({"event": "complete", "run": str(root), "macro_accuracy": metrics["macro_accuracy"]}), flush=True)
    return root


def _run_pcte(args, resolved, caches, model, preprocess, backbone, checkpoint, weight_sha, source, targets, names, root):
    target_caches = {d: caches[d] for d in targets}
    source_labels = resolved.labeled_dataset(source, preprocess).labels
    order = _obtain_order(
        args, model, caches, caches[source], source_labels, source, target_caches,
        weight_sha, resolved.name, backbone,
    )
    if args.prepare_order_only:
        print(json.dumps({"event": "order_ready", "source": source, **order}), flush=True)
        return None

    fractions = tuple(args.admission_fractions) if getattr(args, "admission_fractions", None) else None
    schedule = BudgetSchedule(args.method, tuple(order["order"]), args.steps, fractions, args.refresh_interval)
    streams = {
        domain: BatchStream(
            caches[domain].z_pre, args.batch_size, _stream_seed(args.seed, domain),
            source_labels if domain == source else None,
        )
        for domain in [source, *targets]
    }
    source_bank = SourceCentroidBank(len(names), caches[source].z_pre.shape[-1]).to(args.device)
    teacher_graph = getattr(args, "teacher_graph", "full")
    entropy_margin = getattr(args, "entropy_margin", 0.1)
    entropy_ratio = getattr(args, "entropy_ratio", 1.5)
    asym_alpha = getattr(args, "asym_alpha", 3.0)
    max_norm_entropy = getattr(args, "max_norm_entropy", 0.2)
    order_entropies = {d: s["mean_entropy"] for d, s in order["statistics"].items()}
    registry = TeacherRegistry(
        targets,
        len(names),
        caches[source].z_pre.shape[-1],
        args.device,
        teacher_graph=teacher_graph,
        order=order["order"],
        entropies=order_entropies,
        entropy_margin=entropy_margin,
        entropy_ratio=entropy_ratio,
        asym_alpha=asym_alpha,
        max_norm_entropy=max_norm_entropy,
    )
    branches = BranchOptimizers(model, args.steps, args.learning_rate)

    config = {
        "method": _method_label(args),
        "variant": args.method,
        "teacher_graph": teacher_graph,
        "entropy_margin": entropy_margin if teacher_graph == "entropy_gate" else None,
        "entropy_ratio": entropy_ratio if teacher_graph == "ratio_gate" else None,
        "asym_alpha": asym_alpha if teacher_graph in ("soft_asym", "gated_asym") else None,
        "max_norm_entropy": max_norm_entropy if teacher_graph == "gated_asym" else None,
        "dataset": resolved.name,
        "layout": resolved.layout,
        "backbone": backbone,
        "prompt_variant": "B",
        "source": source,
        "targets": targets,
        "seed": args.seed,
        "steps": args.steps,
        "global_steps": schedule.total_steps,
        "batch_size": args.batch_size,
        "m1": args.m1,
        "m2": args.m2,
        "learning_rate": args.learning_rate,
        "lambda_target": args.lambda_target,
        "target_gradient_scale": args.lambda_target / len(targets),
        "optimizer": "AdamW per independent branch",
        "weight_decay": 0.01,
        "scheduler": "cosine per branch effective update",
        "threshold": args.threshold,
        "beta": args.beta,
        "refresh_interval": args.refresh_interval,
        "admission_fractions": list(schedule.admission_fractions),
        "admission_steps": list(schedule.admission_steps),
        "domain_order": order,
        "teacher_mode": MODES[args.method],
        "data_root": str(resolved.data_root),
        "clip_checkpoint": str(checkpoint),
        "checkpoint_sha256": weight_sha,
        "feature_fingerprints": {d: c.fingerprint for d, c in caches.items()},
        "classnames": names,
        "precision": "float32",
        "target_training_ground_truth": False,
        "checkpoint_selection": "fixed final budget",
        "implementation_sha256": implementation_digest(),
        "upstream_sha": git_head(),
    }
    root.mkdir(parents=True, exist_ok=True)
    if args.save_diagnostics:
        for name in ("inference", "bank_snapshots", "teacher_snapshots"):
            (root / name).mkdir(exist_ok=True)

    start_step, prior_elapsed, frozen = 0, 0.0, []
    if args.resume:
        state = torch.load(root / "last.pt", map_location="cpu", weights_only=False)
        if state["config"] != config:
            raise ValueError("resume configuration differs from checkpoint")
        model.prompts.load_state_dict(state["prompts"])
        source_bank.load_state_dict(state["source_bank"])
        registry.load_state_dict(state["registry"], model.scale.device)
        branches.load_state_dict(state["branches"])
        for domain, stream in streams.items():
            stream.load_state_dict(state["streams"][domain])
        for domain in state["frozen_targets"]:
            freeze_target(model, domain)
        restore_rng(state["rng"])
        start_step, prior_elapsed, frozen = state["step"], state["elapsed_seconds"], state["frozen_targets"]
        trim_history(root / "history.csv", PCTE_HISTORY_FIELDS, start_step)
        trim_jsonl_artifacts(root, start_step)
    else:
        write_json(root / "config.json", config)
    _record_environment(root, args, preprocess, backbone)

    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(args.device)
        torch.cuda.synchronize(args.device)
    started = time.monotonic()

    def elapsed():
        return prior_elapsed + time.monotonic() - started

    def envelope(step, event, target=None):
        return {
            "source": source,
            "target": target,
            "variant": args.method,
            "seed": args.seed,
            "step": step,
            "stage": schedule.stage(max(1, min(step, schedule.total_steps))),
            "event": event,
            "teacher_version": {
                "Source": f"source_update_{branches.updates[source]}",
                **{d: s.version for d, s in registry.snapshots.items()},
            },
        }

    def diagnose(step, event, stage_override=None):
        prefix = envelope(step, event)
        if stage_override is not None:
            prefix["stage"] = stage_override
        if args.save_diagnostics:
            summaries, bundle = full_inference(
                model, target_caches, source_bank, registry, MODES[args.method],
                args.beta, args.threshold, args.eval_batch_size,
            )
            torch.save({**prefix, "domains": bundle}, root / "inference" / f"{step:06d}_{event}.pt")
            for domain, record in summaries.items():
                append_event(root / "diagnostics.jsonl", {
                    **prefix, "target": domain, **record,
                    "source_bank": {**source_bank.diagnostics(), "class_counts": source_bank.running_count.cpu().tolist()},
                    "effective_updates": dict(branches.updates),
                })
        evaluation = evaluate_targets(model, resolved, target_caches, targets, args.eval_batch_size)
        append_event(root / "evaluations.jsonl", {
            **prefix, "targets": evaluation, "effective_updates": dict(branches.updates), "elapsed_seconds": elapsed(),
        })

    def admit_or_refresh(domain, step, event):
        tic = time.monotonic()
        snapshot = TeacherSnapshot.capture(model, domain, step)
        previous_bank = registry.bank.details.get(domain)
        record = {
            **envelope(step, event, domain),
            "new_teacher_version": snapshot.version,
            "reference_teachers_for_each_target": {d: ["Source", *registry.references(d)] for d in targets},
        }
        if MODES[args.method] == "distance":
            candidate = rebuild_target_bank(
                target_caches[domain], snapshot, model.scale, len(names), args.threshold, args.eval_batch_size
            )
            if args.save_diagnostics:
                record.update(bank_diagnostics(candidate, previous_bank))
                torch.save({**envelope(step, event, domain), "bank": candidate, "snapshot": snapshot.state_dict()},
                           root / "bank_snapshots" / f"{step:06d}_{event}_{domain.replace(' ', '_')}.pt")
        else:
            candidate = None
        if args.save_diagnostics:
            own = (
                {"prediction": candidate["prediction"], "confidence": candidate["confidence"]}
                if candidate is not None
                else predict_cache(target_caches[domain], snapshot.text, model.scale, args.eval_batch_size)
            )
            torch.save({**envelope(step, event, domain), "snapshot": snapshot.state_dict(), "prediction": own},
                       root / "teacher_snapshots" / f"{step:06d}_{event}_{domain.replace(' ', '_')}.pt")
        registry.commit(snapshot, candidate)
        if teacher_graph in ("soft_asym", "gated_asym"):
            record["teacher_weights_for_each_target"] = {
                d: {
                    dom: float(w)
                    for dom, w in zip(
                        ["Source", *registry.references(d)],
                        registry.teacher_weights(d, registry.references(d)).tolist(),
                    )
                }
                for d in targets
            }
        record["refresh_seconds"] = time.monotonic() - tic
        record["teacher_version"] = envelope(step, event)["teacher_version"]
        append_event(root / "events.jsonl", record)

    if start_step == 0:
        diagnose(0, "initial")
        append_event(root / "events.jsonl", {**envelope(0, "order"), "domain_order": order})

    stop = min(schedule.total_steps, args.stop_after) if args.stop_after else schedule.total_steps
    if stop < start_step:
        raise ValueError("stop-after precedes checkpoint")

    with (root / "history.csv").open("a", newline="", buffering=1) as handle:
        writer = csv.DictWriter(handle, fieldnames=PCTE_HISTORY_FIELDS)
        if handle.tell() == 0:
            writer.writeheader()
        for step in range(start_step + 1, stop + 1):
            if schedule.sequential and (step - 1) % args.steps == 0:
                if step > 1:
                    diagnose(step - 1, f"stage_{schedule.stage(step)}_start", schedule.stage(step))
                append_event(root / "events.jsonl", {
                    **envelope(step, "stage_start", schedule.active_targets(step)[0]),
                    "stage_start_step": step,
                    "stage_end_step": step + args.steps - 1,
                    "reference_teachers": ["Source", *registry.references(schedule.active_targets(step)[0])],
                })
            teacher_versions = envelope(step, "update")["teacher_version"]
            active = schedule.active_targets(step) if schedule.sequential else tuple(targets)
            result = controlled_step(
                model, source_bank, registry, branches,
                streams[source].next_batch() if schedule.update_source(step) else None,
                {d: streams[d].next_batch() for d in active},
                MODES[args.method], args.beta, args.lambda_target, collect_diagnostics=False,
            )
            for domain in active:
                writer.writerow({
                    "source": source,
                    "target": domain,
                    "variant": args.method,
                    "seed": args.seed,
                    "step": step,
                    "stage": schedule.stage(step),
                    "teacher_version": json.dumps(teacher_versions),
                    "source_ce": result["source_ce"],
                    "target_spl": result["target_spl"][domain],
                    "total_loss": result["total_loss"],
                    "lr": branches.optimizers[domain].param_groups[0]["lr"],
                    "source_lr": branches.optimizers[source].param_groups[0]["lr"],
                    "source_update_count": branches.updates[source],
                    "target_update_count": branches.updates[domain],
                    "optimizer_step_calls": branches.step_calls,
                    "source_samples": branches.samples[source],
                    "target_samples": branches.samples[domain],
                    "elapsed_seconds": elapsed(),
                })
            admissions = schedule.admissions(step)
            refreshes = tuple(
                d for d in targets
                if args.method == "R6" and step % args.refresh_interval == 0
                and d in registry.snapshots and d not in admissions
            )
            if admissions or refreshes:
                if args.eval_every > 0 and args.save_diagnostics:
                    diagnose(step, "pre_teacher_change")
                for domain in admissions:
                    admit_or_refresh(domain, step, "admission")
                for domain in refreshes:
                    admit_or_refresh(domain, step, "refresh")
                if args.eval_every > 0 and args.save_diagnostics:
                    diagnose(step, "post_teacher_change")
            if schedule.stage_end(step):
                domain = schedule.active_targets(step)[0]
                freeze_target(model, domain)
                frozen.append(domain)
                diagnose(step, "stage_end")
                append_event(root / "events.jsonl", {**envelope(step, "stage_end", domain), "effective_updates": dict(branches.updates)})
            elif step == schedule.total_steps or (args.eval_every > 0 and step % args.eval_every == 0):
                diagnose(step, "final" if step == schedule.total_steps else "interval")
            if step == 20 or step % args.log_every == 0 or step == stop:
                print(json.dumps({
                    "event": "progress", "method": args.method, "dataset": resolved.name, "backbone": backbone,
                    "source": source, "step": step, "total_steps": schedule.total_steps,
                    "elapsed_seconds": elapsed(), "effective_updates": branches.updates,
                }), flush=True)
            if step % args.checkpoint_every == 0 or schedule.stage_end(step) or admissions or refreshes or step == stop:
                save_checkpoint(root / "last.pt", {
                    "prompts": model.prompts.state_dict(), "source_bank": source_bank.state_dict(),
                    "registry": registry.state_dict(), "branches": branches.state_dict(),
                    "streams": {d: s.state_dict() for d, s in streams.items()}, "step": step,
                    "config": config, "elapsed_seconds": elapsed(), "frozen_targets": list(frozen), "rng": rng_state(),
                })

    if stop == schedule.total_steps:
        state = torch.load(root / "last.pt", map_location="cpu", weights_only=False)
        model.prompts.load_state_dict(state["prompts"])
        results = evaluate_targets(model, resolved, target_caches, targets, args.eval_batch_size)
        if any(count != args.steps for count in branches.updates.values()):
            raise AssertionError("effective source/target budgets differ from contract")
        metrics = {
            "status": "complete",
            "config": config,
            "step": stop,
            "targets": results,
            "macro_accuracy": sum(r["accuracy"] for r in results.values()) / len(results),
            "effective_updates": branches.updates,
            "sample_exposures": branches.samples,
            "global_steps": stop,
            "optimizer_step_calls": branches.step_calls,
            "training_seconds": elapsed(),
            "peak_memory_bytes": torch.cuda.max_memory_allocated(args.device) if args.device.startswith("cuda") else 0,
            "source_bank": source_bank.diagnostics(),
        }
        write_json(root / "metrics.json", metrics)
        print(json.dumps({"event": "complete", "run": str(root), "macro_accuracy": metrics["macro_accuracy"]}), flush=True)
    else:
        print(json.dumps({"event": "paused", "step": stop, "run": str(root)}), flush=True)
    return root


def _run_cross_modal_pcte(
    args, resolved, caches, model, preprocess, backbone, checkpoint, weight_sha, source, targets, names, root
):
    is_spatial = args.method == "PCTE_B"
    target_caches = {d: caches[d] for d in targets}
    source_labels = resolved.labeled_dataset(source, preprocess).labels
    order = _obtain_order(
        args, model, caches, caches[source], source_labels, source, target_caches,
        weight_sha, resolved.name, backbone,
    )
    if args.prepare_order_only:
        print(json.dumps({"event": "order_ready", "source": source, **order}), flush=True)
        return None

    fractions = tuple(args.admission_fractions) if getattr(args, "admission_fractions", None) else None
    schedule = BudgetSchedule("R4", tuple(order["order"]), args.steps, fractions, args.refresh_interval)
    if is_spatial:
        datasets = {d: resolved.unlabeled_dataset(d, preprocess) for d in [source, *targets]}
        streams = {
            domain: BatchStream(
                torch.arange(len(datasets[domain]))[:, None],
                args.batch_size,
                _stream_seed(args.seed, domain),
                source_labels if domain == source else None,
            )
            for domain in [source, *targets]
        }
        shared_params = model.decoder_parameters()
        snapshot_cls = SpatialTeacherSnapshot
    else:
        datasets = None
        streams = {
            domain: BatchStream(
                caches[domain].z_pre,
                args.batch_size,
                _stream_seed(args.seed, domain),
                source_labels if domain == source else None,
            )
            for domain in [source, *targets]
        }
        shared_params = model.adapter_parameters()
        snapshot_cls = CoupledTeacherSnapshot

    source_bank = SourceCentroidBank(len(names), caches[source].z_pre.shape[-1]).to(args.device)
    teacher_graph = getattr(args, "teacher_graph", "full")
    entropy_margin = getattr(args, "entropy_margin", 0.1)
    entropy_ratio = getattr(args, "entropy_ratio", 1.5)
    asym_alpha = getattr(args, "asym_alpha", 3.0)
    max_norm_entropy = getattr(args, "max_norm_entropy", 0.2)
    adapter_dim = int(getattr(args, "adapter_dim", 256))
    pcte_decoder_layers = int(getattr(args, "pcte_decoder_layers", 2))
    adapter_lr = float(getattr(args, "adapter_lr", 0.001))
    im_weight = float(getattr(args, "im_weight", 0.3))
    pseudo_weight = float(getattr(args, "pseudo_weight", 0.5))
    pseudo_threshold = float(getattr(args, "pseudo_threshold", 0.6))
    ind_weight = float(getattr(args, "ind_weight", 0.0))
    self_mix_max = float(getattr(args, "self_mix_max", 0.0))
    self_mix_gamma = float(getattr(args, "self_mix_gamma", 2.0))
    teacher_refresh_interval = int(getattr(args, "teacher_refresh_interval", 0))
    domain_prior = bool(getattr(args, "domain_prior", False))
    run_tag = getattr(args, "run_tag", None)
    eval_limit = int(getattr(args, "evaluation_limit", 0))

    order_entropies = {d: s["mean_entropy"] for d, s in order["statistics"].items()}
    registry = CrossModalTeacherRegistry(
        snapshot_cls,
        targets,
        len(names),
        caches[source].z_pre.shape[-1],
        args.device,
        teacher_graph=teacher_graph,
        order=order["order"],
        entropies=order_entropies,
        entropy_margin=entropy_margin,
        entropy_ratio=entropy_ratio,
        asym_alpha=asym_alpha,
        max_norm_entropy=max_norm_entropy,
    )
    branches = CrossModalBranchOptimizers(
        model,
        shared_params,
        args.steps,
        learning_rate=args.learning_rate,
        adapter_lr=adapter_lr,
    )
    learnable_parameters = sum(p.numel() for p in [*model.prompts.parameters(), *shared_params])

    config = {
        "method": _method_label(args),
        "variant": args.method,
        "teacher_graph": teacher_graph,
        "entropy_margin": entropy_margin if teacher_graph == "entropy_gate" else None,
        "entropy_ratio": entropy_ratio if teacher_graph == "ratio_gate" else None,
        "asym_alpha": asym_alpha if teacher_graph in ("soft_asym", "gated_asym") else None,
        "max_norm_entropy": max_norm_entropy if teacher_graph == "gated_asym" else None,
        "dataset": resolved.name,
        "layout": resolved.layout,
        "backbone": backbone,
        "prompt_variant": model.prompts.variant,
        "source": source,
        "targets": targets,
        "seed": args.seed,
        "steps": args.steps,
        "global_steps": schedule.total_steps,
        "batch_size": args.batch_size,
        "m1": args.m1,
        "m2": args.m2,
        "learning_rate": args.learning_rate,
        "adapter_lr": adapter_lr,
        "adapter_dim": None if is_spatial else adapter_dim,
        "pcte_decoder_layers": pcte_decoder_layers if is_spatial else None,
        "lambda_target": args.lambda_target,
        "im_weight": im_weight,
        "pseudo_weight": pseudo_weight,
        "pseudo_threshold": pseudo_threshold,
        "ind_weight": ind_weight if is_spatial else 0.0,
        "self_mix_max": self_mix_max if is_spatial else 0.0,
        "self_mix_gamma": self_mix_gamma if is_spatial else None,
        "teacher_refresh_interval": teacher_refresh_interval,
        "domain_prior": domain_prior if is_spatial else False,
        "run_tag": run_tag,
        "target_gradient_scale": 1.0 / len(targets),
        "optimizer": "AdamW per branch + warmup-cosine shared cross-modal AdamW",
        "weight_decay": 0.01,
        "threshold": args.threshold,
        "admission_fractions": list(schedule.admission_fractions),
        "admission_steps": list(schedule.admission_steps),
        "domain_order": order,
        "data_root": str(resolved.data_root),
        "clip_checkpoint": str(checkpoint),
        "checkpoint_sha256": weight_sha,
        "feature_fingerprints": {d: c.fingerprint for d, c in caches.items()},
        "classnames": names,
        "precision": "float32",
        "target_training_ground_truth": False,
        "checkpoint_selection": "fixed final budget",
        "evaluation_limit": eval_limit,
        "learnable_parameters": learnable_parameters,
        "implementation_sha256": implementation_digest(),
        "upstream_sha": git_head(),
    }
    root.mkdir(parents=True, exist_ok=True)

    start_step, prior_elapsed = 0, 0.0
    if args.resume:
        state = torch.load(root / "last.pt", map_location="cpu", weights_only=False)
        if state["config"] != config:
            raise ValueError("resume configuration differs from checkpoint")
        model.prompts.load_state_dict(state["prompts"])
        if is_spatial:
            model.load_decoder_state_dict(state["shared_module"])
        else:
            model.visual_adapter.load_state_dict(state["shared_module"])
        source_bank.load_state_dict(state["source_bank"])
        registry.load_state_dict(state["registry"], model.scale.device)
        branches.load_state_dict(state["branches"])
        for domain, stream in streams.items():
            stream.load_state_dict(state["streams"][domain])
        restore_rng(state["rng"])
        start_step, prior_elapsed = state["step"], state["elapsed_seconds"]
        trim_history(root / "history.csv", PCTE_AB_HISTORY_FIELDS, start_step)
        trim_jsonl_artifacts(root, start_step)
    else:
        write_json(root / "config.json", config)
    _record_environment(root, args, preprocess, backbone)

    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)
        torch.cuda.synchronize(args.device)
    started = time.monotonic()

    def elapsed():
        return prior_elapsed + time.monotonic() - started

    def teacher_versions_dict():
        return {
            "Source": f"source_update_{branches.update_counts[source]}",
            **{d: s.version for d, s in registry.snapshots.items()},
        }

    def diagnose(step, event):
        if is_spatial:
            evaluation, predictions = evaluate_spatial_pcte_targets(
                model, resolved, datasets, targets, args.eval_batch_size, args.workers, limit=eval_limit
            )
        else:
            evaluation, predictions = evaluate_coupled_targets(
                model, resolved, target_caches, targets, args.eval_batch_size, limit=eval_limit
            )
        append_event(root / "evaluations.jsonl", {
            "source": source,
            "variant": args.method,
            "seed": args.seed,
            "step": step,
            "event": event,
            "teacher_version": teacher_versions_dict(),
            "targets": evaluation,
            "effective_updates": dict(branches.update_counts),
            "elapsed_seconds": elapsed(),
        })
        return evaluation, predictions

    def admit_teacher(domain, step, event="admission"):
        tic = time.monotonic()
        snapshot = snapshot_cls.capture(model, domain, step)
        registry.commit(snapshot, None)
        record = {
            "source": source,
            "target": domain,
            "variant": args.method,
            "seed": args.seed,
            "step": step,
            "event": event,
            "new_teacher_version": snapshot.version,
            "reference_teachers_for_each_target": {d: ["Source", *registry.references(d)] for d in targets},
            "refresh_seconds": time.monotonic() - tic,
            "teacher_version": teacher_versions_dict(),
        }
        append_event(root / "events.jsonl", record)

    if start_step == 0:
        if args.eval_every > 0:
            diagnose(0, "initial")
        append_event(root / "events.jsonl", {
            "source": source,
            "variant": args.method,
            "seed": args.seed,
            "step": 0,
            "event": "order",
            "domain_order": order,
        })

    stop = min(schedule.total_steps, args.stop_after) if args.stop_after else schedule.total_steps
    if stop < start_step:
        raise ValueError("stop-after precedes checkpoint")

    executor = ThreadPoolExecutor(max_workers=args.workers) if (is_spatial and args.workers > 0) else None
    try:
        with (root / "history.csv").open("a", newline="", buffering=1) as handle:
            writer = csv.DictWriter(handle, fieldnames=PCTE_AB_HISTORY_FIELDS)
            if handle.tell() == 0:
                writer.writeheader()
            for step in range(start_step + 1, stop + 1):
                versions = teacher_versions_dict()
                if is_spatial:
                    src_idx, src_labels_batch = streams[source].next_batch()
                    src_imgs = load_image_batch(datasets[source], src_idx.flatten().tolist(), executor).to(args.device)
                    src_spatial = model.encode_spatial(src_imgs)
                    tgt_spatial = {
                        d: model.encode_spatial(
                            load_image_batch(
                                datasets[d], streams[d].next_batch().flatten().tolist(), executor
                            ).to(args.device)
                        )
                        for d in targets
                    }
                    result = pcte_b_step(
                        model,
                        source_bank,
                        registry,
                        branches,
                        src_spatial,
                        src_labels_batch.to(args.device),
                        tgt_spatial,
                        lambda_target=args.lambda_target,
                        pseudo_weight=pseudo_weight,
                        pseudo_threshold=pseudo_threshold,
                        im_weight=im_weight,
                        step=step,
                        total_steps=schedule.total_steps,
                        ind_weight=ind_weight,
                        self_mix_max=self_mix_max,
                        self_mix_gamma=self_mix_gamma,
                    )
                else:
                    result = pcte_a_step(
                        model,
                        source_bank,
                        registry,
                        branches,
                        streams[source].next_batch(),
                        {d: streams[d].next_batch() for d in targets},
                        lambda_target=args.lambda_target,
                        pseudo_weight=pseudo_weight,
                        pseudo_threshold=pseudo_threshold,
                        im_weight=im_weight,
                    )
                writer.writerow({
                    "source": source,
                    "method": _method_label(args),
                    "seed": args.seed,
                    "step": step,
                    "teacher_version": json.dumps(versions),
                    "source_ce": result["source_ce"],
                    "target_spl": json.dumps(result["target_spl"]),
                    "target_conf_ce": json.dumps(result["target_conf_ce"]),
                    "target_im": json.dumps(result["target_im"]),
                    "total_loss": result["total_loss"],
                    "prompt_lr": branches.optimizers[source].param_groups[0]["lr"],
                    "adapter_lr": branches.shared_lr,
                    "elapsed_seconds": elapsed(),
                })
                admissions = schedule.admissions(step)
                refreshes = (
                    tuple(
                        d for d in targets
                        if d in registry.snapshots and d not in admissions
                    )
                    if teacher_refresh_interval > 0 and step % teacher_refresh_interval == 0
                    else ()
                )
                for domain in admissions:
                    admit_teacher(domain, step, event="admission")
                for domain in refreshes:
                    admit_teacher(domain, step, event="refresh")
                if args.eval_every > 0 and step % args.eval_every == 0 and step != schedule.total_steps:
                    diagnose(step, "interval")
                if step == 20 or step % args.log_every == 0 or step == stop:
                    print(json.dumps({
                        "event": "progress",
                        "method": _method_label(args),
                        "dataset": resolved.name,
                        "backbone": backbone,
                        "source": source,
                        "step": step,
                        "total_steps": schedule.total_steps,
                        "elapsed_seconds": elapsed(),
                        "total_loss": result["total_loss"],
                    }), flush=True)
                if step % args.checkpoint_every == 0 or admissions or refreshes or step == stop:
                    shared_state = model.decoder_state_dict() if is_spatial else model.visual_adapter.state_dict()
                    save_checkpoint(root / "last.pt", {
                        "prompts": model.prompts.state_dict(),
                        "shared_module": shared_state,
                        "source_bank": source_bank.state_dict(),
                        "registry": registry.state_dict(),
                        "branches": branches.state_dict(),
                        "streams": {d: s.state_dict() for d, s in streams.items()},
                        "step": step,
                        "config": config,
                        "elapsed_seconds": elapsed(),
                        "rng": rng_state(),
                    })
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    if stop == schedule.total_steps:
        results, predictions = diagnose(stop, "final")
        reload = torch.load(root / "last.pt", map_location="cpu", weights_only=False)
        model.prompts.load_state_dict(reload["prompts"])
        if is_spatial:
            model.load_decoder_state_dict(reload["shared_module"])
        else:
            model.visual_adapter.load_state_dict(reload["shared_module"])
        spatial_bs = min(int(args.eval_batch_size), 64)
        limit = min(eval_limit or spatial_bs, spatial_bs)
        if is_spatial:
            _, sample_predictions = evaluate_spatial_pcte_targets(
                model, resolved, datasets, targets, args.eval_batch_size, args.workers, limit=limit
            )
        else:
            _, sample_predictions = evaluate_coupled_targets(
                model, resolved, target_caches, targets, args.eval_batch_size, limit=limit
            )
        for domain in targets:
            if not torch.equal(sample_predictions[domain], predictions[domain][: len(sample_predictions[domain])]):
                raise AssertionError("checkpoint restoration changes classifier predictions")
        if any(count != args.steps for count in branches.update_counts.values()):
            raise AssertionError("effective source/target budgets differ from contract")
        metrics = {
            "status": "smoke" if eval_limit else "complete",
            "config": config,
            "step": stop,
            "targets": results,
            "macro_accuracy": sum(r["accuracy"] for r in results.values()) / len(targets),
            "effective_updates": branches.update_counts,
            "sample_exposures": branches.samples,
            "global_steps": stop,
            "optimizer_step_calls": branches.step_calls,
            "training_seconds": elapsed(),
            "checkpoint_prediction_roundtrip": True,
            "peak_memory_bytes": torch.cuda.max_memory_allocated(args.device) if args.device.startswith("cuda") else 0,
            "source_bank": source_bank.diagnostics(),
        }
        write_json(root / "metrics.json", metrics)
        print(json.dumps({"event": "complete", "run": str(root), "macro_accuracy": metrics["macro_accuracy"]}), flush=True)
    else:
        print(json.dumps({"event": "paused", "step": stop, "run": str(root)}), flush=True)
    return root
