"""Shared budget/data/evaluation harness for VLM MTDA competitors across RN50/RN101/ViT and datasets."""

from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from PIL import Image
import torch
from torch.utils.data import DataLoader, Subset

from mtda.data import BatchStream, resolve_dataset, resolve_domain
from mtda.models import load_frozen_clip
from mtda.utils import file_sha, restore_rng, rng_state, seed_everything, write_json
from .cache import frozen_features
from .damp_cmkuda import CMKUDAMTDA, DAMPMTDA, UPSTREAM_ADAPTATIONS
from .offline import evaluate

SPATIAL_METHODS = ("DAMP", "CMKUDA")
COMPETITOR_METHODS = ("DAPrompt", "DAPrompt-CodeTau", "ADCLIP-Code", "ADCLIP-Registered", *SPATIAL_METHODS)
UPSTREAM = {
    "AD-CLIP": "06a30ce32ab7a0dcc29a5ac72e66c4e868f70c89",
    "DAPrompt": "f24b0c16c06b585104ba97615f89cd5df4def872",
}
HISTORY = (
    "method",
    "source",
    "seed",
    "step",
    "source_updates",
    "target_updates",
    "source_samples",
    "target_samples",
    "source_ce_views",
    "optimizer_steps",
    "learning_rate",
    "total_loss",
    "components",
    "elapsed_seconds",
)


def code_hash(root):
    root = Path(root)
    if not (root / "mtda_adapter/model.py").is_file():
        raise FileNotFoundError(
            f"competitor adapter missing in {root}; run `python scripts/setup_vlm_competitors.py` first"
        )
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if root.name in UPSTREAM and sha != UPSTREAM[root.name]:
        raise ValueError(f"external repository HEAD differs from audited official version: {sha}")
    subprocess.run(
        ["git", "diff", "--exit-code", sha, "--", "trainers", "clip", "configs", "datasets"],
        cwd=root,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    files = [*sorted(Path(__file__).parent.glob("*.py")), *sorted((root / "mtda_adapter").glob("*.py"))]
    implementation = hashlib.sha256((sha + "".join(file_sha(p) for p in files)).encode()).hexdigest()
    return sha, implementation


def load_adapter(root, class_name):
    spec = importlib.util.spec_from_file_location(f"external_{class_name}", Path(root) / "mtda_adapter/model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, class_name)


def batch_seed(seed, domain):
    return int.from_bytes(hashlib.sha256(f"{seed}:batch:{domain}".encode()).digest()[:8], "big") % (2**63)


def learning_rate(step, steps, warmup, maximum):
    if step < warmup:
        return 1e-5 + (maximum - 1e-5) * step / max(1, warmup)
    return maximum * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


def append(path, record):
    with Path(path).open("a", buffering=1) as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_image_batch(dataset, indices, executor=None):
    def _load_one(idx):
        with Image.open(dataset.paths[idx]) as img:
            return dataset.transform(img.convert("RGB"))

    idx_list = [int(i) for i in indices]
    if executor is None:
        tensors = [_load_one(i) for i in idx_list]
    else:
        tensors = list(executor.map(_load_one, idx_list))
    return torch.stack(tensors, dim=0)


@torch.no_grad()
def _evaluate_spatial(model, resolved_dataset, target_datasets, batch_size=128, workers=4, limit=0):
    model.eval()
    device = model.scale.device
    spatial_bs = min(int(batch_size), 64)
    cached_text = model.encode_prompts()
    results, predictions = {}, {}
    for domain in model.targets:
        ds = target_datasets[domain]
        truth = resolved_dataset.labeled_dataset(domain, transform=None).labels
        if limit:
            count = min(int(limit), len(ds))
            ds = Subset(ds, range(count))
            truth = truth[:count]
        loader = DataLoader(ds, batch_size=spatial_bs, num_workers=workers, shuffle=False, drop_last=False)
        outputs = []
        for images in loader:
            logits = model.predict_logits(images.to(device), cached_text=cached_text)
            outputs.append(logits.argmax(dim=-1).cpu())
        prediction = torch.cat(outputs)
        if len(prediction) != len(truth):
            raise ValueError("evaluation dropped a target batch")
        results[domain] = {
            "accuracy": float(prediction.eq(truth).double().mean()),
            "correct": int(prediction.eq(truth).sum()),
            "samples": len(truth),
        }
        predictions[domain] = prediction
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results, predictions


def _spatial_implementation_sha():
    files = sorted(Path(__file__).parent.glob("*.py"))
    return hashlib.sha256("".join(file_sha(p) for p in files).encode()).hexdigest()


def run_spatial_competitor(args):
    from clip_custom import clip

    torch.set_num_threads(args.cpu_threads)
    seed_everything(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)

    resolved = resolve_dataset(
        args.data_root,
        dataset=args.dataset,
        list_dir=getattr(args, "list_dir", None),
        split=getattr(args, "split", "all"),
    )
    source = resolved.resolve_domain(args.source or resolved.domain_names[0])
    if getattr(args, "targets", None):
        targets = [resolve_domain(t, resolved.domain_names) for t in args.targets]
    else:
        targets = [d for d in resolved.domain_names if d != source]
    if source in targets or len(set(targets)) != len(targets) or not targets:
        raise ValueError("targets must be nonempty, unique, and exclude source")
    names = list(resolved.classnames)

    clip_model, preprocess, backbone, checkpoint, checkpoint_sha = load_frozen_clip(
        args.clip_checkpoint, device=args.device
    )
    if args.prepare_cache_only:
        print(
            json.dumps({
                "event": "cache_ready",
                "method": args.method,
                "dataset": resolved.name,
                "backbone": backbone,
                "spatial_online": True,
            }),
            flush=True,
        )
        return None

    threshold = float(getattr(args, "damp_tau", 0.6))
    u_weight = float(getattr(args, "damp_u", 1.0))
    n_ctx = int(getattr(args, "damp_n_ctx", 32))
    decoder_layers = int(getattr(args, "damp_decoder_layers", 6))

    model_cls = CMKUDAMTDA if args.method == "CMKUDA" else DAMPMTDA
    model = model_cls(
        clip_model=clip_model,
        clip_module=clip,
        classnames=names,
        source=source,
        targets=targets,
        threshold=threshold,
        u_weight=u_weight,
        n_ctx=n_ctx,
        transformer_layers=decoder_layers,
    ).to(args.device)

    datasets = {d: resolved.unlabeled_dataset(d, preprocess) for d in [source, *targets]}
    source_labels = resolved.labeled_dataset(source, transform=None).labels
    streams = {
        d: BatchStream(
            torch.arange(len(datasets[d]))[:, None],
            args.batch_size,
            batch_seed(args.seed, d),
            source_labels if d == source else None,
        )
        for d in [source, *targets]
    }

    maximum_lr = float(getattr(args, "learning_rate", 0.003))
    warmup = min(max(1, len(source_labels) // args.batch_size), max(1, args.steps // 2))
    parameters = model.trainable_parameters()
    optimizer = torch.optim.Adam(parameters, lr=1e-5, weight_decay=5e-4)

    config = {
        "method": args.method,
        "dataset": resolved.name,
        "layout": resolved.layout,
        "backbone": backbone,
        "source": source,
        "targets": targets,
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "precision": "float32",
        "data_root": str(resolved.data_root),
        "clip_checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha,
        "classnames": names,
        "implementation_sha256": _spatial_implementation_sha(),
        "optimizer": "Adam",
        "learning_rate": maximum_lr,
        "weight_decay": 5e-4,
        "warmup_steps": warmup,
        "threshold": threshold,
        "u_weight": u_weight,
        "n_ctx": n_ctx,
        "decoder_layers": decoder_layers,
        "preprocessing": "deterministic single-view CLIP (no random augmentations)",
        "upstream_adaptations": UPSTREAM_ADAPTATIONS[args.method],
        "source_budget": args.steps,
        "target_budgets": {d: args.steps for d in targets},
        "target_training_ground_truth": False,
        "checkpoint_selection": "fixed final budget",
        "evaluation_limit": args.evaluation_limit,
        "eval_every": args.eval_every,
        "learnable_parameters": sum(p.numel() for p in parameters),
    }

    root = (
        Path(args.output_dir)
        / resolved.name
        / backbone.replace("/", "_").replace("@", "_")
        / args.method
        / source.replace(" ", "_")
        / f"seed_{args.seed}"
    )
    if (root / "metrics.json").exists():
        raise FileExistsError(f"completed competitor run preserved: {root}")
    if (root / "config.json").exists() and not args.resume:
        raise FileExistsError(f"unfinished run needs explicit resume: {root}")
    root.mkdir(parents=True, exist_ok=True)

    step, prior_elapsed = 0, 0.0
    if args.resume:
        state = torch.load(root / "last.pt", weights_only=False, map_location="cpu")
        if state["config"] != config:
            raise ValueError("resume competitor configuration changed")
        model.load_trainable_state_dict(state["prompts"])
        optimizer.load_state_dict(state["optimizer"])
        for d, s in streams.items():
            s.load_state_dict(state["streams"][d])
        restore_rng(state["rng"])
        step, prior_elapsed = state["step"], state["elapsed_seconds"]
        if (root / "history.csv").exists():
            rows = [r for r in csv.DictReader((root / "history.csv").open()) if int(r["step"]) <= step]
            with (root / "history.csv").open("w", newline="") as h:
                writer = csv.DictWriter(h, fieldnames=HISTORY)
                writer.writeheader()
                writer.writerows(rows)
    else:
        write_json(root / "config.json", config)
        torch.save(model.trainable_state_dict(), root / "initialization.pt")

    write_json(
        root / "environment.json",
        {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "backbone": backbone,
            "device": args.device,
            "gpu": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None,
            "command": [sys.executable, *sys.argv],
        },
    )
    started = time.monotonic()

    def elapsed():
        return prior_elapsed + time.monotonic() - started

    def diagnose(current, event):
        results, predictions = _evaluate_spatial(
            model,
            resolved,
            datasets,
            batch_size=args.eval_batch_size,
            workers=args.workers,
            limit=args.evaluation_limit,
        )
        append(
            root / "evaluations.jsonl",
            {
                "method": args.method,
                "dataset": resolved.name,
                "backbone": backbone,
                "source": source,
                "seed": args.seed,
                "step": current,
                "event": event,
                "targets": results,
                "elapsed_seconds": elapsed(),
                "evaluation_limit": args.evaluation_limit,
            },
        )
        return results, predictions

    def save(current):
        state = {
            "prompts": model.trainable_state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": current,
            "streams": {d: s.state_dict() for d, s in streams.items()},
            "config": config,
            "rng": rng_state(),
            "elapsed_seconds": elapsed(),
        }
        temporary = root / "last.tmp"
        torch.save(state, temporary)
        temporary.replace(root / "last.pt")

    if not step and args.eval_every > 0:
        diagnose(0, "initial")
    stop = min(args.steps, args.stop_after) if args.stop_after else args.steps
    executor = ThreadPoolExecutor(max_workers=args.workers) if args.workers > 0 else None
    try:
        with (root / "history.csv").open("a", newline="", buffering=1) as handle:
            writer = csv.DictWriter(handle, fieldnames=HISTORY)
            if handle.tell() == 0:
                writer.writeheader()
            for current in range(step + 1, stop + 1):
                source_indices, labels = streams[source].next_batch()
                indices = {
                    source: source_indices.flatten().long().tolist(),
                    **{d: streams[d].next_batch().flatten().long().tolist() for d in targets},
                }
                labels = labels.to(args.device)
                lr = learning_rate(current - 1, args.steps, warmup, maximum_lr)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)

                spatial = {
                    d: model.encode_spatial(_load_image_batch(datasets[d], ix, executor).to(args.device))
                    for d, ix in indices.items()
                }
                model.train()
                value, components = model.backward_loss(
                    spatial[source],
                    labels,
                    {d: spatial[d] for d in targets},
                    step=current,
                    total_steps=args.steps,
                )
                if not math.isfinite(value):
                    raise ValueError(f"nonfinite {args.method} training loss")
                if any(p.grad is not None for p in model.clip.parameters()):
                    raise AssertionError("frozen CLIP received gradients")
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters):
                    raise ValueError(f"nonfinite {args.method} parameter gradient")
                optimizer.step()
                writer.writerow(
                    {
                        "method": args.method,
                        "source": source,
                        "seed": args.seed,
                        "step": current,
                        "source_updates": current,
                        "target_updates": json.dumps({d: current for d in targets}),
                        "source_samples": current * args.batch_size,
                        "target_samples": json.dumps({d: current * args.batch_size for d in targets}),
                        "source_ce_views": current * args.batch_size,
                        "optimizer_steps": current,
                        "learning_rate": lr,
                        "total_loss": value,
                        "components": json.dumps(components),
                        "elapsed_seconds": elapsed(),
                    }
                )
                if current in (1, 5, 20) or current % args.log_every == 0 or current == stop:
                    print(
                        json.dumps(
                            {
                                "event": "progress",
                                "method": args.method,
                                "dataset": resolved.name,
                                "backbone": backbone,
                                "source": source,
                                "step": current,
                                "total_steps": args.steps,
                                "elapsed_seconds": elapsed(),
                                "loss": value,
                                "components": components,
                            }
                        ),
                        flush=True,
                    )
                if args.eval_every and current % args.eval_every == 0 and current != args.steps:
                    diagnose(current, "interval")
                if current % args.checkpoint_every == 0 or current == stop:
                    save(current)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    if stop == args.steps:
        results, predictions = diagnose(stop, "final")
        reload = torch.load(root / "last.pt", weights_only=False, map_location="cpu")
        model.load_trainable_state_dict(reload["prompts"])
        spatial_bs = min(int(args.eval_batch_size), 64)
        _, sample_predictions = _evaluate_spatial(
            model,
            resolved,
            datasets,
            batch_size=args.eval_batch_size,
            workers=args.workers,
            limit=min(args.evaluation_limit or spatial_bs, spatial_bs),
        )
        for d in targets:
            if not torch.equal(sample_predictions[d], predictions[d][: len(sample_predictions[d])]):
                raise AssertionError("checkpoint restoration changes classifier predictions")
        metrics = {
            "status": "smoke" if args.evaluation_limit else "complete",
            "config": config,
            "step": stop,
            "targets": results,
            "macro_accuracy": sum(r["accuracy"] for r in results.values()) / len(targets),
            "effective_updates": {d: stop for d in [source, *targets]},
            "sample_exposures": {d: stop * args.batch_size for d in [source, *targets]},
            "optimizer_step_calls": stop,
            "training_seconds": elapsed(),
            "checkpoint_prediction_roundtrip": True,
            "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(args.device)
            if args.device.startswith("cuda")
            else None,
        }
        torch.save(predictions, root / "final_predictions.pt")
        write_json(root / "metrics.json", metrics)
        print(
            json.dumps({"event": "complete", "run": str(root), "macro_accuracy": metrics["macro_accuracy"]}),
            flush=True,
        )
    else:
        print(json.dumps({"event": "paused", "run": str(root), "step": stop}), flush=True)
    return root


def run(args):
    if args.method in SPATIAL_METHODS:
        return run_spatial_competitor(args)

    from clip_custom import clip

    torch.set_num_threads(args.cpu_threads)
    seed_everything(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)

    conditional = args.method.startswith("ADCLIP")
    repository = Path(args.adclip_repo if conditional else args.daprompt_repo).resolve()
    upstream, implementation = code_hash(repository)

    resolved = resolve_dataset(
        args.data_root,
        dataset=args.dataset,
        list_dir=getattr(args, "list_dir", None),
        split=getattr(args, "split", "all"),
    )
    source = resolved.resolve_domain(args.source or resolved.domain_names[0])
    if getattr(args, "targets", None):
        targets = [resolve_domain(t, resolved.domain_names) for t in args.targets]
    else:
        targets = [d for d in resolved.domain_names if d != source]
    if source in targets or len(set(targets)) != len(targets) or not targets:
        raise ValueError("targets must be nonempty, unique, and exclude source")
    names = list(resolved.classnames)

    clip_model, preprocess, backbone, checkpoint, checkpoint_sha = load_frozen_clip(args.clip_checkpoint, device="cpu")
    if conditional:
        model = load_adapter(repository, "ADCLIPMTDA")(
            clip_model, clip, names, source, targets, args.method == "ADCLIP-Registered"
        )
    else:
        threshold = 0.5 if args.method == "DAPrompt-CodeTau" else 0.6
        model = load_adapter(repository, "DAPromptMTDA")(clip_model, clip, names, source, targets, threshold)
    model = model.to(args.device)

    caches = {
        d: frozen_features(
            resolved.unlabeled_dataset(d, preprocess),
            model.clip,
            args.cache_dir,
            checkpoint_sha,
            args.feature_batch_size,
            args.workers,
            statistics=conditional,
            backbone=backbone,
        )
        for d in [source, *targets]
    }
    if args.prepare_cache_only:
        print(
            json.dumps({
                "event": "cache_ready",
                "method": args.method,
                "dataset": resolved.name,
                "backbone": backbone,
                "fingerprints": {d: c["fingerprint"] for d, c in caches.items()},
            }),
            flush=True,
        )
        return None

    source_labels = resolved.labeled_dataset(source, transform=None).labels
    streams = {
        d: BatchStream(
            torch.arange(len(c["features"]))[:, None],
            args.batch_size,
            batch_seed(args.seed, d),
            source_labels if d == source else None,
        )
        for d, c in caches.items()
    }
    maximum_lr = 0.01 if conditional else 0.003
    warmup = min(max(1, len(source_labels) // args.batch_size), max(1, args.steps // 2))
    parameters = [p for p in model.prompt_learner.parameters() if p.requires_grad]
    optimizer = (
        torch.optim.Adam(parameters, lr=1e-5, weight_decay=5e-4)
        if conditional
        else torch.optim.SGD(parameters, lr=1e-5, momentum=0.9, weight_decay=5e-4)
    )
    config = {
        "method": args.method,
        "dataset": resolved.name,
        "layout": resolved.layout,
        "backbone": backbone,
        "source": source,
        "targets": targets,
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "precision": "float32",
        "data_root": str(resolved.data_root),
        "clip_checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha,
        "classnames": names,
        "cache_fingerprints": {d: c["fingerprint"] for d, c in caches.items()},
        "upstream_sha": upstream,
        "upstream_repository": str(repository),
        "implementation_sha256": implementation,
        "optimizer": "Adam" if conditional else "SGD",
        "learning_rate": maximum_lr,
        "weight_decay": 5e-4,
        "momentum": None if conditional else 0.9,
        "warmup_steps": warmup,
        "source_budget": args.steps,
        "target_budgets": {d: args.steps for d in targets},
        "target_training_ground_truth": False,
        "checkpoint_selection": "fixed final budget",
        "evaluation_limit": args.evaluation_limit,
        "eval_every": args.eval_every,
        "text_microbatch": args.text_microbatch,
        "learnable_parameters": sum(p.numel() for p in parameters),
    }
    root = Path(args.output_dir) / resolved.name / backbone.replace("/", "_").replace("@", "_") / args.method / source.replace(" ", "_") / f"seed_{args.seed}"
    if (root / "metrics.json").exists():
        raise FileExistsError(f"completed competitor run preserved: {root}")
    if (root / "config.json").exists() and not args.resume:
        raise FileExistsError(f"unfinished run needs explicit resume: {root}")
    root.mkdir(parents=True, exist_ok=True)

    step, prior_elapsed = 0, 0.0
    if args.resume:
        state = torch.load(root / "last.pt", weights_only=False, map_location="cpu")
        if state["config"] != config:
            raise ValueError("resume competitor configuration changed")
        model.prompt_learner.load_state_dict(state["prompts"])
        optimizer.load_state_dict(state["optimizer"])
        for d, s in streams.items():
            s.load_state_dict(state["streams"][d])
        restore_rng(state["rng"])
        step, prior_elapsed = state["step"], state["elapsed_seconds"]
        if (root / "history.csv").exists():
            rows = [r for r in csv.DictReader((root / "history.csv").open()) if int(r["step"]) <= step]
            with (root / "history.csv").open("w", newline="") as h:
                writer = csv.DictWriter(h, fieldnames=HISTORY)
                writer.writeheader()
                writer.writerows(rows)
    else:
        write_json(root / "config.json", config)
        torch.save(model.prompt_learner.state_dict(), root / "initialization.pt")

    write_json(root / "environment.json", {
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "backbone": backbone,
        "device": args.device,
        "gpu": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None,
        "command": [sys.executable, *sys.argv],
    })
    started = time.monotonic()

    def elapsed():
        return prior_elapsed + time.monotonic() - started

    def diagnose(current, event):
        results, predictions = evaluate(
            model, resolved, caches, args.eval_batch_size, args.text_microbatch, args.evaluation_limit
        )
        append(root / "evaluations.jsonl", {
            "method": args.method, "dataset": resolved.name, "backbone": backbone,
            "source": source, "seed": args.seed, "step": current, "event": event,
            "targets": results, "elapsed_seconds": elapsed(), "evaluation_limit": args.evaluation_limit,
        })
        return results, predictions

    def save(current):
        state = {
            "prompts": model.prompt_learner.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": current,
            "streams": {d: s.state_dict() for d, s in streams.items()},
            "config": config,
            "rng": rng_state(),
            "elapsed_seconds": elapsed(),
        }
        temporary = root / "last.tmp"
        torch.save(state, temporary)
        temporary.replace(root / "last.pt")

    if not step and args.eval_every > 0:
        diagnose(0, "initial")
    stop = min(args.steps, args.stop_after) if args.stop_after else args.steps
    with (root / "history.csv").open("a", newline="", buffering=1) as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY)
        if handle.tell() == 0:
            writer.writeheader()
        for current in range(step + 1, stop + 1):
            source_indices, labels = streams[source].next_batch()
            indices = {
                source: source_indices.flatten().long(),
                **{d: streams[d].next_batch().flatten().long() for d in targets},
            }
            raw = {d: caches[d]["features"][ix].to(args.device) for d, ix in indices.items()}
            labels = labels.to(args.device)
            lr = learning_rate(current - 1, args.steps, warmup, maximum_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            model.train()
            if conditional:
                stats = {d: [s[ix].to(args.device) for s in caches[d]["statistics"]] for d, ix in indices.items()}
                value, components = model.backward_loss(
                    (raw[source], labels), {d: raw[d] for d in targets},
                    stats[source], {d: stats[d] for d in targets}, args.text_microbatch,
                )
            else:
                loss, components = model.loss((raw[source], labels), {d: raw[d] for d in targets})
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite DAPL training loss")
                loss.backward()
                value = float(loss.detach())
            if any(p.grad is not None for p in model.clip.parameters()):
                raise AssertionError("frozen CLIP received gradients")
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters):
                raise ValueError("nonfinite competitor prompt/projector gradient")
            optimizer.step()
            writer.writerow({
                "method": args.method,
                "source": source,
                "seed": args.seed,
                "step": current,
                "source_updates": current,
                "target_updates": json.dumps({d: current for d in targets}),
                "source_samples": current * args.batch_size,
                "target_samples": json.dumps({d: current * args.batch_size for d in targets}),
                "source_ce_views": current * args.batch_size * (len(targets) if conditional else 1),
                "optimizer_steps": current,
                "learning_rate": lr,
                "total_loss": value,
                "components": json.dumps(components),
                "elapsed_seconds": elapsed(),
            })
            if current in (1, 5, 20) or current % args.log_every == 0 or current == stop:
                print(json.dumps({
                    "event": "progress", "method": args.method, "dataset": resolved.name,
                    "backbone": backbone, "source": source, "step": current,
                    "total_steps": args.steps, "elapsed_seconds": elapsed(),
                    "loss": value, "components": components,
                }), flush=True)
            if args.eval_every and current % args.eval_every == 0 and current != args.steps:
                diagnose(current, "interval")
            if current % args.checkpoint_every == 0 or current == stop:
                save(current)

    if stop == args.steps:
        results, predictions = diagnose(stop, "final")
        reload = torch.load(root / "last.pt", weights_only=False, map_location="cpu")
        model.prompt_learner.load_state_dict(reload["prompts"])
        _, sample_predictions = evaluate(
            model, resolved, caches, args.eval_batch_size, args.text_microbatch,
            min(args.evaluation_limit or 37, 37),
        )
        for d in targets:
            if not torch.equal(sample_predictions[d], predictions[d][: len(sample_predictions[d])]):
                raise AssertionError("checkpoint restoration changes classifier predictions")
        metrics = {
            "status": "smoke" if args.evaluation_limit else "complete",
            "config": config,
            "step": stop,
            "targets": results,
            "macro_accuracy": sum(r["accuracy"] for r in results.values()) / len(targets),
            "effective_updates": {d: stop for d in [source, *targets]},
            "sample_exposures": {d: stop * args.batch_size for d in [source, *targets]},
            "optimizer_step_calls": stop,
            "training_seconds": elapsed(),
            "checkpoint_prediction_roundtrip": True,
            "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(args.device) if args.device.startswith("cuda") else None,
        }
        torch.save(predictions, root / "final_predictions.pt")
        write_json(root / "metrics.json", metrics)
        print(json.dumps({"event": "complete", "run": str(root), "macro_accuracy": metrics["macro_accuracy"]}), flush=True)
    else:
        print(json.dumps({"event": "paused", "run": str(root), "step": stop}), flush=True)
    return root
