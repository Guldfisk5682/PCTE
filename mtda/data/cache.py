"""Deterministic, label-free visual feature caching for frozen CLIP encoders."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader


def transform_signature(transform):
    # Compose includes a process-dependent memory address for CLIP's RGB callable.
    return re.sub(r" at 0x[0-9a-fA-F]+", "", repr(transform))


@dataclass
class VisualCache:
    domain: str
    sample_ids: tuple
    z_pre: torch.Tensor
    z: torch.Tensor
    fingerprint: str
    metadata: dict

    def __post_init__(self):
        if self.z_pre.ndim != 2 or self.z.shape != self.z_pre.shape:
            raise ValueError("cache must contain [samples, visual_dim] raw and normalized features")
        if len(self.sample_ids) != len(self.z_pre) or not torch.isfinite(self.z_pre).all():
            raise ValueError("invalid cache sample IDs or visual features")
        if self.z_pre.requires_grad or self.z.requires_grad:
            raise ValueError("frozen visual caches cannot require gradients")


@torch.no_grad()
def image_feature_cache(dataset, clip_model, cache_dir, checkpoint_sha, batch_size=128, workers=4):
    """Cache deterministic frozen-image outputs without touching target labels."""
    if hasattr(dataset, "labels"):
        raise TypeError("visual cache accepts unlabeled datasets only")
    metadata = {
        "checkpoint_sha256": checkpoint_sha,
        "precision": str(clip_model.dtype),
        "transform": transform_signature(dataset.transform),
        "files": [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in dataset.paths],
    }
    fingerprint = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    path = Path(cache_dir) / f"{fingerprint}.pt"
    if path.exists():
        cache = torch.load(path, map_location="cpu", weights_only=True)
        if cache["fingerprint"] != fingerprint or len(cache["features"]) != len(dataset):
            raise ValueError(f"invalid feature cache: {path}")
        return cache["features"], fingerprint
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=workers,
        pin_memory=clip_model.logit_scale.is_cuda,
    )
    rows = []
    device = clip_model.logit_scale.device
    for index, images in enumerate(loader):
        features = clip_model.encode_image(images.to(device)).float().cpu()
        if not torch.isfinite(features).all():
            raise ValueError("nonfinite image features")
        rows.append(features)
        if index % 20 == 0:
            print(f"features: {min((index + 1) * batch_size, len(dataset))}/{len(dataset)}", flush=True)
    features = torch.cat(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save({"fingerprint": fingerprint, "features": features}, temporary)
    temporary.replace(path)
    return features, fingerprint


def build_visual_cache(dataset, domain, clip_model, cache_dir, checkpoint_sha,
                       batch_size=128, workers=4, backbone="unknown"):
    raw, upstream_key = image_feature_cache(dataset, clip_model, cache_dir, checkpoint_sha, batch_size, workers)
    root = Path(os.path.commonpath([str(p.parent) for p in dataset.paths]))
    identifiers = tuple(hashlib.sha256(p.relative_to(root).as_posix().encode()).hexdigest() for p in dataset.paths)
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("sample IDs must be unique within a domain")
    manifest = hashlib.sha256("\n".join(identifiers).encode()).hexdigest()
    metadata = {
        "schema": 2,
        "domain": domain,
        "backbone": backbone,
        "checkpoint_sha256": checkpoint_sha,
        "preprocess": transform_signature(dataset.transform),
        "sample_manifest_sha256": manifest,
        "image_feature_fingerprint": upstream_key,
        "precision": "float32",
        "samples": len(raw),
    }
    key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    raw = raw.detach().float().cpu()
    normalized = F.normalize(raw, dim=-1)
    return VisualCache(domain, identifiers, raw, normalized, key, metadata)
