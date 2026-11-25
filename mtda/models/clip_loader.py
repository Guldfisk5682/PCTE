"""Backbone-agnostic frozen CLIP loader supporting RN50, RN101, ViT, and local checkpoints."""

import os
from pathlib import Path

from mtda.utils import file_sha


def infer_clip_backbone(clip_model):
    visual = clip_model.visual
    if hasattr(visual, "layer1"):
        layers = tuple(len(getattr(visual, f"layer{i}")) for i in range(1, 5))
        output_dim = int(visual.attnpool.c_proj.out_features)
        if layers == (3, 4, 6, 3) and output_dim == 1024:
            return "RN50"
        if layers == (3, 4, 23, 3) and output_dim == 512:
            return "RN101"
        if layers == (4, 6, 10, 6) and output_dim == 640:
            return "RN50x4"
        if layers == (6, 8, 18, 8) and output_dim == 768:
            return "RN50x16"
        if layers == (3, 15, 36, 3) and output_dim == 1024:
            return "RN50x64"
        return f"RN-{layers}-{output_dim}"
    if hasattr(visual, "transformer") and hasattr(visual, "conv1"):
        patch = int(visual.conv1.kernel_size[0])
        layers = len(visual.transformer.resblocks)
        width = int(visual.conv1.out_channels)
        resolution = int(visual.input_resolution)
        if width == 768 and layers == 12:
            return f"ViT-B/{patch}"
        if width == 1024 and layers == 24:
            return f"ViT-L/{patch}@336px" if resolution == 336 else f"ViT-L/{patch}"
        return f"ViT-{width}-{layers}x{patch}"
    return "unknown"


def resolve_checkpoint_path(name_or_path, download_root=None):
    from clip_custom import clip

    candidate = Path(name_or_path)
    if candidate.is_file():
        return candidate.resolve()
    if name_or_path in clip.available_models():
        root = download_root or os.path.expanduser("~/.cache/clip")
        return Path(clip._download(clip._MODELS[name_or_path], root)).resolve()
    raise FileNotFoundError(
        f"CLIP checkpoint not found: {name_or_path!r}; pass a .pt file or one of {clip.available_models()}"
    )


def load_frozen_clip(clip_checkpoint, device="cpu"):
    from clip_custom import clip

    checkpoint = resolve_checkpoint_path(clip_checkpoint)
    checkpoint_sha = file_sha(checkpoint)
    clip_model, preprocess = clip.load(str(checkpoint), device=device, jit=False)
    clip_model = clip_model.float().eval().requires_grad_(False)
    backbone = infer_clip_backbone(clip_model)
    return clip_model, preprocess, backbone, checkpoint, checkpoint_sha
