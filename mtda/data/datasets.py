"""Label-free target dataset interfaces, labeled source/eval datasets, and checkpointable batch streams."""

from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".tif", ".tiff", ".webp"}


def content_root(domain_dir):
    """Handle both <domain>/<class>/img and Office-31 <domain>/images/<class>/img layouts."""
    domain_dir = Path(domain_dir)
    images_sub = domain_dir / "images"
    if images_sub.is_dir() and any(p.is_dir() and not p.name.startswith(".") for p in images_sub.iterdir()):
        return images_sub
    return domain_dir


class UnlabeledImages(Dataset):
    """Stores only paths and transform: never class names, targets, or labels."""

    def __init__(self, root_or_paths, transform=None):
        if isinstance(root_or_paths, (str, Path)):
            root = Path(root_or_paths)
            paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTENSIONS)
        else:
            paths = sorted(Path(p) for p in root_or_paths)
        if not paths:
            raise ValueError(f"no images found for unlabeled dataset: {root_or_paths}")
        self.paths = tuple(paths)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if self.transform is None:
            raise ValueError("UnlabeledImages requires a transform to load image tensors")
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


class LabeledImages(Dataset):
    """Labeled dataset restricted exclusively to source training and final evaluation."""

    def __init__(self, root_or_paths, transform, classnames, labels=None):
        if labels is not None:
            paths = tuple(Path(p) for p in root_or_paths)
            if len(paths) != len(labels):
                raise ValueError("paths and labels length mismatch")
            self.paths = paths
            self.transform = transform
            self.labels = torch.as_tensor(labels, dtype=torch.long)
            return
        root = content_root(root_or_paths)
        paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTENSIONS)
        if not paths:
            raise ValueError(f"no images under {root}")
        mapping = {name: i for i, name in enumerate(classnames)}
        self.paths = tuple(paths)
        self.transform = transform
        self.labels = torch.tensor([mapping[p.relative_to(root).parts[0]] for p in paths], dtype=torch.long)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if self.transform is None:
            raise ValueError("LabeledImages requires a transform to load image tensors")
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB")), self.labels[index]


SourceImages = LabeledImages


class BatchStream:
    """Independent shuffled epochs; persists cursor, permutation, and generator."""

    def __init__(self, features, batch_size, seed, labels=None):
        if batch_size < 1 or len(features) < 1:
            raise ValueError("nonempty features and positive batch size required")
        self.features, self.labels, self.batch_size = features, labels, batch_size
        self.generator = torch.Generator().manual_seed(seed)
        self.order = torch.randperm(len(features), generator=self.generator)
        self.cursor = 0

    def __iter__(self):
        return self

    def __next__(self):
        size = min(self.batch_size, len(self.features))
        if self.cursor + size > len(self.order):
            raise StopIteration
        indices = self.order[self.cursor : self.cursor + size]
        self.cursor += size
        features = self.features[indices]
        return features if self.labels is None else (features, self.labels[indices])

    def next_batch(self):
        try:
            return next(self)
        except StopIteration:
            self.order = torch.randperm(len(self.features), generator=self.generator)
            self.cursor = 0
            return next(self)

    def state_dict(self):
        return {
            "order": self.order.clone(),
            "cursor": self.cursor,
            "generator": self.generator.get_state(),
        }

    def load_state_dict(self, state):
        if len(state["order"]) != len(self.features):
            raise ValueError("dataset length differs from checkpoint")
        self.order, self.cursor = state["order"].cpu(), state["cursor"]
        self.generator.set_state(state["generator"].cpu())
