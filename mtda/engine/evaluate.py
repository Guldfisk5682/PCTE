"""Ground-truth target labels exist only inside final evaluation."""

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


@torch.no_grad()
def accuracy(features, labels, text_features, scale, batch_size=512):
    loader = DataLoader(TensorDataset(features, labels), batch_size=batch_size, shuffle=False, drop_last=False)
    correct, count = 0, 0
    for images, truth in loader:
        images = F.normalize(images.to(text_features.device), dim=-1)
        predictions = (scale * images @ text_features.T).argmax(-1).cpu()
        correct += int((predictions == truth).sum())
        count += len(truth)
    if count == 0:
        raise ValueError("evaluation requires at least one sample")
    return {"accuracy": correct / count, "correct": correct, "samples": count}


@torch.no_grad()
def evaluate_targets(predictor, resolved_dataset, caches, targets, batch_size=512):
    predictor.eval()
    results = {}
    for target in targets:
        # Instantiate labeled dataset strictly during evaluation.
        evaluation_data = resolved_dataset.labeled_dataset(target, transform=None)
        features = caches[target].z_pre if hasattr(caches[target], "z_pre") else caches[target]
        if len(evaluation_data) != len(features):
            raise ValueError(f"evaluation and cached sample counts differ for {target}")
        current_text = predictor.forward_target_text(target)
        results[target] = accuracy(features, evaluation_data.labels, current_text, predictor.scale, batch_size)
        results[target]["zero_shot"] = accuracy(
            features, evaluation_data.labels, predictor.base_features, predictor.scale, batch_size
        )["accuracy"]
    return results
