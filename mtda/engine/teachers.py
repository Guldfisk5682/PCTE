"""Cross-target teacher snapshots, centroid banks, and similarity-level SPL fusion."""

from dataclasses import dataclass
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F

from .spl import compute_spl_soft_targets

FUSION_MODES = ("base", "uniform", "distance")
TEACHER_GRAPHS = ("none", "full", "e2h", "entropy_gate", "ratio_gate", "soft_asym", "gated_asym")


class SourceCentroidBank(nn.Module):
    """Non-trainable cumulative means of unnormalized source visual features."""

    def __init__(self, classes, feature_dim):
        super().__init__()
        self.register_buffer("running_means", torch.zeros(classes, feature_dim, dtype=torch.float32))
        self.register_buffer("running_count", torch.zeros(classes, dtype=torch.long))

    @torch.no_grad()
    def update(self, features, labels):
        features = features.detach().float()
        if not torch.isfinite(features).all():
            raise ValueError("source features must be finite")
        if labels.min() < 0 or labels.max() >= len(self.running_count):
            raise ValueError("source label is outside the class vocabulary")
        for label in labels.unique():
            values = features[labels == label]
            count = self.running_count[label]
            self.running_means[label] = (
                self.running_means[label] * count + values.sum(0)
            ) / (count + len(values))
            self.running_count[label] += len(values)

    def weights(self, features):
        return torch.ones(len(features), 1, len(self.running_count), device=features.device)

    def diagnostics(self):
        return {
            "observed_classes": int((self.running_count > 0).sum()),
            "classes": len(self.running_count),
            "samples": int(self.running_count.sum()),
        }


@dataclass
class TeacherSnapshot:
    domain: str
    step: int
    version: str
    text: torch.Tensor
    class_context: torch.Tensor
    domain_context: torch.Tensor

    @classmethod
    @torch.no_grad()
    def capture(cls, model, domain, step):
        text = model.forward_target_text(domain).detach().clone()
        class_context = model.prompts.class_context(domain).detach().cpu().clone()
        domain_context = model.prompts.domain_context(domain).detach().cpu().clone()
        digest = hashlib.sha256(class_context.numpy().tobytes() + domain_context.numpy().tobytes()).hexdigest()
        return cls(domain, step, f"{domain}:{step}:{digest}", text, class_context, domain_context)

    def state_dict(self):
        return {
            "domain": self.domain,
            "step": self.step,
            "version": self.version,
            "text": self.text.detach().cpu(),
            "class_context": self.class_context.clone(),
            "domain_context": self.domain_context.clone(),
        }

    @classmethod
    def from_state(cls, state, device):
        return cls(
            state["domain"],
            state["step"],
            state["version"],
            state["text"].to(device),
            state["class_context"].cpu(),
            state["domain_context"].cpu(),
        )


@torch.no_grad()
def predict_cache(cache, text, scale, batch_size=512):
    predictions, confidences, entropies = [], [], []
    for features in cache.z.split(batch_size):
        probabilities = (scale * features.to(text.device) @ text.T).softmax(-1)
        confidence, prediction = probabilities.max(-1)
        predictions.append(prediction.cpu())
        confidences.append(confidence.cpu())
        entropies.append(-(probabilities * probabilities.clamp_min(1e-12).log()).sum(-1).cpu())
    return {
        "prediction": torch.cat(predictions),
        "confidence": torch.cat(confidences),
        "entropy": torch.cat(entropies),
    }


@torch.no_grad()
def build_from_predictions(cache, prediction, confidence, classes, version, step, threshold=0.7):
    if len(prediction) != len(cache.sample_ids) or len(confidence) != len(prediction):
        raise ValueError("bank prediction and cache lengths differ")
    if not torch.isfinite(confidence).all() or (prediction < 0).any() or (prediction >= classes).any():
        raise ValueError("invalid bank predictions")
    first, unique = [], set()
    for index, sample_id in enumerate(cache.sample_ids):
        if sample_id not in unique:
            first.append(index)
            unique.add(sample_id)
    unique_mask = torch.zeros(len(prediction), dtype=torch.bool)
    unique_mask[first] = True
    accepted = confidence.cpu().ge(threshold) & unique_mask
    counts = torch.bincount(prediction.cpu()[accepted], minlength=classes)
    sums = torch.zeros(classes, cache.z_pre.shape[1], dtype=torch.float32)
    sums.index_add_(0, prediction.cpu()[accepted], cache.z_pre.cpu()[accepted].float())
    valid = counts > 0
    centroids = sums / counts.clamp_min(1).unsqueeze(-1)
    return {
        "centroids": centroids,
        "counts": counts,
        "valid_mask": valid,
        "last_refresh_step": step,
        "teacher_version": version,
        "prediction": prediction.cpu().clone(),
        "confidence": confidence.cpu().clone(),
        "accepted": accepted,
        "sample_ids": cache.sample_ids,
        "cache_fingerprint": cache.fingerprint,
        "unique_samples": len(unique),
        "duplicates_skipped": len(prediction) - len(unique),
    }


@torch.no_grad()
def rebuild_target_bank(cache, snapshot, scale, classes, threshold=0.7, batch_size=512):
    prediction = predict_cache(cache, snapshot.text, scale, batch_size)
    return build_from_predictions(
        cache,
        prediction["prediction"],
        prediction["confidence"],
        classes,
        snapshot.version,
        snapshot.step,
        threshold,
    )


class TargetDomainClassBank:
    def __init__(self, targets, classes, dimensions, device="cpu"):
        self.targets = tuple(targets)
        self.centroids = torch.zeros(len(targets), classes, dimensions, device=device, dtype=torch.float32)
        self.counts = torch.zeros(len(targets), classes, device=device, dtype=torch.long)
        self.valid_mask = torch.zeros(len(targets), classes, device=device, dtype=torch.bool)
        self.last_refresh_step = torch.full((len(targets),), -1, device=device, dtype=torch.long)
        self.teacher_version = {d: None for d in targets}
        self.details = {}

    def replace(self, domain, result):
        index = self.targets.index(domain)
        if result["centroids"].shape != self.centroids[index].shape:
            raise ValueError("target centroid shape mismatch")
        self.centroids[index].copy_(result["centroids"])
        self.counts[index].copy_(result["counts"])
        self.valid_mask[index].copy_(result["valid_mask"])
        self.last_refresh_step[index] = result["last_refresh_step"]
        self.teacher_version[domain] = result["teacher_version"]
        self.details[domain] = result

    def state_dict(self):
        return {
            "centroids": self.centroids.cpu(),
            "counts": self.counts.cpu(),
            "valid_mask": self.valid_mask.cpu(),
            "last_refresh_step": self.last_refresh_step.cpu(),
            "teacher_version": dict(self.teacher_version),
            "details": self.details,
        }

    def load_state_dict(self, state):
        for key in ("centroids", "counts", "valid_mask", "last_refresh_step"):
            getattr(self, key).copy_(state[key])
        self.teacher_version = dict(state["teacher_version"])
        self.details = state["details"]


class TeacherRegistry:
    def __init__(self, targets, classes, dimensions, device="cpu",
                 teacher_graph="full", order=None, entropies=None,
                 entropy_margin=0.1, entropy_ratio=1.5, asym_alpha=3.0,
                 max_norm_entropy=0.2):
        if teacher_graph not in TEACHER_GRAPHS:
            raise ValueError(f"unknown teacher_graph: {teacher_graph}")
        if entropy_margin < 0:
            raise ValueError("entropy_margin must be nonnegative")
        if entropy_ratio < 1.0:
            raise ValueError("entropy_ratio must be >= 1.0")
        if asym_alpha < 0:
            raise ValueError("asym_alpha must be nonnegative")
        if not (0.0 < max_norm_entropy <= 1.0):
            raise ValueError("max_norm_entropy must be in (0, 1]")
        self.snapshots = {}
        self.bank = TargetDomainClassBank(targets, classes, dimensions, device)
        self.classes = int(classes)
        self.teacher_graph = teacher_graph
        self.order = tuple(order) if order is not None else tuple(targets)
        self.rank = {d: i for i, d in enumerate(self.order)}
        self.entropies = dict(entropies) if entropies is not None else {}
        self.entropy_margin = float(entropy_margin)
        self.entropy_ratio = float(entropy_ratio)
        self.asym_alpha = float(asym_alpha)
        self.max_norm_entropy = float(max_norm_entropy)

    def commit(self, snapshot, bank_result=None):
        if bank_result is not None:
            if bank_result["teacher_version"] != snapshot.version:
                raise ValueError("bank and teacher snapshot must have the same version")
            self.bank.replace(snapshot.domain, bank_result)
        self.snapshots[snapshot.domain] = snapshot

    def can_teach(self, teacher_domain, student_domain):
        if teacher_domain == student_domain or teacher_domain not in self.snapshots:
            return False
        if self.teacher_graph == "none":
            return False
        if self.teacher_graph in ("full", "soft_asym"):
            return True
        if self.teacher_graph == "e2h":
            return self.rank[teacher_domain] < self.rank[student_domain]
        if self.teacher_graph == "gated_asym":
            if self.rank[teacher_domain] < self.rank[student_domain]:
                return True
            if teacher_domain not in self.entropies or student_domain not in self.entropies:
                return False
            norm_h = self.entropies[teacher_domain] / math.log(max(self.classes, 2))
            ratio_ok = self.entropies[teacher_domain] <= self.entropy_ratio * max(self.entropies[student_domain], 1e-12)
            return ratio_ok and (norm_h <= self.max_norm_entropy)
        if teacher_domain not in self.entropies or student_domain not in self.entropies:
            return self.rank[teacher_domain] < self.rank[student_domain]
        if self.teacher_graph == "entropy_gate":
            # Allow teacher if its label-free initial entropy is within student + margin.
            return self.entropies[teacher_domain] <= self.entropies[student_domain] + self.entropy_margin
        # ratio_gate: scale-free dimensionless entropy ratio gate.
        return self.entropies[teacher_domain] <= self.entropy_ratio * max(self.entropies[student_domain], 1e-12)

    def references(self, current):
        return [d for d in self.bank.targets if self.can_teach(d, current)]

    def teacher_weights(self, student_domain, other_domains, device="cpu", dtype=torch.float32):
        if not other_domains:
            return torch.ones(1, device=device, dtype=dtype)
        if self.teacher_graph not in ("soft_asym", "gated_asym"):
            return torch.full((1 + len(other_domains),), 1.0 / (1 + len(other_domains)), device=device, dtype=dtype)
        raw_weights = [1.0]
        for domain in other_domains:
            if domain not in self.entropies or student_domain not in self.entropies:
                weight = 1.0 if self.rank[domain] < self.rank[student_domain] else 0.0
            else:
                student_entropy = max(self.entropies[student_domain], 1e-12)
                excess = max(0.0, self.entropies[domain] / student_entropy - 1.0)
                weight = math.exp(-self.asym_alpha * excess)
            raw_weights.append(weight)
        tensor = torch.tensor(raw_weights, device=device, dtype=dtype)
        return tensor / tensor.sum()

    def state_dict(self):
        return {
            "snapshots": {d: s.state_dict() for d, s in self.snapshots.items()},
            "bank": self.bank.state_dict(),
        }

    def load_state_dict(self, state, device):
        self.bank.load_state_dict(state["bank"])
        self.snapshots = {d: TeacherSnapshot.from_state(s, device) for d, s in state["snapshots"].items()}
        for domain, version in self.bank.teacher_version.items():
            if version is not None and self.snapshots[domain].version != version:
                raise ValueError("restored bank/snapshot versions differ")


@torch.no_grad()
def ensemble_spl(raw, base, source_text, scale, source_bank, registry, current,
                 mode="uniform", beta=10.0):
    if mode not in FUSION_MODES or beta < 0:
        raise ValueError("invalid ensemble mode or distance scale")
    other_domains = registry.references(current) if mode != "base" else []
    domains = ["Source", *other_domains]
    z = F.normalize(raw.float(), dim=-1)
    if not other_domains:
        probabilities = compute_spl_soft_targets(z, base, source_text, scale)
        weights = torch.ones(len(raw), 1, len(base), device=raw.device)
        return probabilities, {
            "domains": domains,
            "weights": weights,
            "distances": None,
            "valid": None,
            "beta": beta,
        }
    texts = torch.stack([source_text.detach(), *[registry.snapshots[d].text for d in other_domains]])
    similarities = torch.einsum("bd,nkd->bnk", z, texts)
    distances, valid = None, None
    if mode != "distance":
        domain_weights = registry.teacher_weights(current, other_domains, similarities.device, similarities.dtype)
        weights = domain_weights.view(1, -1, 1).expand_as(similarities).clone()
    else:
        indices = [registry.bank.targets.index(d) for d in other_domains]
        for domain in other_domains:
            if registry.bank.teacher_version[domain] != registry.snapshots[domain].version:
                raise ValueError("distance teacher bank is missing or stale")
        centroids = torch.cat((source_bank.running_means.unsqueeze(0), registry.bank.centroids[indices]))
        valid = torch.cat(((source_bank.running_count > 0).unsqueeze(0), registry.bank.valid_mask[indices]))
        selected = centroids.flatten(0, 1)[valid.flatten()]
        computed = (
            raw.float().square().sum(-1)[:, None]
            + selected.square().sum(-1)[None]
            - 2 * raw.float() @ selected.T
        ).clamp_min(0)
        distances = torch.full_like(similarities, torch.inf)
        distances.flatten(1)[:, valid.flatten()] = computed
        inputs = (-beta * distances).masked_fill(~valid[None], -torch.inf)
        if registry.teacher_graph in ("soft_asym", "gated_asym"):
            domain_weights = registry.teacher_weights(current, other_domains, similarities.device, similarities.dtype)
            inputs = inputs + domain_weights.clamp_min(1e-12).log().view(1, -1, 1)
        fallback = ~valid[0]
        inputs[:, :, fallback] = -torch.inf
        inputs[:, 0, fallback] = 0
        weights = inputs.softmax(dim=1)
    fused = 0.5 * (z @ base.detach().T) + 0.5 * (weights * similarities).sum(dim=1)
    probabilities = (scale.detach() * fused).softmax(dim=-1).detach()
    return probabilities, {
        "domains": domains,
        "weights": weights.detach(),
        "distances": distances,
        "valid": valid,
        "beta": beta,
    }


def distribution(values):
    values = values.detach().float().cpu()
    if not len(values):
        return None
    q = torch.quantile(values, torch.tensor([0.0, 0.05, 0.5, 0.95, 1.0]))
    return {
        "min": float(q[0]),
        "p05": float(q[1]),
        "median": float(q[2]),
        "p95": float(q[3]),
        "max": float(q[4]),
        "mean": float(values.mean()),
    }


def weight_diagnostics(info):
    weights, domains = info["weights"], info["domains"]
    entropy = -(weights * weights.clamp_min(1e-12).log()).sum(1)
    result = {
        "teachers": domains,
        "teacher_count": len(domains),
        "mean_weights": dict(zip(domains, weights.mean((0, 2)).cpu().tolist())),
        "min_weights": dict(zip(domains, weights.amin((0, 2)).cpu().tolist())),
        "max_weights": dict(zip(domains, weights.amax((0, 2)).cpu().tolist())),
        "weight_entropy": float(entropy.mean()),
        "near_one_hot_sample_fraction": float((weights.amax(1).gt(0.99).float().mean(1).gt(0.99)).float().mean()),
        "near_one_hot_class_sample_fraction": float(weights.amax(1).gt(0.99).float().mean()),
        "dominant_teacher_by_class": [domains[i] for i in weights.mean(0).argmax(0).cpu().tolist()],
    }
    if info["valid"] is None:
        effective_count = torch.full((weights.shape[-1],), len(domains), device=weights.device)
    else:
        effective_count = info["valid"].sum(0).clone()
        effective_count[~info["valid"][0]] = 1
    multiple = effective_count > 1
    result["effective_teacher_count_by_class"] = effective_count.cpu().tolist()
    result["multi_valid_class_fraction"] = float(multiple.float().mean())
    result["one_hot_multi_valid_class_sample_fraction"] = (
        float(weights.amax(1)[:, multiple].gt(0.99).float().mean()) if multiple.any() else None
    )
    result["weight_entropy_multi_valid"] = float(entropy[:, multiple].mean()) if multiple.any() else None
    if info["distances"] is not None:
        valid = info["valid"]
        result["source_only_class_fraction"] = float((~valid[1:].any(0)).float().mean())
        result["source_unseen_fallback_class_fraction"] = float((~valid[0]).float().mean())
        result["invalid_domain_classes"] = int((~valid).sum())
        result["squared_distance"] = {}
        result["softmax_distance_input"] = {}
        for index, domain in enumerate(domains):
            values = info["distances"][:, index, valid[index]].flatten()
            result["squared_distance"][domain] = distribution(values)
            result["softmax_distance_input"][domain] = distribution(-info["beta"] * values)
    return result
