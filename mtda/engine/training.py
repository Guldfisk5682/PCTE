"""Training steps for Source-Only, SPL baselines (A/B/C), and PCTE cross-target teachers (R0M..R6)."""

import torch
from torch.nn import functional as F

from .diagnostics import prediction_statistics
from .spl import compute_spl_soft_targets, exact_emd2, soft_cross_entropy
from .teachers import ensemble_spl, weight_diagnostics


class BranchOptimizers:
    """Independent AdamW + CosineAnnealingLR optimizers per domain branch."""

    def __init__(self, model, updates, learning_rate=0.003, weight_decay=0.01):
        if model.prompts.variant != "B":
            raise ValueError("cross-target reliability experiments require independent B prompts")
        self.optimizers, self.schedulers = {}, {}
        for domain in model.prompts.domains:
            params = [model.prompts.class_context(domain), model.prompts.domain_context(domain)]
            optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=weight_decay)
            self.optimizers[domain] = optimizer
            self.schedulers[domain] = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=updates)
        self.updates = {d: 0 for d in model.prompts.domains}
        self.samples = {d: 0 for d in model.prompts.domains}
        self.step_calls = 0

    def zero_grad(self):
        for optimizer in self.optimizers.values():
            optimizer.zero_grad(set_to_none=True)

    def step(self, domains, sample_counts):
        for domain in domains:
            self.optimizers[domain].step()
            self.schedulers[domain].step()
            self.updates[domain] += 1
            self.samples[domain] += sample_counts[domain]
            self.step_calls += 1

    def state_dict(self):
        return {
            "optimizers": {d: o.state_dict() for d, o in self.optimizers.items()},
            "schedulers": {d: s.state_dict() for d, s in self.schedulers.items()},
            "updates": dict(self.updates),
            "samples": dict(self.samples),
            "step_calls": self.step_calls,
        }

    def load_state_dict(self, state):
        for domain, optimizer in self.optimizers.items():
            optimizer.load_state_dict(state["optimizers"][domain])
            self.schedulers[domain].load_state_dict(state["schedulers"][domain])
        self.updates, self.samples = dict(state["updates"]), dict(state["samples"])
        self.step_calls = state["step_calls"]


def _verify_gradients(model):
    for parameter in model.prompts.parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise ValueError("nonfinite prompt gradient")
    if any(parameter.grad is not None for parameter in model.clip.parameters()):
        raise AssertionError("CLIP must stay frozen")


def source_parameters(model):
    """Activate only class context and the source domain context."""
    model.prompts.requires_grad_(False)
    source = model.prompts.source
    parameters = [model.prompts.class_context(source), model.prompts.domain_context(source)]
    for parameter in parameters:
        parameter.requires_grad_(True)
    return parameters


def source_step(model, bank, optimizer, batch):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    raw, labels = (tensor.to(model.scale.device) for tensor in batch)
    bank.update(raw, labels)
    text = model.forward_source_text()
    loss = F.cross_entropy(model.scale * F.normalize(raw, dim=-1) @ text.T, labels)
    if not torch.isfinite(loss):
        raise ValueError("nonfinite source-only loss")
    loss.backward()
    _verify_gradients(model)
    optimizer.step()
    return float(loss.detach())


def train_step(model, bank, optimizer, source_batch, target_batches, lambda_target=0.5):
    """Standard SPL update step supporting A (shared), B (isolated), and C (pairwise)."""
    if set(target_batches) != set(model.prompts.targets):
        raise ValueError("every configured target must supply exactly one batch")
    if lambda_target < 0:
        raise ValueError("lambda_target must be nonnegative")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    device = model.scale.device
    source_pre, source_labels = (tensor.to(device) for tensor in source_batch)
    source_features = F.normalize(source_pre, dim=-1)
    bank.update(source_pre, source_labels)
    source_text = model.forward_source_text()
    teacher_source = source_text.detach()
    source_loss = F.cross_entropy(model.scale * source_features @ source_text.T, source_labels)
    if not torch.isfinite(source_loss):
        raise ValueError("nonfinite source loss")
    source_loss.backward()
    losses, confidences = {}, []
    for domain, raw_features in target_batches.items():
        if not isinstance(raw_features, torch.Tensor):
            raise TypeError("target training accepts visual features only, never labels")
        features = F.normalize(raw_features.to(device), dim=-1)
        probabilities = compute_spl_soft_targets(features, model.base_features, teacher_source, model.scale)
        text = model.forward_target_text(domain)
        loss = soft_cross_entropy(model.scale * features @ text.T, probabilities)
        if not torch.isfinite(loss):
            raise ValueError(f"nonfinite target loss: {domain}")
        (lambda_target * loss / len(target_batches)).backward()
        losses[domain] = float(loss.detach())
        confidences.append(float(probabilities.max(-1).values.mean()))
    _verify_gradients(model)
    optimizer.step()
    mean_target = sum(losses.values()) / len(losses)
    return {
        "source_loss": float(source_loss.detach()),
        "target_loss": mean_target,
        "loss": float(source_loss.detach()) + lambda_target * mean_target,
        "confidence": sum(confidences) / len(confidences),
        "target_losses": losses,
        **bank.diagnostics(),
    }


def crpl_step(model, bank, optimizer, source_batch, target_batches, lambda_target=0.5, ot_weight=0.5):
    """CRPL update step: SPL + exact OT clustering reinforcement + OT pseudo-label CE."""
    if set(target_batches) != set(model.prompts.targets):
        raise ValueError("every configured target must supply exactly one batch")
    if lambda_target < 0 or ot_weight < 0:
        raise ValueError("lambda_target and ot_weight must be nonnegative")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    device = model.scale.device
    source_pre, source_labels = (tensor.to(device) for tensor in source_batch)
    source_features = F.normalize(source_pre, dim=-1)
    bank.update(source_pre, source_labels)
    source_text = model.forward_source_text()
    teacher_source = source_text.detach()
    source_loss = F.cross_entropy(model.scale * source_features @ source_text.T, source_labels)
    if not torch.isfinite(source_loss):
        raise ValueError("nonfinite source loss")
    source_loss.backward()

    losses, ot_losses, confidences = {}, [], []
    n_targets = len(target_batches)
    for domain, raw_features in target_batches.items():
        if not isinstance(raw_features, torch.Tensor):
            raise TypeError("target training accepts visual features only, never labels")
        features = F.normalize(raw_features.to(device), dim=-1)
        probabilities = compute_spl_soft_targets(features, model.base_features, teacher_source, model.scale)
        text = model.forward_target_text(domain)
        cos_sim = features @ text.T
        spl_loss = soft_cross_entropy(model.scale * cos_sim, probabilities)
        cost_metric = 1.0 - cos_sim
        t_ot_cost = exact_emd2(cost_metric)
        hard_pseudo = cost_metric.detach().min(dim=1).indices
        self_ce = F.cross_entropy(model.scale * cos_sim, hard_pseudo)
        target_cls_loss = 0.5 * (spl_loss + self_ce)
        domain_loss = lambda_target * target_cls_loss + ot_weight * t_ot_cost
        if not torch.isfinite(domain_loss):
            raise ValueError(f"nonfinite CRPL target loss: {domain}")
        (domain_loss / n_targets).backward()
        losses[domain] = float(target_cls_loss.detach())
        ot_losses.append(float(t_ot_cost.detach()))
        confidences.append(float(probabilities.max(-1).values.mean()))
    _verify_gradients(model)
    optimizer.step()
    mean_target = sum(losses.values()) / n_targets
    mean_ot = sum(ot_losses) / n_targets
    return {
        "source_loss": float(source_loss.detach()),
        "target_loss": mean_target,
        "ot_loss": mean_ot,
        "loss": float(source_loss.detach()) + lambda_target * mean_target + ot_weight * mean_ot,
        "confidence": sum(confidences) / len(confidences),
        "target_losses": losses,
        **bank.diagnostics(),
    }


def controlled_step(model, source_bank, registry, optimizers, source_batch, target_batches,
                    mode="base", beta=10.0, lambda_target=0.5, collect_diagnostics=False):
    """Controlled isolated-branch step with cross-target teacher fusion."""
    if not target_batches or not set(target_batches) <= set(model.prompts.targets):
        raise ValueError("active target batches must be a nonempty subset of configured targets")
    model.train()
    optimizers.zero_grad()
    device = model.scale.device
    updated_domains, sample_counts = [], {}
    source_loss = None
    if source_batch is not None:
        raw, labels = (x.to(device) for x in source_batch)
        source_bank.update(raw, labels)
        source_text = model.forward_source_text()
        source_loss = F.cross_entropy(model.scale * F.normalize(raw, dim=-1) @ source_text.T, labels)
        if not torch.isfinite(source_loss):
            raise ValueError("nonfinite Source CE")
        source_loss.backward()
        teacher_source = source_text.detach()
        updated_domains.append(model.prompts.source)
        sample_counts[model.prompts.source] = len(raw)
    else:
        with torch.no_grad():
            teacher_source = model.forward_source_text()
    target_losses, diagnostics = {}, {}
    for domain, raw in target_batches.items():
        if not isinstance(raw, torch.Tensor):
            raise TypeError("target training accepts visual features only, never labels")
        raw = raw.to(device)
        probabilities, contribution = ensemble_spl(
            raw, model.base_features, teacher_source, model.scale, source_bank, registry, domain, mode, beta
        )
        text = model.forward_target_text(domain)
        logits = model.scale * F.normalize(raw, dim=-1) @ text.T
        loss = soft_cross_entropy(logits, probabilities)
        if not torch.isfinite(loss):
            raise ValueError(f"nonfinite Target SPL: {domain}")
        (lambda_target * loss / len(model.prompts.targets)).backward()
        target_losses[domain] = float(loss.detach())
        updated_domains.append(domain)
        sample_counts[domain] = len(raw)
        if collect_diagnostics:
            base_probabilities, _ = ensemble_spl(
                raw, model.base_features, teacher_source, model.scale, source_bank, registry, domain, "base", beta
            )
            diagnostics[domain] = {
                **prediction_statistics(probabilities.detach().cpu()),
                "teacher_student_agreement": float((probabilities.argmax(-1) == logits.detach().argmax(-1)).float().mean()),
                "base_cross_teacher_agreement": float((probabilities.argmax(-1) == base_probabilities.argmax(-1)).float().mean()),
                "contribution": weight_diagnostics(contribution),
            }
    _verify_gradients(model)
    optimizers.step(updated_domains, sample_counts)
    source_value = float(source_loss.detach()) if source_loss is not None else None
    return {
        "source_ce": source_value,
        "target_spl": target_losses,
        "total_loss": (source_value or 0.0) + lambda_target * sum(target_losses.values()) / len(model.prompts.targets),
        "diagnostics": diagnostics,
    }


def freeze_target(model, domain):
    model.prompts.class_context(domain).requires_grad_(False)
    model.prompts.domain_context(domain).requires_grad_(False)
