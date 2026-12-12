"""Cross-modal teacher snapshots, optimizers, losses, training steps, and evaluation for PCTE_A and PCTE_B."""

from dataclasses import dataclass
import hashlib
import math

from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

from mtda.models.cross_modal import CoupledPCTEModel, PromptCoupledVisualAdapter, SpatialPCTEModel
from .spl import soft_cross_entropy
from .teachers import TeacherRegistry


def target_im_loss(logits: torch.Tensor) -> torch.Tensor:
    """Information maximization loss (conditional entropy minus marginal entropy)."""
    probs = F.softmax(logits, dim=-1)
    marginal = probs.mean(dim=0) + 1e-5
    marginal_entropy = -(marginal * marginal.log()).sum()
    cond_entropy = -(probs * (probs + 1e-5).log()).sum(dim=-1).mean()
    return cond_entropy - marginal_entropy


def confidence_pseudo_ce(logits: torch.Tensor, probs: torch.Tensor, threshold: float) -> torch.Tensor:
    """Confidence-filtered hard pseudo-label cross-entropy from teacher probabilities."""
    max_p, labels = probs.detach().max(dim=-1)
    mask = max_p.ge(threshold).float()
    if mask.sum() == 0:
        return logits.new_tensor(0.0)
    return (F.cross_entropy(logits, labels, reduction="none") * mask).sum() / mask.sum()


def individuation_loss(logits_ind: torch.Tensor) -> torch.Tensor:
    """Symmetric instance-level image-text discrimination loss within a minibatch."""
    labels = torch.arange(len(logits_ind), dtype=torch.long, device=logits_ind.device)
    return 0.5 * (F.cross_entropy(logits_ind, labels) + F.cross_entropy(logits_ind.T, labels))


class CrossModalBranchOptimizers:
    """Per-domain prompt AdamW + optional shared class prompt AdamW + warmup cosine shared module AdamW."""

    def __init__(self, model, shared_params, updates: int, learning_rate: float = 0.003,
                 adapter_lr: float = 0.001, weight_decay: float = 0.01):
        if model.prompts.variant not in ("A", "B"):
            raise ValueError("cross-modal PCTE requires variant A (shared class) or B (isolated)")
        self.updates = int(updates)
        self.optimizers, self.schedulers = {}, {}
        for domain in model.prompts.domains:
            if model.prompts.variant == "B":
                params = [model.prompts.class_context(domain), model.prompts.domain_context(domain)]
            else:
                params = [model.prompts.domain_context(domain)]
            optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=weight_decay)
            self.optimizers[domain] = optimizer
            self.schedulers[domain] = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.updates)

        if model.prompts.variant == "A":
            self.class_optimizer = torch.optim.AdamW(
                [model.prompts.class_contexts["shared"]], lr=learning_rate, weight_decay=weight_decay
            )
            self.class_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.class_optimizer, T_max=self.updates
            )
        else:
            self.class_optimizer = None
            self.class_scheduler = None

        self.shared_params = list(shared_params)
        self.shared_optimizer = torch.optim.AdamW(self.shared_params, lr=adapter_lr, weight_decay=weight_decay)
        warmup = min(50, max(1, self.updates // 20))

        def _lr_lambda(step_idx: int) -> float:
            if step_idx < warmup:
                return float(step_idx + 1) / float(warmup)
            denom = max(1, self.updates - warmup)
            progress = min(1.0, float(step_idx - warmup) / float(denom))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        self.shared_scheduler = torch.optim.lr_scheduler.LambdaLR(self.shared_optimizer, lr_lambda=_lr_lambda)
        self.update_counts = {d: 0 for d in model.prompts.domains}
        self.samples = {d: 0 for d in model.prompts.domains}
        self.step_calls = 0

    @property
    def shared_lr(self) -> float:
        return float(self.shared_optimizer.param_groups[0]["lr"])

    def zero_grad(self):
        for optimizer in self.optimizers.values():
            optimizer.zero_grad(set_to_none=True)
        if self.class_optimizer is not None:
            self.class_optimizer.zero_grad(set_to_none=True)
        self.shared_optimizer.zero_grad(set_to_none=True)

    def step(self, domains, sample_counts):
        for domain in domains:
            self.optimizers[domain].step()
            self.schedulers[domain].step()
            self.update_counts[domain] += 1
            self.samples[domain] += sample_counts[domain]
            self.step_calls += 1
        if self.class_optimizer is not None:
            self.class_optimizer.step()
            self.class_scheduler.step()
        self.shared_optimizer.step()
        self.shared_scheduler.step()

    def state_dict(self):
        state = {
            "optimizers": {d: o.state_dict() for d, o in self.optimizers.items()},
            "schedulers": {d: s.state_dict() for d, s in self.schedulers.items()},
            "shared_optimizer": self.shared_optimizer.state_dict(),
            "shared_scheduler": self.shared_scheduler.state_dict(),
            "updates": dict(self.update_counts),
            "samples": dict(self.samples),
            "step_calls": self.step_calls,
        }
        if self.class_optimizer is not None:
            state["class_optimizer"] = self.class_optimizer.state_dict()
            state["class_scheduler"] = self.class_scheduler.state_dict()
        return state

    def load_state_dict(self, state):
        for domain, optimizer in self.optimizers.items():
            optimizer.load_state_dict(state["optimizers"][domain])
            self.schedulers[domain].load_state_dict(state["schedulers"][domain])
        if self.class_optimizer is not None:
            self.class_optimizer.load_state_dict(state["class_optimizer"])
            self.class_scheduler.load_state_dict(state["class_scheduler"])
        self.shared_optimizer.load_state_dict(state["shared_optimizer"])
        self.shared_scheduler.load_state_dict(state["shared_scheduler"])
        self.update_counts = dict(state["updates"])
        self.samples = dict(state["samples"])
        self.step_calls = state["step_calls"]


def _tensor_digest(*tensors_and_dicts) -> str:
    h = hashlib.sha256()
    for item in tensors_and_dicts:
        if isinstance(item, dict):
            for key in sorted(item):
                h.update(key.encode())
                h.update(item[key].detach().cpu().contiguous().numpy().tobytes())
        else:
            h.update(item.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@dataclass
class CoupledTeacherSnapshot:
    domain: str
    step: int
    version: str
    text: torch.Tensor
    domain_context: torch.Tensor
    adapter_state: dict

    @classmethod
    @torch.no_grad()
    def capture(cls, model: CoupledPCTEModel, domain: str, step: int):
        text = model.forward_target_text(domain).detach().cpu().clone()
        domain_context = model.prompts.domain_context(domain).detach().cpu().clone()
        adapter_state = {k: v.detach().cpu().clone() for k, v in model.visual_adapter.state_dict().items()}
        digest = _tensor_digest(text, domain_context, adapter_state)
        return cls(domain, step, f"{domain}:{step}:{digest}", text, domain_context, adapter_state)

    def state_dict(self):
        return {
            "domain": self.domain,
            "step": self.step,
            "version": self.version,
            "text": self.text.detach().cpu(),
            "domain_context": self.domain_context.detach().cpu(),
            "adapter_state": {k: v.detach().cpu() for k, v in self.adapter_state.items()},
        }

    @classmethod
    def from_state(cls, state, device):
        return cls(
            state["domain"],
            state["step"],
            state["version"],
            state["text"].to(device),
            state["domain_context"].cpu(),
            {k: v.cpu() for k, v in state["adapter_state"].items()},
        )


@dataclass
class SpatialTeacherSnapshot:
    domain: str
    step: int
    version: str
    text_eos: torch.Tensor
    dom_ctx: torch.Tensor
    decoder_state: dict
    gamma_v: torch.Tensor
    gamma_t: torch.Tensor

    @classmethod
    @torch.no_grad()
    def capture(cls, model: SpatialPCTEModel, domain: str, step: int):
        text_eos, dom_ctx = model.encode_domain_text(domain)
        text_eos = text_eos.detach().cpu().clone()
        dom_ctx = dom_ctx.detach().cpu().clone()
        dec = model.decoder_state_dict()
        decoder_state = {k: v.detach().cpu().clone() for k, v in dec["context_decoder"].items()}
        gamma_v = dec["gamma_v"].detach().cpu().clone()
        gamma_t = dec["gamma_t"].detach().cpu().clone()
        digest = _tensor_digest(text_eos, dom_ctx, gamma_v, gamma_t, decoder_state)
        return cls(domain, step, f"{domain}:{step}:{digest}", text_eos, dom_ctx, decoder_state, gamma_v, gamma_t)

    def state_dict(self):
        return {
            "domain": self.domain,
            "step": self.step,
            "version": self.version,
            "text_eos": self.text_eos.detach().cpu(),
            "dom_ctx": self.dom_ctx.detach().cpu(),
            "decoder_state": {k: v.detach().cpu() for k, v in self.decoder_state.items()},
            "gamma_v": self.gamma_v.detach().cpu(),
            "gamma_t": self.gamma_t.detach().cpu(),
        }

    @classmethod
    def from_state(cls, state, device):
        return cls(
            state["domain"],
            state["step"],
            state["version"],
            state["text_eos"].cpu(),
            state["dom_ctx"].cpu(),
            {k: v.cpu() for k, v in state["decoder_state"].items()},
            state["gamma_v"].cpu(),
            state["gamma_t"].cpu(),
        )


class CrossModalTeacherRegistry(TeacherRegistry):
    """TeacherRegistry supporting coupled or spatial cross-modal snapshots."""

    def __init__(self, snapshot_cls, targets, classes, dimensions, device="cpu", **kwargs):
        super().__init__(targets, classes, dimensions, device=device, **kwargs)
        self.snapshot_cls = snapshot_cls

    def load_state_dict(self, state, device):
        self.bank.load_state_dict(state["bank"])
        self.snapshots = {d: self.snapshot_cls.from_state(s, device) for d, s in state["snapshots"].items()}


def _verify_cross_modal_gradients(model, shared_params):
    for parameter in [*model.prompts.parameters(), *shared_params]:
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise ValueError("nonfinite cross-modal PCTE gradient")
    if any(parameter.grad is not None for parameter in model.clip.parameters()):
        raise AssertionError("CLIP must stay frozen")


@torch.no_grad()
def ensemble_spl_coupled(model: CoupledPCTEModel, raw: torch.Tensor, registry: CrossModalTeacherRegistry, current: str):
    device = raw.device
    z = F.normalize(raw.float(), dim=-1)
    base_sim = z @ model.base_features.detach().T
    source_sim = model.adapt_visual(raw, model.prompts.source) @ model.forward_source_text().T
    other_domains = registry.references(current)
    sims = [source_sim]
    for domain in other_domains:
        snap = registry.snapshots[domain]
        t_z = PromptCoupledVisualAdapter.apply_state(raw, snap.domain_context.to(device), snap.adapter_state)
        sims.append(t_z @ snap.text.to(device).T)
    weights = registry.teacher_weights(current, other_domains, device=device, dtype=base_sim.dtype).view(1, -1, 1)
    teacher_sim = (weights * torch.stack(sims, dim=1)).sum(dim=1)
    fused = 0.5 * base_sim + 0.5 * teacher_sim
    return (model.scale * fused).softmax(dim=-1).detach()


@torch.no_grad()
def ensemble_spl_spatial(
    model: SpatialPCTEModel,
    global_feat: torch.Tensor,
    spatial_feat: torch.Tensor,
    source_eos: torch.Tensor,
    source_dom_ctx: torch.Tensor,
    source_decoder_state: dict,
    source_gamma_v: torch.Tensor,
    source_gamma_t: torch.Tensor,
    registry: CrossModalTeacherRegistry,
    current: str,
):
    device = global_feat.device
    z = F.normalize(global_feat.float(), dim=-1)
    prior = model.prior_features(current).detach()
    base_sim = z @ prior.T
    source_sim = model.score_with_snapshot(
        global_feat, spatial_feat, source_eos, source_dom_ctx, source_decoder_state, source_gamma_v, source_gamma_t
    )
    other_domains = registry.references(current)
    sims = [source_sim]
    for domain in other_domains:
        snap = registry.snapshots[domain]
        sims.append(
            model.score_with_snapshot(
                global_feat,
                spatial_feat,
                snap.text_eos,
                snap.dom_ctx,
                snap.decoder_state,
                snap.gamma_v,
                snap.gamma_t,
            )
        )
    weights = registry.teacher_weights(current, other_domains, device=device, dtype=base_sim.dtype).view(1, -1, 1)
    teacher_sim = (weights * torch.stack(sims, dim=1)).sum(dim=1)
    fused = 0.5 * base_sim + 0.5 * teacher_sim
    return (model.scale * fused).softmax(dim=-1).detach()


def pcte_a_step(
    model: CoupledPCTEModel,
    source_bank,
    registry: CrossModalTeacherRegistry,
    optimizers: CrossModalBranchOptimizers,
    source_batch,
    target_batches: dict,
    lambda_target: float = 0.5,
    pseudo_weight: float = 0.5,
    pseudo_threshold: float = 0.6,
    im_weight: float = 0.3,
):
    """One optimization step for Scheme A (PromptCoupledVisualAdapter + E2H ensemble)."""
    if set(target_batches) != set(model.prompts.targets):
        raise ValueError("every configured target must supply exactly one batch")
    model.train()
    optimizers.zero_grad()
    device = model.scale.device
    updated_domains, sample_counts = [], {}

    raw_src, src_labels = (x.to(device) for x in source_batch)
    source_bank.update(raw_src, src_labels)
    src_logits = model.forward_logits(raw_src, model.prompts.source)
    source_loss = F.cross_entropy(src_logits, src_labels)
    if not torch.isfinite(source_loss):
        raise ValueError("nonfinite PCTE_A Source CE")
    source_loss.backward()
    updated_domains.append(model.prompts.source)
    sample_counts[model.prompts.source] = len(raw_src)

    n_targets = len(target_batches)
    tgt_spl, tgt_pseudo, tgt_im, tgt_total = {}, {}, {}, {}
    for domain, raw_tgt in target_batches.items():
        if not isinstance(raw_tgt, torch.Tensor):
            raise TypeError("target training accepts visual features only, never labels")
        raw_tgt = raw_tgt.to(device)
        q_ens = ensemble_spl_coupled(model, raw_tgt, registry, domain)
        logits = model.forward_logits(raw_tgt, domain)
        l_spl = soft_cross_entropy(logits, q_ens)
        l_pseudo = confidence_pseudo_ce(logits, q_ens, pseudo_threshold)
        l_im = target_im_loss(logits)
        domain_loss = lambda_target * l_spl + pseudo_weight * l_pseudo + im_weight * l_im
        if not torch.isfinite(domain_loss):
            raise ValueError(f"nonfinite PCTE_A target loss: {domain}")
        (domain_loss / n_targets).backward()
        tgt_spl[domain] = float(l_spl.detach())
        tgt_pseudo[domain] = float(l_pseudo.detach())
        tgt_im[domain] = float(l_im.detach())
        tgt_total[domain] = float(domain_loss.detach())
        updated_domains.append(domain)
        sample_counts[domain] = len(raw_tgt)

    _verify_cross_modal_gradients(model, model.adapter_parameters())
    optimizers.step(updated_domains, sample_counts)
    src_val = float(source_loss.detach())
    return {
        "source_ce": src_val,
        "target_spl": tgt_spl,
        "target_conf_ce": tgt_pseudo,
        "target_im": tgt_im,
        "total_loss": src_val + sum(tgt_total.values()) / n_targets,
    }


def pcte_b_step(
    model: SpatialPCTEModel,
    source_bank,
    registry: CrossModalTeacherRegistry,
    optimizers: CrossModalBranchOptimizers,
    source_spatial,
    source_labels: torch.Tensor,
    target_spatial_dict: dict,
    lambda_target: float = 0.5,
    pseudo_weight: float = 0.5,
    pseudo_threshold: float = 0.6,
    im_weight: float = 0.3,
    step: int = 1,
    total_steps: int = 1,
    ind_weight: float = 0.0,
    self_mix_max: float = 0.0,
    self_mix_gamma: float = 2.0,
):
    """One optimization step for Scheme B (Spatial ContextDecoder + E2H ensemble + optional mechanisms)."""
    if set(target_spatial_dict) != set(model.prompts.targets):
        raise ValueError("every configured target must supply exactly one batch")
    model.train()
    optimizers.zero_grad()
    updated_domains, sample_counts = [], {}

    src_global, src_map = source_spatial
    source_bank.update(src_global, source_labels)
    with torch.no_grad():
        s_eos, s_dom_ctx = model.encode_domain_text(model.prompts.source)
        src_eos = s_eos.detach().clone()
        src_dom_ctx = s_dom_ctx.detach().clone()
        src_dec_state = {k: v.detach().clone() for k, v in model.context_decoder.state_dict().items()}
        src_gv = model.gamma_v.detach().clone()
        src_gt = model.gamma_t.detach().clone()

    if ind_weight > 0:
        src_logits, src_ind = model.forward_spatial_logits(src_global, src_map, model.prompts.source, return_ind=True)
        source_loss = F.cross_entropy(src_logits, source_labels) + ind_weight * individuation_loss(src_ind)
    else:
        src_logits = model.forward_spatial_logits(src_global, src_map, model.prompts.source)
        source_loss = F.cross_entropy(src_logits, source_labels)
    if not torch.isfinite(source_loss):
        raise ValueError("nonfinite PCTE_B Source CE")
    source_loss.backward()
    updated_domains.append(model.prompts.source)
    sample_counts[model.prompts.source] = len(src_global)

    n_targets = len(target_spatial_dict)
    tgt_spl, tgt_pseudo, tgt_im, tgt_ind, tgt_total = {}, {}, {}, {}, {}
    progress = float(step - 1) / float(max(1, total_steps - 1)) if total_steps > 1 else 0.0
    for domain, pair in target_spatial_dict.items():
        if not (isinstance(pair, tuple) and len(pair) == 2 and isinstance(pair[0], torch.Tensor)):
            raise TypeError("target training accepts visual features only, never labels")
        t_global, t_map = pair
        q_ens = ensemble_spl_spatial(
            model,
            t_global,
            t_map,
            src_eos,
            src_dom_ctx,
            src_dec_state,
            src_gv,
            src_gt,
            registry,
            domain,
        )
        if ind_weight > 0:
            logits, logits_ind = model.forward_spatial_logits(t_global, t_map, domain, return_ind=True)
            l_ind = individuation_loss(logits_ind)
        else:
            logits = model.forward_spatial_logits(t_global, t_map, domain)
            l_ind = logits.new_tensor(0.0)

        if self_mix_max > 0:
            h_norm = registry.entropies.get(domain, 0.0) / math.log(max(registry.classes, 2))
            eta_max = self_mix_max * math.exp(-self_mix_gamma * h_norm)
            eta = max(0.0, min(1.0, eta_max * progress))
            q_mixed = ((1.0 - eta) * q_ens + eta * F.softmax(logits, dim=-1)).detach()
        else:
            eta = 0.0
            q_mixed = q_ens

        l_spl = soft_cross_entropy(logits, q_ens)
        l_pseudo = confidence_pseudo_ce(logits, q_mixed, pseudo_threshold)
        l_im = target_im_loss(logits)
        domain_loss = (
            (1.0 - eta) * lambda_target * l_spl
            + pseudo_weight * l_pseudo
            + im_weight * l_im
            + ind_weight * l_ind
        )
        if not torch.isfinite(domain_loss):
            raise ValueError(f"nonfinite PCTE_B target loss: {domain}")
        (domain_loss / n_targets).backward()
        tgt_spl[domain] = float(l_spl.detach())
        tgt_pseudo[domain] = float(l_pseudo.detach())
        tgt_im[domain] = float(l_im.detach())
        tgt_ind[domain] = float(l_ind.detach())
        tgt_total[domain] = float(domain_loss.detach())
        updated_domains.append(domain)
        sample_counts[domain] = len(t_global)

    _verify_cross_modal_gradients(model, model.decoder_parameters())
    optimizers.step(updated_domains, sample_counts)
    src_val = float(source_loss.detach())
    return {
        "source_ce": src_val,
        "target_spl": tgt_spl,
        "target_conf_ce": tgt_pseudo,
        "target_im": tgt_im,
        "target_ind": tgt_ind,
        "total_loss": src_val + sum(tgt_total.values()) / n_targets,
    }


def load_image_batch(dataset, indices, executor=None) -> torch.Tensor:
    def _load_one(idx: int):
        with Image.open(dataset.paths[idx]) as img:
            return dataset.transform(img.convert("RGB"))

    idx_list = [int(i) for i in indices]
    if executor is None:
        tensors = [_load_one(i) for i in idx_list]
    else:
        tensors = list(executor.map(_load_one, idx_list))
    return torch.stack(tensors, dim=0)


@torch.no_grad()
def evaluate_coupled_targets(model: CoupledPCTEModel, resolved_dataset, caches: dict, targets,
                             batch_size: int = 512, limit: int = 0):
    model.eval()
    device = model.scale.device
    results, predictions = {}, {}
    for target in targets:
        truth = resolved_dataset.labeled_dataset(target, transform=None).labels
        features = caches[target].z_pre if hasattr(caches[target], "z_pre") else caches[target]
        if len(truth) != len(features):
            raise ValueError(f"evaluation and cached sample counts differ for {target}")
        if limit:
            count = min(int(limit), len(truth))
            truth = truth[:count]
            features = features[:count]
        cached_text = model.forward_text(target)
        loader = DataLoader(TensorDataset(features, truth), batch_size=batch_size, shuffle=False, drop_last=False)
        preds, zs_correct = [], 0
        for imgs, lbls in loader:
            imgs_dev = imgs.to(device)
            logits = model.forward_logits(imgs_dev, target, cached_text=cached_text)
            preds.append(logits.argmax(dim=-1).cpu())
            zs_logits = model.scale * F.normalize(imgs_dev.float(), dim=-1) @ model.base_features.T
            zs_correct += int((zs_logits.argmax(dim=-1).cpu() == lbls).sum())
        pred = torch.cat(preds)
        if len(pred) != len(truth):
            raise ValueError("evaluation dropped a target batch")
        results[target] = {
            "accuracy": float(pred.eq(truth).double().mean()),
            "correct": int(pred.eq(truth).sum()),
            "samples": len(truth),
            "zero_shot": float(zs_correct / len(truth)),
        }
        predictions[target] = pred
    return results, predictions


@torch.no_grad()
def evaluate_spatial_pcte_targets(model: SpatialPCTEModel, resolved_dataset, datasets: dict, targets,
                                  batch_size: int = 128, workers: int = 4, limit: int = 0):
    model.eval()
    device = model.scale.device
    spatial_bs = min(int(batch_size), 64)
    results, predictions = {}, {}
    for target in targets:
        ds = datasets[target]
        truth = resolved_dataset.labeled_dataset(target, transform=None).labels
        if len(ds) != len(truth):
            raise ValueError(f"evaluation and dataset sample counts differ for {target}")
        if limit:
            count = min(int(limit), len(ds))
            ds = Subset(ds, range(count))
            truth = truth[:count]
        cached_text = model.encode_domain_text(target)
        loader = DataLoader(ds, batch_size=spatial_bs, num_workers=workers, shuffle=False, drop_last=False)
        preds, zs_preds = [], []
        for images in loader:
            global_feat, spatial_feat = model.encode_spatial(images.to(device))
            logits = model.forward_spatial_logits(global_feat, spatial_feat, target, cached_text=cached_text)
            preds.append(logits.argmax(dim=-1).cpu())
            zs_logits = model.scale * F.normalize(global_feat.float(), dim=-1) @ model.base_features.T
            zs_preds.append(zs_logits.argmax(dim=-1).cpu())
        pred = torch.cat(preds)
        zs_pred = torch.cat(zs_preds)
        if len(pred) != len(truth):
            raise ValueError("evaluation dropped a target batch")
        results[target] = {
            "accuracy": float(pred.eq(truth).double().mean()),
            "correct": int(pred.eq(truth).sum()),
            "samples": len(truth),
            "zero_shot": float(zs_pred.eq(truth).double().mean()),
        }
        predictions[target] = pred
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results, predictions
