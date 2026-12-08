import math

import pytest
import torch
from torch.nn import functional as F

from test_mtda import make_model
from mtda.data import BatchStream, VisualCache
from mtda.engine import (
    VARIANTS,
    BranchOptimizers,
    BudgetSchedule,
    SourceCentroidBank,
    TeacherRegistry,
    TeacherSnapshot,
    build_from_predictions,
    compute_spl_soft_targets,
    controlled_step,
    default_admission_fractions,
    difficulty_order,
    ensemble_spl,
    freeze_target,
    rebuild_target_bank,
    train_step,
)


def cache(domain="t1", duplicate=False):
    raw = torch.tensor([[2.0, 0.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0, 0.0], [4.0, 0.0, 0.0, 0.0, 0.0]])
    ids = ("a", "b", "a" if duplicate else "c")
    return VisualCache(domain, ids, raw, F.normalize(raw, dim=-1), "fingerprint", {})


def snapshot(domain, text, step=1):
    return TeacherSnapshot(domain, step, f"{domain}:{step}", text.detach().clone(), torch.zeros(1), torch.zeros(1))


def test_rebuild_is_unique_threshold_inclusive_and_replacement_only():
    c = cache(duplicate=True)
    result = build_from_predictions(c, torch.tensor([0, 1, 0]), torch.tensor([0.7, 0.69, 0.99]), 3, "v1", 1)
    assert result["counts"].tolist() == [1, 0, 0]
    assert result["duplicates_skipped"] == 1
    torch.testing.assert_close(result["centroids"][0], c.z_pre[0])
    registry = TeacherRegistry(("t1", "t2", "t3"), 3, 5)
    registry.commit(snapshot("t1", torch.eye(3, 5)), {**result, "teacher_version": "t1:1"})
    updated = build_from_predictions(cache(), torch.tensor([1, 1, 1]), torch.tensor([0.8, 0.9, 0.95]), 3, "t1:2", 2)
    registry.commit(snapshot("t1", torch.eye(3, 5), 2), updated)
    assert registry.bank.counts[0].tolist() == [0, 3, 0]
    assert registry.bank.valid_mask[0].tolist() == [False, True, False]
    assert registry.bank.last_refresh_step[0] == 2
    assert registry.bank.teacher_version["t1"] == registry.snapshots["t1"].version


@pytest.mark.parametrize("mode", ["base", "uniform", "distance"])
def test_unadmitted_teacher_exactly_reduces_to_original_spl(mode):
    raw = torch.randn(7, 5)
    base, source = F.normalize(torch.randn(3, 5), dim=-1), F.normalize(torch.randn(3, 5), dim=-1)
    scale = torch.tensor(3.0)
    p, info = ensemble_spl(
        raw, base, source, scale, SourceCentroidBank(3, 5), TeacherRegistry(("t1", "t2", "t3"), 3, 5), "t1", mode
    )
    original = compute_spl_soft_targets(F.normalize(raw, dim=-1), base, source, scale)
    torch.testing.assert_close(p, original, rtol=0, atol=0)
    assert info["domains"] == ["Source"] and torch.equal(info["weights"], torch.ones(7, 1, 3))


def test_uniform_teacher_formula_self_exclusion_and_detachment():
    raw = torch.randn(7, 5, requires_grad=True)
    base, source, other = [F.normalize(torch.randn(3, 5), dim=-1).requires_grad_() for _ in range(3)]
    registry = TeacherRegistry(("t1", "t2", "t3"), 3, 5)
    registry.commit(snapshot("t1", -other))
    registry.commit(snapshot("t2", other))
    p, info = ensemble_spl(
        raw, base, source, torch.tensor(3.0, requires_grad=True), SourceCentroidBank(3, 5), registry, "t1", "uniform"
    )
    z = F.normalize(raw, dim=-1)
    expected = (3 * (0.5 * z @ base.T + 0.25 * (z @ source.T + z @ other.T))).softmax(-1)
    torch.testing.assert_close(p, expected)
    assert info["domains"] == ["Source", "t2"] and not p.requires_grad
    torch.testing.assert_close(info["weights"].sum(1), torch.ones(7, 3))
    assert torch.all(info["weights"] == 0.5)


def test_beta_zero_matches_uniform_when_all_centroids_valid_and_keeps_invalid_mask():
    raw = cache().z_pre
    text = torch.eye(3, 5)
    source = SourceCentroidBank(3, 5)
    source.update(raw, torch.arange(3))
    registry = TeacherRegistry(("t1", "t2", "t3"), 3, 5)
    bank = build_from_predictions(cache("t2"), torch.arange(3), torch.ones(3), 3, "t2:1", 1)
    registry.commit(snapshot("t2", text.flip(0)), bank)
    uniform, _ = ensemble_spl(raw, text, text, torch.tensor(3.0), source, registry, "t1", "uniform")
    zero, info = ensemble_spl(raw, text, text, torch.tensor(3.0), source, registry, "t1", "distance", 0.0)
    torch.testing.assert_close(zero, uniform, atol=0, rtol=0)
    assert torch.all(info["weights"] == 0.5)
    bank["counts"][1] = 0
    bank["valid_mask"][1] = False
    registry.commit(snapshot("t2", text.flip(0)), bank)
    zero, info = ensemble_spl(raw, text, text, torch.tensor(3.0), source, registry, "t1", "distance", 0.0)
    assert torch.isfinite(zero).all() and torch.all(info["weights"][:, 1, 1] == 0)
    assert torch.all(info["weights"][:, 0, 1] == 1)


def test_distance_masks_invalid_classes_normalizes_domain_axis_and_source_fallback():
    source_bank = SourceCentroidBank(3, 5)
    source_bank.update(torch.tensor([[2.0, 0.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0, 0.0]]), torch.tensor([0, 1]))
    registry = TeacherRegistry(("t1", "t2", "t3"), 3, 5)
    text = F.normalize(torch.randn(3, 5), dim=-1)
    result = build_from_predictions(cache("t2"), torch.tensor([0, 0, 2]), torch.ones(3), 3, "t2:1", 1)
    registry.commit(snapshot("t2", text), result)
    own = build_from_predictions(cache(), torch.tensor([0, 1, 2]), torch.ones(3), 3, "t1:1", 1)
    registry.commit(snapshot("t1", text), own)
    p, info = ensemble_spl(cache().z_pre, text, text, torch.tensor(3.0), source_bank, registry, "t1", "distance", beta=0.2)
    assert info["domains"] == ["Source", "t2"]
    weights = info["weights"]
    torch.testing.assert_close(weights.sum(1), torch.ones(3, 3))
    assert torch.all(weights[:, 1, 1] == 0)
    assert torch.isinf(info["distances"][:, 1, 1]).all()
    assert torch.all(weights[:, 0, 2] == 1) and torch.all(weights[:, 1, 2] == 0)
    expected = (-0.2 * info["distances"][:, :, 0]).softmax(1)
    torch.testing.assert_close(weights[:, :, 0], expected)
    assert torch.isfinite(p).all()


def test_snapshot_is_immutable_and_refresh_changes_after_student_update():
    model = make_model("B")
    first = TeacherSnapshot.capture(model, "t1", 1)
    saved = first.text.clone()
    old_bank = rebuild_target_bank(cache(), first, model.scale, 3, threshold=0.1)
    with torch.no_grad():
        model.prompts.class_context("t1").add_(torch.randn_like(model.prompts.class_context("t1")) * 10)
    second = TeacherSnapshot.capture(model, "t1", 2)
    new_bank = rebuild_target_bank(cache(), second, model.scale, 3, threshold=0.1)
    assert torch.equal(first.text, saved) and first.version != second.version
    assert not torch.equal(first.text, second.text)
    assert not torch.equal(old_bank["confidence"], new_bank["confidence"])
    assert not first.text.requires_grad


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("targets", [("t3", "t1", "t2"), ("t2", "t1")])
def test_exact_effective_update_budgets_and_admission_order_for_2_or_3_targets(variant, targets):
    schedule = BudgetSchedule(variant, targets, 12, refresh_interval=5)
    assert schedule.admission_fractions == default_admission_fractions(len(targets))
    source_steps, updates, admissions = 0, {d: 0 for d in schedule.targets}, []
    for step in range(1, schedule.total_steps + 1):
        source_steps += schedule.update_source(step)
        for domain in schedule.active_targets(step):
            updates[domain] += 1
        admissions.extend(schedule.admissions(step))
    assert source_steps == 12 and set(updates.values()) == {12}
    assert schedule.total_steps == (12 * len(targets) if schedule.sequential else 12)
    assert admissions == ([] if variant in ("R0M", "R1") else list(schedule.targets))


def test_matched_joint_exactly_matches_original_b_adamw_parameters():
    original, matched = make_model("B"), make_model("B")
    bank, other_bank = SourceCentroidBank(3, 5), SourceCentroidBank(3, 5)
    optimizer = torch.optim.AdamW(original.prompts.parameters(), lr=0.003, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)
    branches = BranchOptimizers(matched, 5)
    registry = TeacherRegistry(matched.prompts.targets, 3, 5)
    for _ in range(5):
        batch = torch.randn(6, 5), torch.arange(6) % 3
        targets = {d: torch.randn(6, 5) for d in original.prompts.targets}
        train_step(original, bank, optimizer, batch, targets)
        scheduler.step()
        controlled_step(matched, other_bank, registry, branches, batch, targets)
    for name, parameter in original.prompts.state_dict().items():
        torch.testing.assert_close(parameter, matched.prompts.state_dict()[name], rtol=0, atol=0)
    assert all(v == 5 for v in branches.updates.values()) and branches.step_calls == 20


def test_target_loss_never_trains_source_or_teacher_and_target_labels_rejected():
    model = make_model("B")
    registry = TeacherRegistry(model.prompts.targets, 3, 5)
    registry.commit(TeacherSnapshot.capture(model, "t2", 1))
    before = {n: p.clone() for n, p in model.prompts.named_parameters()}
    branches = BranchOptimizers(model, 5)
    bank = SourceCentroidBank(3, 5)
    controlled_step(model, bank, registry, branches, None, {"t1": torch.randn(5, 5)}, "uniform")
    for domain in ("s", "t2", "t3"):
        assert model.prompts.class_context(domain).grad is None
        for prefix in ("class_contexts", "domain_contexts"):
            key = f"{prefix}.{model.prompts.domain_keys[domain]}"
            assert torch.equal(before[key], model.prompts.state_dict()[key])
    assert registry.snapshots["t2"].text.grad is None and all(p.grad is None for p in model.clip.parameters())
    with pytest.raises(TypeError, match="never labels"):
        controlled_step(model, bank, registry, branches, None, {"t1": (torch.randn(5, 5), torch.zeros(5))})


def test_order_is_label_free_deterministic_and_manual_override_supported():
    caches = {d: cache(d) for d in ("t1", "t2", "t3")}
    text = torch.eye(3, 5)
    order = difficulty_order(caches, text, text, torch.tensor(3.0))
    assert order["order"] == ["t1", "t2", "t3"] and not order["uses_target_labels"]
    manual = difficulty_order(caches, text, text, torch.tensor(3.0), manual=["t3", "t1", "t2"])
    assert manual["order"] == ["t3", "t1", "t2"]
    assert all(not hasattr(c, "labels") for c in caches.values())


def test_registry_and_branch_optimizers_checkpoint_roundtrip(tmp_path):
    raw, labels = torch.randn(11, 5), torch.arange(11) % 3

    def setup():
        model = make_model("B")
        bank = SourceCentroidBank(3, 5)
        registry = TeacherRegistry(model.prompts.targets, 3, 5)
        branches = BranchOptimizers(model, 4)
        streams = {d: BatchStream(raw, 4, i, labels if d == "s" else None) for i, d in enumerate(model.prompts.domains)}
        return model, bank, registry, branches, streams

    def step(objects):
        model, bank, registry, branches, streams = objects
        controlled_step(
            model, bank, registry, branches, streams["s"].next_batch(),
            {d: streams[d].next_batch() for d in model.prompts.targets}, "distance",
        )

    original = setup()
    step(original)
    snap = TeacherSnapshot.capture(original[0], "t2", 1)
    result = rebuild_target_bank(cache("t2"), snap, original[0].scale, 3, threshold=0.1)
    original[2].commit(snap, result)
    torch.save({
        "prompts": original[0].prompts.state_dict(),
        "bank": original[1].state_dict(),
        "registry": original[2].state_dict(),
        "branches": original[3].state_dict(),
        "streams": {k: v.state_dict() for k, v in original[4].items()},
    }, tmp_path / "ckpt.pt")
    step(original)

    restored = setup()
    saved = torch.load(tmp_path / "ckpt.pt", map_location="cpu", weights_only=False)
    restored[0].prompts.load_state_dict(saved["prompts"])
    restored[1].load_state_dict(saved["bank"])
    restored[2].load_state_dict(saved["registry"], restored[0].scale.device)
    restored[3].load_state_dict(saved["branches"])
    for d, s in restored[4].items():
        s.load_state_dict(saved["streams"][d])
    assert restored[2].snapshots["t2"].version == snap.version
    step(restored)
    for name, value in original[0].prompts.state_dict().items():
        torch.testing.assert_close(value, restored[0].prompts.state_dict()[name], rtol=0, atol=0)
    torch.testing.assert_close(original[2].bank.centroids, restored[2].bank.centroids, rtol=0, atol=0)
    assert original[3].updates == restored[3].updates


def test_finished_sequential_target_stays_frozen():
    model = make_model("B")
    branches = BranchOptimizers(model, 4)
    before = model.prompts.class_context("t1").detach().clone()
    freeze_target(model, "t1")
    controlled_step(
        model, SourceCentroidBank(3, 5), TeacherRegistry(model.prompts.targets, 3, 5), branches,
        (torch.randn(5, 5), torch.arange(5) % 3), {"t2": torch.randn(5, 5)},
    )
    assert torch.equal(before, model.prompts.class_context("t1"))


def test_b_with_fixed_source_teacher_is_invariant_to_joint_sequential_and_reverse_order():
    raw = torch.randn(13, 5)

    def setup():
        model = make_model("B")
        optimizers = BranchOptimizers(model, 5)
        streams = {d: BatchStream(raw, 4, i) for i, d in enumerate(model.prompts.targets)}
        return model, optimizers, streams, SourceCentroidBank(3, 5), TeacherRegistry(model.prompts.targets, 3, 5)

    def update(objects, active):
        model, optimizers, streams, bank, registry = objects
        controlled_step(model, bank, registry, optimizers, None, {d: streams[d].next_batch() for d in active})

    joint, sequential, reverse = setup(), setup(), setup()
    for _ in range(5):
        update(joint, joint[0].prompts.targets)
    for objects, order in ((sequential, sequential[0].prompts.targets), (reverse, tuple(reversed(reverse[0].prompts.targets)))):
        for domain in order:
            for _ in range(5):
                update(objects, (domain,))
    for objects in (sequential, reverse):
        for name, value in joint[0].prompts.state_dict().items():
            torch.testing.assert_close(value, objects[0].prompts.state_dict()[name], rtol=0, atol=0)


def test_teacher_graph_e2h_and_entropy_gate_block_hard_to_easy_contamination():
    text = F.normalize(torch.eye(3, 5), dim=-1)
    # Order: easy (0.20) -> mid (0.27) -> hard (0.55)
    order = ("easy", "mid", "hard")
    entropies = {"easy": 0.20, "mid": 0.27, "hard": 0.55}

    reg_e2h = TeacherRegistry(order, 3, 5, teacher_graph="e2h", order=order, entropies=entropies)
    for d in order:
        reg_e2h.commit(snapshot(d, text))
    assert reg_e2h.references("easy") == []
    assert reg_e2h.references("mid") == ["easy"]
    assert reg_e2h.references("hard") == ["easy", "mid"]

    # entropy_gate with margin 0.10: mid (0.27) can still teach easy (0.20 + 0.10 = 0.30),
    # while hard (0.55) is blocked from teaching both easy and mid.
    reg_gate = TeacherRegistry(
        order, 3, 5, teacher_graph="entropy_gate", order=order, entropies=entropies, entropy_margin=0.10
    )
    for d in order:
        reg_gate.commit(snapshot(d, text))
    assert reg_gate.references("easy") == ["mid"]
    assert reg_gate.references("mid") == ["easy"]
    assert reg_gate.references("hard") == ["easy", "mid"]


def test_teacher_graph_ratio_gate_scale_invariance_and_zero_entropy():
    text = F.normalize(torch.eye(3, 5), dim=-1)
    order = ("easy", "mid", "hard")
    entropies = {"easy": 0.20, "mid": 0.27, "hard": 0.55}

    reg = TeacherRegistry(
        order, 3, 5, teacher_graph="ratio_gate", order=order, entropies=entropies, entropy_ratio=1.5
    )
    for d in order:
        reg.commit(snapshot(d, text))
    assert reg.references("easy") == ["mid"]
    assert reg.references("mid") == ["easy"]
    assert reg.references("hard") == ["easy", "mid"]

    # Scaling all entropies by 5.0 leaves the ratio-gated graph identical.
    scaled = {k: v * 5.0 for k, v in entropies.items()}
    reg_scaled = TeacherRegistry(
        order, 3, 5, teacher_graph="ratio_gate", order=order, entropies=scaled, entropy_ratio=1.5
    )
    for d in order:
        reg_scaled.commit(snapshot(d, text))
    for student in order:
        assert reg_scaled.references(student) == reg.references(student)

    # Zero-entropy guard: equal zero entropies can teach, positive hard domain is blocked.
    zero_ent = {"easy": 0.0, "mid": 0.0, "hard": 0.1}
    reg_zero = TeacherRegistry(
        order, 3, 5, teacher_graph="ratio_gate", order=order, entropies=zero_ent, entropy_ratio=1.5
    )
    for d in order:
        reg_zero.commit(snapshot(d, text))
    assert reg_zero.references("easy") == ["mid"]
    assert reg_zero.references("mid") == ["easy"]
    assert reg_zero.references("hard") == ["easy", "mid"]


def test_teacher_graph_soft_asym_weights_scale_invariance_and_limits():
    raw = cache().z_pre
    text = F.normalize(torch.eye(3, 5), dim=-1)
    base = F.normalize(torch.tensor([[1.0, 0.2, 0.0, 0.0, 0.0],
                                     [0.0, 1.0, 0.2, 0.0, 0.0],
                                     [0.0, 0.0, 1.0, 0.2, 0.0]]), dim=-1)
    source = F.normalize(torch.tensor([[0.8, 0.4, 0.0, 0.0, 0.0],
                                       [0.0, 0.8, 0.4, 0.0, 0.0],
                                       [0.0, 0.0, 0.8, 0.4, 0.0]]), dim=-1)
    t_mid = F.normalize(torch.tensor([[0.5, 0.0, 0.5, 0.0, 0.0],
                                      [0.0, 0.5, 0.0, 0.5, 0.0],
                                      [0.5, 0.0, 0.0, 0.5, 0.0]]), dim=-1)
    t_hard = F.normalize(torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.2],
                                       [0.2, 0.0, 0.0, 0.0, 1.0],
                                       [1.0, 0.2, 0.0, 0.0, 0.0]]), dim=-1)
    order = ("easy", "mid", "hard")
    entropies = {"easy": 0.20, "mid": 0.27, "hard": 0.55}
    scale = torch.tensor(3.0)
    source_bank = SourceCentroidBank(3, 5)
    source_bank.update(raw, torch.arange(3))

    def populate(reg):
        reg.commit(snapshot("easy", text), build_from_predictions(cache("easy"), torch.arange(3), torch.ones(3), 3, "easy:1", 1))
        reg.commit(snapshot("mid", t_mid), build_from_predictions(cache("mid"), torch.arange(3), torch.ones(3), 3, "mid:1", 1))
        reg.commit(snapshot("hard", t_hard), build_from_predictions(cache("hard"), torch.arange(3), torch.ones(3), 3, "hard:1", 1))

    # 1) asym_alpha=0.0 matches full uniform ensemble_spl exactly.
    reg_full = TeacherRegistry(order, 3, 5, teacher_graph="full", order=order, entropies=entropies)
    reg_zero = TeacherRegistry(order, 3, 5, teacher_graph="soft_asym", order=order, entropies=entropies, asym_alpha=0.0)
    populate(reg_full)
    populate(reg_zero)
    p_full, _ = ensemble_spl(raw, base, source, scale, source_bank, reg_full, "easy", "uniform")
    p_zero, _ = ensemble_spl(raw, base, source, scale, source_bank, reg_zero, "easy", "uniform")
    torch.testing.assert_close(p_zero, p_full, rtol=0, atol=1e-6)

    # 2) asym_alpha=3.0 gives exact analytical weights and is invariant to uniform entropy scaling.
    reg_sa = TeacherRegistry(order, 3, 5, teacher_graph="soft_asym", order=order, entropies=entropies, asym_alpha=3.0)
    populate(reg_sa)

    w_hard = reg_sa.teacher_weights("hard", reg_sa.references("hard"))
    torch.testing.assert_close(w_hard, torch.full((3,), 1.0 / 3.0))

    raw_expected = torch.tensor([
        1.0,
        math.exp(-3.0 * (0.27 / 0.20 - 1.0)),
        math.exp(-3.0 * (0.55 / 0.20 - 1.0)),
    ])
    expected_w = raw_expected / raw_expected.sum()
    p_sa, info_sa = ensemble_spl(raw, base, source, scale, source_bank, reg_sa, "easy", "uniform")
    assert not p_sa.requires_grad
    assert info_sa["domains"] == ["Source", "mid", "hard"]
    torch.testing.assert_close(info_sa["weights"][:, :, 0], expected_w.unsqueeze(0).expand(len(raw), -1))

    scaled = {k: v * 4.0 for k, v in entropies.items()}
    reg_sa_scaled = TeacherRegistry(order, 3, 5, teacher_graph="soft_asym", order=order, entropies=scaled, asym_alpha=3.0)
    populate(reg_sa_scaled)
    p_sa_scaled, info_sa_scaled = ensemble_spl(raw, base, source, scale, source_bank, reg_sa_scaled, "easy", "uniform")
    torch.testing.assert_close(p_sa_scaled, p_sa, rtol=0, atol=1e-6)
    torch.testing.assert_close(info_sa_scaled["weights"], info_sa["weights"], rtol=0, atol=1e-6)

    # 3) soft_asym also integrates cleanly in distance mode.
    p_dist, info_dist = ensemble_spl(raw, base, source, scale, source_bank, reg_sa, "easy", "distance", beta=1.0)
    assert torch.isfinite(p_dist).all()
    torch.testing.assert_close(info_dist["weights"].sum(1), torch.ones(len(raw), 3))


def test_teacher_graph_gated_asym_quality_gate_and_weights():
    raw = cache().z_pre
    text = F.normalize(torch.eye(3, 5), dim=-1)
    # 126 classes -> ln(126) ≈ 4.836, threshold H_j / ln(126) <= 0.20 => H_j <= 0.967
    # clean_a (0.49), clean_b (0.55): clean twin peers (ratio 1.12 <= 1.5, norm_h 0.114 <= 0.20) -> mutual
    # weak_a (1.15), weak_b (1.27): weak peers (ratio 1.10 <= 1.5, but norm_h > 0.23 > 0.20) -> forward-only!
    order = ("clean_a", "clean_b", "weak_a", "weak_b")
    entropies = {"clean_a": 0.49, "clean_b": 0.55, "weak_a": 1.15, "weak_b": 1.27}
    reg = TeacherRegistry(
        order, 126, 5, teacher_graph="gated_asym", order=order, entropies=entropies,
        entropy_ratio=1.5, asym_alpha=3.0, max_norm_entropy=0.20,
    )
    for d in order:
        reg.commit(snapshot(d, text))

    # clean_b can teach clean_a (clean twin peer), while weak_a/weak_b are blocked by both ratio and norm_h.
    assert reg.references("clean_a") == ["clean_b"]
    # weak_b cannot teach weak_a despite ratio 1.10 <= 1.5 because norm_h(weak_b) > 0.20.
    assert reg.references("weak_a") == ["clean_a", "clean_b"]
    # Forward E2H edges always survive for weak_b even though weak_a has norm_h > 0.20.
    assert reg.references("weak_b") == ["clean_a", "clean_b", "weak_a"]

    # Reverse peer clean_b -> clean_a uses exp(-3.0 * (0.55 / 0.49 - 1.0)).
    w_clean_a = reg.teacher_weights("clean_a", reg.references("clean_a"))
    expected_rev = math.exp(-3.0 * (0.55 / 0.49 - 1.0))
    expected_w = torch.tensor([1.0, expected_rev])
    expected_w = expected_w / expected_w.sum()
    torch.testing.assert_close(w_clean_a, expected_w)

    # Large-ratio peer (> 1.5) is blocked even when norm_h <= 0.20 (e.g., Office-31 DSLR=0.31, Amazon=0.51).
    o31_order = ("Webcam", "Amazon")
    o31_ent = {"Webcam": 0.31, "Amazon": 0.51}  # K=31 => norm_h(Amazon)=0.148 <= 0.20, but ratio=1.645 > 1.5
    reg_o31 = TeacherRegistry(
        o31_order, 31, 5, teacher_graph="gated_asym", order=o31_order, entropies=o31_ent,
        entropy_ratio=1.5, asym_alpha=3.0, max_norm_entropy=0.20,
    )
    for d in o31_order:
        reg_o31.commit(snapshot(d, text))
    assert reg_o31.references("Webcam") == []
    assert reg_o31.references("Amazon") == ["Webcam"]

    # ensemble_spl integrates cleanly with gated_asym on 3-class fixture (adjust K=126 registry is shapes-only, test 3-class here).
    reg_3 = TeacherRegistry(
        ("easy", "mid", "hard"), 3, 5, teacher_graph="gated_asym",
        order=("easy", "mid", "hard"), entropies={"easy": 0.15, "mid": 0.20, "hard": 0.55},
        entropy_ratio=1.5, asym_alpha=3.0, max_norm_entropy=0.20,
    )
    base = F.normalize(torch.eye(3, 5), dim=-1)
    source_bank = SourceCentroidBank(3, 5)
    source_bank.update(raw, torch.arange(3))
    for d in ("easy", "mid", "hard"):
        reg_3.commit(snapshot(d, text), build_from_predictions(cache(d), torch.arange(3), torch.ones(3), 3, f"{d}:1", 1))
    p_ga, info_ga = ensemble_spl(raw, base, text, torch.tensor(3.0), source_bank, reg_3, "easy", "uniform")
    assert info_ga["domains"] == ["Source", "mid"]
    torch.testing.assert_close(info_ga["weights"].sum(1), torch.ones(len(raw), 3))
