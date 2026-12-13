import json
import subprocess
import sys
from types import SimpleNamespace

from PIL import Image
import pytest
import torch
from torch.nn import functional as F

from clip_custom import clip as clip_mod
from clip_custom.model import CLIP as ClipModel
from mtda.engine import (
    CoupledTeacherSnapshot,
    CrossModalBranchOptimizers,
    CrossModalTeacherRegistry,
    SourceCentroidBank,
    SpatialTeacherSnapshot,
    pcte_a_step,
    pcte_b_step,
    runner,
)
from mtda.models import (
    CoupledPCTEModel,
    MTDAPromptGenerator,
    PromptCoupledVisualAdapter,
    SpatialPCTEModel,
)
from scripts.summarize import summarize
import train
from train import build_parser


def _save_img(path, size=(64, 64)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(48, 96, 144)).save(path)


def _fake_tokenize_factory():
    def _tokenize(texts):
        if isinstance(texts, str):
            texts = [texts]
        tokens = torch.zeros(len(texts), 77, dtype=torch.long)
        tokens[:, 0] = 1
        for i, text in enumerate(texts):
            words = text.split()
            for j, word in enumerate(words):
                tokens[i, j + 1] = 2 if word == "X" else 3 + (sum(word.encode()) % 100)
            tokens[i, len(words) + 1] = 127
        return tokens

    return _tokenize


def _tiny_clip(vit=False):
    model = ClipModel(
        embed_dim=16,
        image_resolution=64,
        vision_layers=1 if vit else (1, 1, 1, 1),
        vision_width=64 if vit else 8,
        vision_patch_size=16 if vit else None,
        context_length=77,
        vocab_size=128,
        transformer_width=16,
        transformer_heads=2,
        transformer_layers=1,
    )
    return model.float().eval().requires_grad_(False)


def _setup_3domain_root(tmp_path):
    data_root = tmp_path / "mini_office31"
    for domain in ("Amazon", "DSLR", "Webcam"):
        for cls in ("backpack", "bike", "calculator"):
            for i in range(4):
                _save_img(data_root / domain / "images" / cls / f"{i}.png")
    return data_root


def test_prompt_coupled_adapter_zero_init_apply_state_and_grads():
    torch.manual_seed(0)
    adapter = PromptCoupledVisualAdapter(visual_dim=16, text_width=16, bottleneck_dim=8, init_scale=0.1)
    raw = torch.randn(4, 16)
    dom_ctx = torch.randn(2, 16, requires_grad=True)

    # Zero-initialized coupling/up gives exact normalized identity at step 0.
    out0 = adapter(raw, dom_ctx)
    torch.testing.assert_close(out0, F.normalize(raw, dim=-1), atol=1e-6, rtol=1e-6)

    opt = torch.optim.AdamW([*adapter.parameters(), dom_ctx], lr=0.05)
    target_proj = torch.randn(16, 3)
    # Step 1 updates `up`; step 2 updates `down`/`coupling`/`gamma_v`; step 3 flows non-zero grads to `dom_ctx`.
    for _ in range(3):
        opt.zero_grad()
        out = adapter(raw, dom_ctx)
        loss = (out @ target_proj).sum()
        loss.backward()
        opt.step()

    opt.zero_grad()
    out_final = adapter(raw, dom_ctx)
    (out_final @ target_proj).sum().backward()
    for p in [*adapter.parameters(), dom_ctx]:
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert float(p.grad.abs().sum()) > 0

    state = {k: v.detach().clone() for k, v in adapter.state_dict().items()}
    torch.testing.assert_close(
        PromptCoupledVisualAdapter.apply_state(raw, dom_ctx, state),
        adapter(raw, dom_ctx),
        atol=1e-6,
        rtol=1e-6,
    )


def test_coupled_pcte_model_snapshot_isolation_and_frozen_clip(monkeypatch):
    monkeypatch.setattr(clip_mod, "tokenize", _fake_tokenize_factory())
    clip_model = _tiny_clip(vit=False)
    names = ["backpack", "bike", "calculator"]
    prompts = MTDAPromptGenerator(names, clip_model, clip_mod.tokenize, "Amazon", ["DSLR", "Webcam"], "B", seed=42, m1=2, m2=2)
    base_tokens = clip_mod.tokenize([f"A photo of a {n}" for n in names])
    model = CoupledPCTEModel(clip_model, prompts, base_tokens, adapter_dim=8)
    bank = SourceCentroidBank(len(names), 16)
    registry = CrossModalTeacherRegistry(CoupledTeacherSnapshot, ["DSLR", "Webcam"], len(names), 16)
    optimizers = CrossModalBranchOptimizers(model, model.adapter_parameters(), updates=4)

    raw_dslr = torch.randn(4, 16)
    snap = CoupledTeacherSnapshot.capture(model, "DSLR", step=1)
    registry.commit(snap, None)
    before_z = PromptCoupledVisualAdapter.apply_state(raw_dslr, snap.domain_context, snap.adapter_state)
    before_sim = before_z @ snap.text.T

    with pytest.raises(TypeError, match="never labels"):
        pcte_a_step(
            model,
            bank,
            registry,
            optimizers,
            (torch.randn(4, 16), torch.tensor([0, 1, 2, 0])),
            {"DSLR": (torch.randn(4, 16), torch.zeros(4, dtype=torch.long)), "Webcam": torch.randn(4, 16)},
        )

    out = pcte_a_step(
        model,
        bank,
        registry,
        optimizers,
        (torch.randn(4, 16), torch.tensor([0, 1, 2, 0])),
        {"DSLR": torch.randn(4, 16), "Webcam": torch.randn(4, 16)},
    )
    assert torch.isfinite(torch.tensor(out["total_loss"]))
    assert all(p.grad is None for p in model.clip.parameters())

    after_z = PromptCoupledVisualAdapter.apply_state(raw_dslr, snap.domain_context, snap.adapter_state)
    torch.testing.assert_close(after_z @ snap.text.T, before_sim, atol=1e-7, rtol=1e-7)


@pytest.mark.parametrize("vit", [False, True])
def test_spatial_pcte_model_resnet_and_vit_determinism_and_clip_frozen(monkeypatch, vit):
    monkeypatch.setattr(clip_mod, "tokenize", _fake_tokenize_factory())
    clip_model = _tiny_clip(vit=vit)
    names = ["backpack", "bike", "calculator"]
    prompts = MTDAPromptGenerator(names, clip_model, clip_mod.tokenize, "Amazon", ["DSLR", "Webcam"], "B", seed=42, m1=2, m2=2)
    base_tokens = clip_mod.tokenize([f"A photo of a {n}" for n in names])
    model = SpatialPCTEModel(clip_model, prompts, base_tokens, decoder_layers=1, transformer_width=16, transformer_heads=2)

    # Scratch _teacher_decoder must never appear in state_dict or parameters.
    assert not any("_teacher_decoder" in k for k in model.state_dict())
    teacher_ptrs = {p.data_ptr() for p in model._teacher_decoder.parameters()}
    assert not any(p.data_ptr() in teacher_ptrs for p in model.parameters())

    bank = SourceCentroidBank(len(names), 16)
    registry = CrossModalTeacherRegistry(SpatialTeacherSnapshot, ["DSLR", "Webcam"], len(names), 16)
    optimizers = CrossModalBranchOptimizers(model, model.decoder_parameters(), updates=4)

    img = torch.randn(3, 3, 64, 64)
    g, sp = model.encode_spatial(img)
    assert g.shape == (3, 16)
    assert sp.ndim == 4 and sp.shape[0] == 3 and sp.shape[1] == 16

    snap = SpatialTeacherSnapshot.capture(model, "DSLR", step=1)
    registry.commit(snap, None)
    model.eval()
    with torch.no_grad():
        eval_sim = model.forward_spatial_logits(g, sp, "DSLR") / model.scale
    model.train()
    snap_sim_while_train = model.score_with_snapshot(
        g, sp, snap.text_eos, snap.dom_ctx, snap.decoder_state, snap.gamma_v, snap.gamma_t
    )
    torch.testing.assert_close(snap_sim_while_train, eval_sim, atol=1e-6, rtol=1e-6)

    with pytest.raises(TypeError, match="never labels"):
        pcte_b_step(
            model,
            bank,
            registry,
            optimizers,
            model.encode_spatial(torch.randn(4, 3, 64, 64)),
            torch.tensor([0, 1, 2, 0]),
            {"DSLR": torch.randn(4, 16), "Webcam": model.encode_spatial(torch.randn(4, 3, 64, 64))},
        )

    out = pcte_b_step(
        model,
        bank,
        registry,
        optimizers,
        model.encode_spatial(torch.randn(4, 3, 64, 64)),
        torch.tensor([0, 1, 2, 0]),
        {
            "DSLR": model.encode_spatial(torch.randn(4, 3, 64, 64)),
            "Webcam": model.encode_spatial(torch.randn(4, 3, 64, 64)),
        },
    )
    assert torch.isfinite(torch.tensor(out["total_loss"]))
    assert all(p.grad is None for p in model.clip.parameters())
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.decoder_parameters())


@pytest.mark.parametrize("method", ["PCTE_A", "PCTE_B"])
def test_pcte_ab_end_to_end_pause_resume_and_summarize(monkeypatch, tmp_path, method):
    data_root = _setup_3domain_root(tmp_path)
    clip_model = _tiny_clip(vit=False)
    monkeypatch.setattr(clip_mod, "tokenize", _fake_tokenize_factory())

    def _fake_load(ckpt, device="cpu"):
        def _tf(im):
            return torch.zeros(3, 64, 64)

        return clip_model, _tf, "RN50", tmp_path / "RN50.pt", "fake_sha"

    monkeypatch.setattr(runner, "load_frozen_clip", _fake_load)

    cli = build_parser()
    common_flags = [
        "--method", method,
        "--teacher-graph", "gated_asym",
        "--dataset", "auto",
        "--data-root", str(data_root),
        "--clip-checkpoint", "RN50",
        "--source", "Amazon",
        "--device", "cpu",
        "--steps", "4",
        "--batch-size", "2",
        "--m1", "2",
        "--m2", "2",
        "--adapter-dim", "8",
        "--pcte-decoder-layers", "1",
        "--checkpoint-every", "2",
        "--eval-every", "0",
        "--workers", "0",
        "--output-dir", str(tmp_path / "runs"),
        "--cache-dir", str(tmp_path / "cache"),
    ]
    args_pause = cli.parse_args([*common_flags, "--stop-after", "2"])
    run_dir = runner.run_experiment(args_pause)
    assert (run_dir / "last.pt").exists()
    assert not (run_dir / "metrics.json").exists()

    args_resume = cli.parse_args([*common_flags, "--resume"])
    run_dir2 = runner.run_experiment(args_resume)
    assert run_dir2 == run_dir
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["status"] == "complete"
    assert metrics["checkpoint_prediction_roundtrip"] is True
    assert metrics["config"]["target_training_ground_truth"] is False
    assert metrics["effective_updates"] == {"Amazon": 4, "DSLR": 4, "Webcam": 4}
    assert set(metrics["targets"]) == {"DSLR", "Webcam"}

    summary = summarize(tmp_path / "runs", tmp_path / "reports")
    assert ("office31", "RN50") in summary
    label = f"{method}_ga3_h0.2"
    macro_all = next(r for r in summary[("office31", "RN50")]["macro"] if r["source"] == "All")
    assert macro_all[label] is not None


def test_pcte_ab_cli_validation_and_matrix_dry_run(monkeypatch, tmp_path):
    for bad_flag in (["--im-weight", "-0.1"], ["--pcte-decoder-layers", "0"], ["--pseudo-threshold", "1.5"]):
        with pytest.raises(SystemExit):
            monkeypatch.setattr(
                sys,
                "argv",
                ["train.py", "--data-root", str(tmp_path), "--clip-checkpoint", "RN50", "--source", "Amazon", *bad_flag],
            )
            train.main()

    data_root = _setup_3domain_root(tmp_path)
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_matrix.py",
            "--dataset", "auto",
            "--data-root", str(data_root),
            "--clip-checkpoint", "RN50",
            "--methods", "R4", "PCTE_A", "PCTE_B",
            "--teacher-graph", "gated_asym",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert len(payload["jobs"]) == 9


def test_pcte_b_v2_shared_prompt_ind_selfmix_and_refresh(monkeypatch, tmp_path):
    monkeypatch.setattr(clip_mod, "tokenize", _fake_tokenize_factory())
    clip_model = _tiny_clip(vit=False)
    names = ["backpack", "bike", "calculator"]
    prompts = MTDAPromptGenerator(names, clip_model, clip_mod.tokenize, "Amazon", ["DSLR", "Webcam"], "A", seed=42, m1=2, m2=2)
    base_tokens = clip_mod.tokenize([f"A photo of a {n}" for n in names])
    model = SpatialPCTEModel(
        clip_model,
        prompts,
        base_tokens,
        decoder_layers=1,
        transformer_width=16,
        transformer_heads=2,
        tokenize=clip_mod.tokenize,
        use_domain_prior=True,
    )
    assert not torch.equal(model.prior_features("DSLR"), model.base_features)

    bank = SourceCentroidBank(len(names), 16)
    registry = CrossModalTeacherRegistry(
        SpatialTeacherSnapshot,
        ["DSLR", "Webcam"],
        len(names),
        16,
        entropies={"DSLR": 0.1, "Webcam": 0.8},
    )
    optimizers = CrossModalBranchOptimizers(model, model.decoder_parameters(), updates=4)
    assert optimizers.class_optimizer is not None

    out = pcte_b_step(
        model,
        bank,
        registry,
        optimizers,
        model.encode_spatial(torch.randn(4, 3, 64, 64)),
        torch.tensor([0, 1, 2, 0]),
        {
            "DSLR": model.encode_spatial(torch.randn(4, 3, 64, 64)),
            "Webcam": model.encode_spatial(torch.randn(4, 3, 64, 64)),
        },
        pseudo_weight=1.0,
        im_weight=1.0,
        step=3,
        total_steps=4,
        ind_weight=1.0,
        self_mix_max=0.9,
        self_mix_gamma=2.0,
    )
    assert torch.isfinite(torch.tensor(out["total_loss"]))
    assert all(p.grad is None for p in model.clip.parameters())
    assert prompts.class_contexts["shared"].grad is not None and torch.isfinite(prompts.class_contexts["shared"].grad).all()
    assert all(v > 0 for v in out["target_ind"].values())

    # End-to-end pause/resume with v2 flags + teacher refresh + run-tag
    data_root = _setup_3domain_root(tmp_path)

    def _fake_load(ckpt, device="cpu"):
        def _tf(im):
            return torch.zeros(3, 64, 64)

        return clip_model, _tf, "RN50", tmp_path / "RN50.pt", "fake_sha"

    monkeypatch.setattr(runner, "load_frozen_clip", _fake_load)
    cli = build_parser()
    flags = [
        "--method", "PCTE_B",
        "--teacher-graph", "gated_asym",
        "--pcte-prompt-variant", "A",
        "--domain-prior",
        "--im-weight", "1.0",
        "--pseudo-weight", "1.0",
        "--ind-weight", "1.0",
        "--self-mix-max", "0.9",
        "--self-mix-gamma", "2.0",
        "--teacher-refresh-interval", "2",
        "--run-tag", "v2_m123",
        "--dataset", "auto",
        "--data-root", str(data_root),
        "--clip-checkpoint", "RN50",
        "--source", "Amazon",
        "--device", "cpu",
        "--steps", "4",
        "--batch-size", "2",
        "--m1", "2",
        "--m2", "2",
        "--pcte-decoder-layers", "1",
        "--checkpoint-every", "2",
        "--eval-every", "0",
        "--workers", "0",
        "--output-dir", str(tmp_path / "runs_v2"),
        "--cache-dir", str(tmp_path / "cache_v2"),
    ]
    run_dir = runner.run_experiment(cli.parse_args([*flags, "--stop-after", "2"]))
    assert (run_dir / "last.pt").exists()
    assert not (run_dir / "metrics.json").exists()

    run_dir2 = runner.run_experiment(cli.parse_args([*flags, "--resume"]))
    assert run_dir2 == run_dir
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["status"] == "complete"
    assert metrics["checkpoint_prediction_roundtrip"] is True
    assert metrics["config"]["prompt_variant"] == "A"
    assert metrics["config"]["method"] == "PCTE_B_ga3_h0.2_v2_m123"
    events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines() if line.strip()]
    event_types = {e["event"] for e in events}
    assert "admission" in event_types and "refresh" in event_types

    summary = summarize(tmp_path / "runs_v2", tmp_path / "reports_v2")
    macro_all = next(r for r in summary[("office31", "RN50")]["macro"] if r["source"] == "All")
    assert macro_all["PCTE_B_ga3_h0.2_v2_m123"] is not None


def test_teacher_graph_none_disables_cross_target_teachers(monkeypatch):
    monkeypatch.setattr(clip_mod, "tokenize", _fake_tokenize_factory())
    clip_model = _tiny_clip(vit=False)
    names = ["backpack", "bike", "calculator"]
    prompts = MTDAPromptGenerator(names, clip_model, clip_mod.tokenize, "Amazon", ["DSLR", "Webcam"], "A", seed=42, m1=2, m2=2)
    base_tokens = clip_mod.tokenize([f"A photo of a {n}" for n in names])
    model = SpatialPCTEModel(
        clip_model,
        prompts,
        base_tokens,
        decoder_layers=1,
        transformer_width=16,
        transformer_heads=2,
        tokenize=clip_mod.tokenize,
        use_domain_prior=True,
    )
    bank = SourceCentroidBank(len(names), 16)
    registry = CrossModalTeacherRegistry(
        SpatialTeacherSnapshot,
        ["DSLR", "Webcam"],
        len(names),
        16,
        teacher_graph="none",
        entropies={"DSLR": 0.1, "Webcam": 0.8},
    )
    for dom in ("DSLR", "Webcam"):
        registry.commit(SpatialTeacherSnapshot.capture(model, dom, step=10), None)
        assert registry.references(dom) == []
        torch.testing.assert_close(registry.teacher_weights(dom, []), torch.tensor([1.0]))

    assert (
        runner._method_label(SimpleNamespace(method="PCTE_B", teacher_graph="none", run_tag="v2_m123_no_teachers"))
        == "PCTE_B_none_v2_m123_no_teachers"
    )

    optimizers = CrossModalBranchOptimizers(model, model.decoder_parameters(), updates=4)
    out = pcte_b_step(
        model,
        bank,
        registry,
        optimizers,
        model.encode_spatial(torch.randn(4, 3, 64, 64)),
        torch.tensor([0, 1, 2, 0]),
        {
            "DSLR": model.encode_spatial(torch.randn(4, 3, 64, 64)),
            "Webcam": model.encode_spatial(torch.randn(4, 3, 64, 64)),
        },
        pseudo_weight=1.0,
        im_weight=1.0,
        step=2,
        total_steps=4,
        ind_weight=1.0,
        self_mix_max=0.9,
        self_mix_gamma=2.0,
    )
    assert torch.isfinite(torch.tensor(out["total_loss"]))
    assert all(p.grad is None for p in model.clip.parameters())

