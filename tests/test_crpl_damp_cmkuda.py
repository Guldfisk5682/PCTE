import json
import subprocess
import sys

from PIL import Image
import pytest
import torch

from clip_custom import clip as clip_mod
from clip_custom.model import CLIP as ClipModel
from mtda.competitors import experiment as comp_exp
from mtda.competitors.damp_cmkuda import (
    CMKUDAMTDA,
    CausalDisentangler,
    DAMPMTDA,
    FrozenResNetSpatialEncoder,
)
from mtda.engine import SourceCentroidBank, crpl_step, exact_emd2, runner
from mtda.models import MTDAPromptGenerator, PromptModel
from scripts.summarize import summarize
from train import build_parser
import train


def _save_tiny_img(path, size=(64, 64)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(32, 64, 128)).save(path)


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


def _tiny_resnet_clip():
    model = ClipModel(
        embed_dim=16,
        image_resolution=64,
        vision_layers=(1, 1, 1, 1),
        vision_width=8,
        vision_patch_size=None,
        context_length=77,
        vocab_size=128,
        transformer_width=16,
        transformer_heads=2,
        transformer_layers=1,
    )
    return model.float().eval().requires_grad_(False)


def test_exact_emd2_value_and_envelope_gradient():
    # For 2x2 diagonal-cheaper cost matrix, uniform marginals a=b=[0.5, 0.5] give P* = diag(0.5, 0.5).
    cost = torch.tensor([[0.1, 0.9], [0.8, 0.2]], dtype=torch.float32, requires_grad=True)
    w = exact_emd2(cost)
    assert float(w) == pytest.approx(0.5 * 0.1 + 0.5 * 0.2, abs=1e-6)
    w.backward()
    expected_grad = torch.tensor([[0.5, 0.0], [0.0, 0.5]], dtype=torch.float32)
    torch.testing.assert_close(cost.grad, expected_grad, atol=1e-6, rtol=1e-6)


def test_crpl_step_rejects_target_labels_and_keeps_clip_frozen(monkeypatch):
    monkeypatch.setattr(clip_mod, "tokenize", _fake_tokenize_factory())
    clip_model = _tiny_resnet_clip()
    names = ["backpack", "bike", "calculator"]
    prompts = MTDAPromptGenerator(names, clip_model, clip_mod.tokenize, "Amazon", ["DSLR", "Webcam"], "A", seed=42, m1=2, m2=2)
    base_tokens = clip_mod.tokenize([f"A photo of a {n}" for n in names])
    model = PromptModel(clip_model, prompts, base_tokens)
    bank = SourceCentroidBank(len(names), 16)
    optimizer = torch.optim.AdamW(model.prompts.parameters(), lr=0.003)

    src_x = torch.randn(4, 16)
    src_y = torch.tensor([0, 1, 2, 0])
    with pytest.raises(TypeError, match="never labels"):
        crpl_step(
            model,
            bank,
            optimizer,
            (src_x, src_y),
            {"DSLR": (torch.randn(4, 16), torch.zeros(4, dtype=torch.long)), "Webcam": torch.randn(4, 16)},
        )

    out = crpl_step(
        model,
        bank,
        optimizer,
        (src_x, src_y),
        {"DSLR": torch.randn(4, 16), "Webcam": torch.randn(4, 16)},
        lambda_target=0.5,
        ot_weight=0.5,
    )
    assert out["ot_loss"] >= 0.0
    assert out["loss"] > 0.0
    assert all(p.grad is None for p in model.clip.parameters())


def test_frozen_resnet_spatial_encoder_matches_clip_encode_image():
    clip_model = _tiny_resnet_clip()
    spatial_enc = FrozenResNetSpatialEncoder(clip_model)
    images = torch.randn(3, 3, 64, 64)
    with torch.no_grad():
        expected = clip_model.encode_image(images).float()
        global_feat, spatial_feat = spatial_enc(images)
    assert spatial_feat.shape == (3, 16, 2, 2)
    torch.testing.assert_close(global_feat, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("n_cls", [5, 31, 65, 126])
def test_causal_disentangler_arbitrary_classes_and_compact_params(n_cls):
    disentangler = CausalDisentangler(dim=256, n_tokens=n_cls)
    assert not any(isinstance(m, torch.nn.AdaptiveAvgPool2d) for m in disentangler.modules())
    param_count = sum(p.numel() for p in disentangler.parameters())
    assert param_count < 500_000
    prior = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        f1, b1, e1, b_vis = disentangler(torch.randn(2, 1, 256))
        assert f1.shape == b1.shape == e1.shape == (2, 256)
        assert b_vis.shape == (2, 1, 256)

        f2, b2, e2, b_txt = disentangler(torch.randn(2, n_cls, 256))
        assert f2.shape == b2.shape == e2.shape == (2, 256)
        assert b_txt.shape == (2, n_cls, 256)
        (b_vis.sum() + b_txt.sum() + f1.sum() + e2.sum()).backward()
    finally:
        torch.use_deterministic_algorithms(prior)


@pytest.mark.parametrize("cls", [DAMPMTDA, CMKUDAMTDA])
def test_damp_and_cmkuda_losses_gradients_and_tail_eval(monkeypatch, cls):
    monkeypatch.setattr(clip_mod, "tokenize", _fake_tokenize_factory())
    clip_model = _tiny_resnet_clip()
    model = cls(
        clip_model=clip_model,
        clip_module=clip_mod,
        classnames=["backpack", "bike", "calculator"],
        source="Amazon",
        targets=["DSLR", "Webcam"],
        threshold=0.6,
        u_weight=1.0,
        n_ctx=2,
        transformer_layers=1,
    )
    src_spatial = model.encode_spatial(torch.randn(3, 3, 64, 64))
    tgt_spatial = {
        "DSLR": model.encode_spatial(torch.randn(3, 3, 64, 64)),
        "Webcam": model.encode_spatial(torch.randn(2, 3, 64, 64)),
    }
    src_labels = torch.tensor([0, 1, 2])

    model.train()
    loss, comps = model.compute_loss(src_spatial, src_labels, tgt_spatial, step=1, total_steps=4)
    assert torch.isfinite(loss)
    assert "loss_x" in comps and "loss_u" in comps
    if cls is CMKUDAMTDA:
        assert {"loss_causal", "loss_unimos", "loss_evi"} <= set(comps)
    loss.backward()
    assert all(p.grad is None for p in model.clip.parameters())
    assert any(p.grad is not None for p in model.trainable_parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.trainable_parameters())

    # Tail batch of size 1 during evaluation must succeed cleanly
    model.eval()
    logits = model.predict_logits(torch.randn(1, 3, 64, 64))
    assert logits.shape == (1, 3)


@pytest.mark.parametrize("cls", [DAMPMTDA, CMKUDAMTDA])
def test_damp_and_cmkuda_backward_loss_matches_compute_loss_gradients(monkeypatch, cls):
    monkeypatch.setattr(clip_mod, "tokenize", _fake_tokenize_factory())
    torch.manual_seed(7)
    clip_model = _tiny_resnet_clip()
    kwargs = dict(
        clip_model=clip_model,
        clip_module=clip_mod,
        classnames=["backpack", "bike", "calculator"],
        source="Amazon",
        targets=["DSLR", "Webcam"],
        threshold=0.6,
        u_weight=1.0,
        n_ctx=2,
        transformer_layers=1,
    )
    m_ref = cls(**kwargs)
    m_acc = cls(**kwargs)
    m_acc.load_trainable_state_dict(m_ref.trainable_state_dict())

    src_img = torch.randn(3, 3, 64, 64)
    tgt_imgs = {"DSLR": torch.randn(3, 3, 64, 64), "Webcam": torch.randn(2, 3, 64, 64)}
    src_labels = torch.tensor([0, 1, 2])

    src_spatial = m_ref.encode_spatial(src_img)
    tgt_spatial = {d: m_ref.encode_spatial(img) for d, img in tgt_imgs.items()}

    m_ref.eval()
    m_acc.eval()
    loss_ref, comps_ref = m_ref.compute_loss(src_spatial, src_labels, tgt_spatial, step=2, total_steps=4)
    loss_ref.backward()

    loss_acc, comps_acc = m_acc.backward_loss(src_spatial, src_labels, tgt_spatial, step=2, total_steps=4)
    assert loss_acc == pytest.approx(float(loss_ref.detach()), abs=1e-5)
    for k in comps_ref:
        assert comps_acc[k] == pytest.approx(comps_ref[k], abs=1e-5)

    for p_ref, p_acc in zip(m_ref.trainable_parameters(), m_acc.trainable_parameters()):
        if p_ref.grad is None:
            assert p_acc.grad is None
        else:
            assert p_acc.grad is not None
            torch.testing.assert_close(p_acc.grad, p_ref.grad, atol=1e-4, rtol=1e-4)


def _setup_synthetic_3domain_root(tmp_path):
    data_root = tmp_path / "mini_office31"
    for domain in ("Amazon", "DSLR", "Webcam"):
        for cls in ("backpack", "bike", "calculator"):
            for i in range(4):
                _save_tiny_img(data_root / domain / "images" / cls / f"{i}.png")
    return data_root


@pytest.mark.parametrize("method", ["CRPL", "DAMP", "CMKUDA"])
def test_end_to_end_pause_resume_and_summarize(monkeypatch, tmp_path, method):
    data_root = _setup_synthetic_3domain_root(tmp_path)
    clip_model = _tiny_resnet_clip()
    fake_tok = _fake_tokenize_factory()
    monkeypatch.setattr(clip_mod, "tokenize", fake_tok)

    def _fake_load(ckpt, device="cpu"):
        def _tf(im):
            return torch.zeros(3, 64, 64)

        return clip_model, _tf, "RN50", tmp_path / "RN50.pt", "fake_sha"

    monkeypatch.setattr(runner, "load_frozen_clip", _fake_load)
    monkeypatch.setattr(comp_exp, "load_frozen_clip", _fake_load)

    cli = build_parser()
    common_flags = [
        "--method", method,
        "--dataset", "auto",
        "--data-root", str(data_root),
        "--clip-checkpoint", "RN50",
        "--source", "Amazon",
        "--device", "cpu",
        "--steps", "2",
        "--batch-size", "2",
        "--m1", "2",
        "--m2", "2",
        "--damp-n-ctx", "2",
        "--damp-decoder-layers", "1",
        "--checkpoint-every", "1",
        "--eval-every", "1",
        "--workers", "0",
        "--output-dir", str(tmp_path / "runs"),
        "--cache-dir", str(tmp_path / "cache"),
    ]
    args_pause = cli.parse_args([*common_flags, "--stop-after", "1"])
    run_dir = comp_exp.run(args_pause) if method in ("DAMP", "CMKUDA") else runner.run_experiment(args_pause)
    assert (run_dir / "last.pt").exists()
    assert not (run_dir / "metrics.json").exists()

    args_resume = cli.parse_args([*common_flags, "--resume"])
    run_dir2 = comp_exp.run(args_resume) if method in ("DAMP", "CMKUDA") else runner.run_experiment(args_resume)
    assert run_dir2 == run_dir
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["status"] == "complete"
    assert set(metrics["targets"]) == {"DSLR", "Webcam"}
    assert metrics["config"]["target_training_ground_truth"] is False

    summary = summarize(tmp_path / "runs", tmp_path / "reports")
    assert ("office31", "RN50") in summary
    macro_all = next(r for r in summary[("office31", "RN50")]["macro"] if r["source"] == "All")
    assert macro_all[method] is not None


def test_cli_validation_and_matrix_dry_run_for_new_baselines(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        monkeypatch.setattr(
            sys,
            "argv",
            ["train.py", "--data-root", str(tmp_path), "--clip-checkpoint", "RN50", "--source", "Amazon", "--ot-weight", "-0.1"],
        )
        train.main()

    data_root = _setup_synthetic_3domain_root(tmp_path)
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_matrix.py",
            "--dataset", "auto",
            "--data-root", str(data_root),
            "--clip-checkpoint", "RN50",
            "--methods", "CRPL", "DAMP", "CMKUDA",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert len(payload["jobs"]) == 9
