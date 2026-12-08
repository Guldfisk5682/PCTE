import json
import sys
from types import SimpleNamespace

from PIL import Image
import pytest
import torch
from torch import nn

from mtda.competitors.cache import frozen_features
from mtda.data import resolve_dataset
from mtda.engine import TeacherRegistry, runner
from mtda.models import infer_clip_backbone
from scripts.run_matrix import build_jobs
from scripts.summarize import summarize
import train
from train import build_parser


def _save_tiny_img(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8)).save(path)


def test_office31_images_subdir_and_label_free_targets(tmp_path):
    for domain in ("amazon", "dslr", "webcam"):
        for c in range(31):
            _save_tiny_img(tmp_path / domain / "images" / f"cls_{c:02d}" / f"{domain}_{c}.png")
    resolved = resolve_dataset(tmp_path, dataset="office31")
    assert resolved.name == "office31"
    assert resolved.domain_names == ("Amazon", "DSLR", "Webcam")
    assert len(resolved.classnames) == 31
    unlabeled = resolved.unlabeled_dataset("DSLR")
    assert set(vars(unlabeled)) == {"paths", "transform"}
    assert len(unlabeled) == 31
    labeled = resolved.labeled_dataset("Amazon", transform=None)
    assert len(labeled.labels) == 31


def test_domainnet126_filelist_splits_and_label_isolation(tmp_path):
    list_dir = tmp_path / "image_list"
    list_dir.mkdir()
    domains = ("clipart", "painting", "real", "sketch")
    for domain in domains:
        train_lines, test_lines = [], []
        for c in range(126):
            cname = f"cls_{c:03d}"
            rel1 = f"{domain}/{cname}/img_train.png"
            rel2 = f"{domain}/{cname}/img_test.png"
            _save_tiny_img(tmp_path / rel1)
            _save_tiny_img(tmp_path / rel2)
            train_lines.append(f"{rel1} {c}")
            test_lines.append(f"{rel2} {c}")
        (list_dir / f"{domain}_train.txt").write_text("\n".join(train_lines) + "\n")
        (list_dir / f"{domain}_test.txt").write_text("\n".join(test_lines) + "\n")

    resolved_all = resolve_dataset(tmp_path, dataset="domainnet126", split="all")
    assert resolved_all.name == "domainnet126"
    assert resolved_all.domain_names == ("Clipart", "Painting", "Real", "Sketch")
    assert len(resolved_all.classnames) == 126
    assert len(resolved_all.unlabeled_dataset("Clipart")) == 252
    assert resolved_all.layout == "filelist:all"

    resolved_train = resolve_dataset(tmp_path, dataset="auto", split="train")
    assert resolved_train.name == "domainnet126"
    assert len(resolved_train.unlabeled_dataset("Real")) == 126
    unlabeled = resolved_train.unlabeled_dataset("Sketch")
    assert set(vars(unlabeled)) == {"paths", "transform"}


def test_backbone_inference_rn50_rn101_vit_and_adclip_check(tmp_path):
    def make_resnet(layers, out_dim):
        visual = SimpleNamespace(
            layer1=nn.ModuleList([nn.Identity()] * layers[0]),
            layer2=nn.ModuleList([nn.Identity()] * layers[1]),
            layer3=nn.ModuleList([nn.Identity()] * layers[2]),
            layer4=nn.ModuleList([nn.Identity()] * layers[3]),
            attnpool=SimpleNamespace(c_proj=SimpleNamespace(out_features=out_dim)),
        )
        return SimpleNamespace(visual=visual)

    def make_vit(patch, layers, width, res=224):
        visual = SimpleNamespace(
            conv1=SimpleNamespace(kernel_size=(patch, patch), out_channels=width),
            transformer=SimpleNamespace(resblocks=[None] * layers),
            input_resolution=res,
        )
        return SimpleNamespace(visual=visual)

    assert infer_clip_backbone(make_resnet((3, 4, 6, 3), 1024)) == "RN50"
    assert infer_clip_backbone(make_resnet((3, 4, 23, 3), 512)) == "RN101"
    assert infer_clip_backbone(make_vit(16, 12, 768)) == "ViT-B/16"

    # AD-CLIP statistics check must reject ViT while accepting ResNet shapes
    img_path = tmp_path / "a.png"
    _save_tiny_img(img_path)
    from mtda.data import UnlabeledImages

    class DummyViT(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = SimpleNamespace(conv1=SimpleNamespace(kernel_size=(16, 16), out_channels=768))
            self.logit_scale = nn.Parameter(torch.tensor(1.0))

        @property
        def dtype(self):
            return torch.float32

        def encode_image(self, x):
            return torch.ones(len(x), 512)

    ds = UnlabeledImages([img_path], transform=lambda im: torch.zeros(3, 8, 8))
    with pytest.raises(ValueError, match="ResNet"):
        frozen_features(ds, DummyViT(), tmp_path / "cache", "sha", workers=0, statistics=True, backbone="ViT-B/16")


class MockCLIP(nn.Module):
    def __init__(self, embed_dim=6, width=8, layers=(3, 4, 23, 3)):
        super().__init__()
        self.visual = SimpleNamespace(
            layer1=nn.ModuleList([nn.Identity()] * layers[0]),
            layer2=nn.ModuleList([nn.Identity()] * layers[1]),
            layer3=nn.ModuleList([nn.Identity()] * layers[2]),
            layer4=nn.ModuleList([nn.Identity()] * layers[3]),
            attnpool=SimpleNamespace(c_proj=SimpleNamespace(out_features=embed_dim)),
        )
        self.token_embedding = nn.Embedding(128, width)
        self.positional_embedding = nn.Parameter(torch.randn(77, width) * 0.01)
        self.transformer = nn.Linear(width, width)
        self.ln_final = nn.LayerNorm(width)
        self.text_projection = nn.Parameter(torch.randn(width, embed_dim))
        self.logit_scale = nn.Parameter(torch.tensor(1.0))

    @property
    def dtype(self):
        return torch.float32

    def encode_image(self, images):
        return torch.randn(len(images), self.text_projection.shape[1])

    def encode_text(self, tokens):
        x = self.token_embedding(tokens) + self.positional_embedding
        x = self.ln_final(self.transformer(x))
        return x[torch.arange(len(x)), tokens.argmax(-1)] @ self.text_projection


def test_end_to_end_r4_inline_order_and_resume_on_custom_3_domain(monkeypatch, tmp_path):
    data_root = tmp_path / "mini_office31"
    for domain in ("Amazon", "DSLR", "Webcam"):
        for cls in ("backpack", "bike", "calculator"):
            for i in range(4):
                _save_tiny_img(data_root / domain / "images" / cls / f"{i}.png")

    clip_model = MockCLIP(embed_dim=6, width=8, layers=(3, 4, 23, 3))

    def fake_tokenize(texts):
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

    monkeypatch.setattr(runner, "load_frozen_clip", lambda ckpt, device="cpu": (
        clip_model, lambda im: torch.zeros(3, 8, 8), "RN101", tmp_path / "RN101.pt", "fake_sha"
    ))
    import clip_custom.clip as clip_mod
    monkeypatch.setattr(clip_mod, "tokenize", fake_tokenize)

    cli = build_parser()
    # 1) Run with --stop-after 3 (2 targets -> auto fractions [1/3, 2/3] -> steps 2 and 4!)
    args = cli.parse_args([
        "--method", "R4",
        "--dataset", "auto",
        "--data-root", str(data_root),
        "--clip-checkpoint", "RN101",
        "--source", "Amazon",
        "--device", "cpu",
        "--steps", "6",
        "--batch-size", "2",
        "--m1", "2",
        "--m2", "2",
        "--stop-after", "3",
        "--eval-every", "2",
        "--checkpoint-every", "2",
        "--workers", "0",
        "--output-dir", str(tmp_path / "runs"),
        "--cache-dir", str(tmp_path / "cache"),
    ])
    run_dir = runner.run_experiment(args)
    assert not (run_dir / "metrics.json").exists()
    assert (run_dir / "last.pt").exists()

    # 2) Resume to step 6
    args_resume = cli.parse_args([
        "--method", "R4",
        "--dataset", "auto",
        "--data-root", str(data_root),
        "--clip-checkpoint", "RN101",
        "--source", "Amazon",
        "--device", "cpu",
        "--steps", "6",
        "--batch-size", "2",
        "--m1", "2",
        "--m2", "2",
        "--eval-every", "2",
        "--checkpoint-every", "2",
        "--workers", "0",
        "--resume",
        "--output-dir", str(tmp_path / "runs"),
        "--cache-dir", str(tmp_path / "cache"),
    ])
    run_dir2 = runner.run_experiment(args_resume)
    assert run_dir2 == run_dir
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["status"] == "complete"
    assert metrics["config"]["backbone"] == "RN101"
    assert metrics["config"]["admission_steps"] == [2, 4]
    assert set(metrics["targets"]) == {"DSLR", "Webcam"}


def test_matrix_jobs_and_unified_summarizer(tmp_path):
    jobs = build_jobs(("Amazon", "DSLR", "Webcam"), ("B", "R4", "C"), ("Amazon", "DSLR"), (42, 43))
    # B: 2 sources, R4: 2 sources, C: 2 * 2 targets = 4 -> 8 jobs per seed -> 16 total
    assert len(jobs) == 16

    runs_dir = tmp_path / "runs"
    for seed in (42, 43):
        for backbone in ("RN50", "RN101"):
            for method, offset in (("B", 0.0), ("R4", 0.05)):
                for src in ("Amazon", "DSLR", "Webcam"):
                    targets = [d for d in ("Amazon", "DSLR", "Webcam") if d != src]
                    p = runs_dir / "office31" / backbone / method / src / f"seed_{seed}"
                    p.mkdir(parents=True)
                    metrics = {
                        "config": {"dataset": "office31", "backbone": backbone, "method": method, "source": src, "seed": seed},
                        "targets": {t: {"accuracy": 0.70 + offset + 0.01 * (seed - 42), "zero_shot": 0.65} for t in targets},
                        "training_seconds": 1.0,
                        "peak_memory_bytes": 100,
                    }
                    (p / "metrics.json").write_text(json.dumps(metrics))

    # Coexistence of explicit zero_shot runs and trained runs with embedded zero_shot must not collide
    for src in ("Amazon", "DSLR", "Webcam"):
        targets = [d for d in ("Amazon", "DSLR", "Webcam") if d != src]
        p = runs_dir / "office31" / "RN50" / "zero_shot" / src / "seed_42"
        p.mkdir(parents=True)
        (p / "metrics.json").write_text(json.dumps({
            "method": "zero_shot", "dataset": "office31", "backbone": "RN50", "source": src,
            "targets": {t: {"accuracy": 0.65, "zero_shot": 0.65} for t in targets},
        }))

    result = summarize(runs_dir, tmp_path / "reports")
    assert set(result) == {("office31", "RN50"), ("office31", "RN101")}
    macro_all = next(r for r in result[("office31", "RN101")]["macro"] if r["source"] == "All")
    assert macro_all["B"] == pytest.approx(70.5)
    assert macro_all["R4"] == pytest.approx(75.5)
    assert macro_all["zero_shot"] == pytest.approx(65.0)


def test_scale_free_teacher_graph_cli_labels_and_validation(monkeypatch):
    cli = build_parser()
    args_rg = cli.parse_args([
        "--method", "R4", "--data-root", ".", "--clip-checkpoint", "RN50",
        "--source", "Art", "--teacher-graph", "ratio_gate", "--entropy-ratio", "1.5",
    ])
    assert runner._method_label(args_rg) == "R4_rg1.5"

    args_sa = cli.parse_args([
        "--method", "R4", "--data-root", ".", "--clip-checkpoint", "RN50",
        "--source", "Art", "--teacher-graph", "soft_asym", "--asym-alpha", "3.0",
    ])
    assert runner._method_label(args_sa) == "R4_sa3"

    args_r0m = cli.parse_args([
        "--method", "R0M", "--data-root", ".", "--clip-checkpoint", "RN50",
        "--source", "Art", "--teacher-graph", "ratio_gate", "--entropy-ratio", "1.5",
    ])
    assert runner._method_label(args_r0m) == "R0M"

    args_ga = cli.parse_args([
        "--method", "R4", "--data-root", ".", "--clip-checkpoint", "RN50",
        "--source", "Art", "--teacher-graph", "gated_asym",
        "--entropy-ratio", "1.5", "--asym-alpha", "3.0", "--max-norm-entropy", "0.2",
    ])
    assert runner._method_label(args_ga) == "R4_ga3_h0.2"

    with pytest.raises(ValueError, match="entropy_ratio"):
        TeacherRegistry(("t1", "t2"), 3, 5, teacher_graph="ratio_gate", entropy_ratio=0.9)
    with pytest.raises(ValueError, match="asym_alpha"):
        TeacherRegistry(("t1", "t2"), 3, 5, teacher_graph="soft_asym", asym_alpha=-0.1)
    with pytest.raises(ValueError, match="max_norm_entropy"):
        TeacherRegistry(("t1", "t2"), 3, 5, teacher_graph="gated_asym", max_norm_entropy=0.0)
    with pytest.raises(ValueError, match="max_norm_entropy"):
        TeacherRegistry(("t1", "t2"), 3, 5, teacher_graph="gated_asym", max_norm_entropy=1.2)
    for bad in ("0.0", "1.2"):
        monkeypatch.setattr(sys, "argv", [
            "train.py", "--method", "R4", "--data-root", ".", "--clip-checkpoint", "RN50",
            "--source", "Art", "--teacher-graph", "gated_asym", "--max-norm-entropy", bad,
        ])
        with pytest.raises(SystemExit):
            train.main()
