"""Self-contained SS-MTDA adaptations of DAMP (CVPR 2024) and CMKUDA (IJCAI 2025).

Both methods keep CLIP completely frozen in FP32 eval mode and use the unified
single-view deterministic preprocessing protocol (no random augmentations).
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

try:
    from torch.nn.utils.parametrizations import weight_norm as _weight_norm
except ImportError:
    from torch.nn.utils import weight_norm as _weight_norm


UPSTREAM_ADAPTATIONS = {
    "DAMP": [
        "SS-MTDA multi-target extension: average target CE, individuation, and IM losses across all targets simultaneously.",
        "Single-view deterministic CLIP preprocessing without random augmentations to match the controlled MTDA protocol.",
        "Channel-invariant FP32 execution without AMP mixed-precision.",
    ],
    "CMKUDA": [
        "SS-MTDA multi-target extension: average target CE, individuation, IM, causal disentanglement, UniMos, and evidential losses across targets.",
        "Single-view deterministic CLIP preprocessing without random augmentations to match the controlled MTDA protocol.",
        "Channel-preserving token-axis linear projections in CausalDisentangler when n_cls is not a perfect square (fixes upstream 256*345^2 parameter explosion for arbitrary class counts such as DomainNet-126).",
        "DomainDiscriminator outputs raw logits directly into BCEWithLogitsLoss (removes redundant trailing Sigmoid present in upstream).",
    ],
}


def im_loss(outputs_target: torch.Tensor, mask_lt: torch.Tensor) -> torch.Tensor:
    """Information Maximization loss (conditional entropy minus marginal entropy)."""
    selected = outputs_target[mask_lt]
    count = selected.shape[0]
    if count == 0:
        return outputs_target.new_tensor(0.0)
    probs = F.softmax(selected, dim=1)
    marginal = probs.sum(dim=0) / float(count) + 1e-5
    marginal_entropy = -torch.sum(marginal * torch.log(marginal))
    cond_entropy = -torch.sum(probs * torch.log(probs + 1e-5)) / float(count)
    return cond_entropy - marginal_entropy


def _dirichlet_kl(alpha: torch.Tensor, num_classes: int) -> torch.Tensor:
    beta = torch.ones((1, num_classes), device=alpha.device, dtype=alpha.dtype)
    sum_alpha = torch.sum(alpha, dim=1, keepdim=True)
    sum_beta = torch.sum(beta, dim=1, keepdim=True)
    ln_b = torch.lgamma(sum_alpha) - torch.sum(torch.lgamma(alpha), dim=1, keepdim=True)
    ln_b_uni = torch.sum(torch.lgamma(beta), dim=1, keepdim=True) - torch.lgamma(sum_beta)
    dg0 = torch.digamma(sum_alpha)
    dg1 = torch.digamma(alpha)
    return torch.sum((alpha - beta) * (dg1 - dg0), dim=1, keepdim=True) + ln_b + ln_b_uni


def evidential_ce_loss(labels: torch.Tensor, alpha: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Evidential cross-entropy loss with Dirichlet KL regularization (CMKUDA / DKM)."""
    strength = torch.sum(alpha, dim=1, keepdim=True)
    evidence = alpha - 1.0
    one_hot = F.one_hot(labels, num_classes=num_classes).to(dtype=alpha.dtype)
    expected_ce = torch.sum(one_hot * (torch.digamma(strength) - torch.digamma(alpha)), dim=1, keepdim=True)
    alp = evidence * (1.0 - one_hot) + 1.0
    kl_term = _dirichlet_kl(alp, num_classes)
    return torch.mean(expected_ce + 0.1 * kl_term)


class FrozenResNetSpatialEncoder(nn.Module):
    """Frozen CLIP ResNet image encoder returning both global pooled and spatial features."""

    def __init__(self, clip_model):
        super().__init__()
        self.encoder = clip_model.visual
        self.attnpool = clip_model.visual.attnpool
        self.num_heads = int(self.attnpool.num_heads)
        self.embed_dim = int(self.attnpool.k_proj.in_features)
        self.spatial_dim = int(round((self.attnpool.positional_embedding.shape[0] - 1) ** 0.5))

    @torch.no_grad()
    def forward(self, x: torch.Tensor):
        enc = self.encoder
        x = x.type(enc.conv1.weight.dtype)
        x = enc.relu1(enc.bn1(enc.conv1(x)))
        x = enc.relu2(enc.bn2(enc.conv2(x)))
        x = enc.relu3(enc.bn3(enc.conv3(x)))
        x = enc.avgpool(x)

        x = enc.layer1(x)
        x = enc.layer2(x)
        x = enc.layer3(x)
        x = enc.layer4(x)

        batch, _, height, width = x.shape
        tokens = x.flatten(start_dim=2).permute(2, 0, 1)
        tokens = torch.cat([tokens.mean(dim=0, keepdim=True), tokens], dim=0)

        pos = self.attnpool.positional_embedding
        if height * width + 1 != pos.shape[0]:
            cls_pos = pos[0:1, :]
            spatial_pos = pos[1:].reshape(1, self.spatial_dim, self.spatial_dim, self.embed_dim).permute(0, 3, 1, 2)
            spatial_pos = F.interpolate(spatial_pos, size=(height, width), mode="bilinear", align_corners=False)
            spatial_pos = spatial_pos.reshape(self.embed_dim, height * width).permute(1, 0)
            pos = torch.cat([cls_pos, spatial_pos], dim=0)

        tokens = tokens + pos[:, None, :].to(tokens.dtype)
        attn_out, _ = F.multi_head_attention_forward(
            query=tokens,
            key=tokens,
            value=tokens,
            embed_dim_to_check=tokens.shape[-1],
            num_heads=self.num_heads,
            q_proj_weight=self.attnpool.q_proj.weight,
            k_proj_weight=self.attnpool.k_proj.weight,
            v_proj_weight=self.attnpool.v_proj.weight,
            in_proj_weight=None,
            in_proj_bias=torch.cat(
                [self.attnpool.q_proj.bias, self.attnpool.k_proj.bias, self.attnpool.v_proj.bias]
            ),
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0.0,
            out_proj_weight=self.attnpool.c_proj.weight,
            out_proj_bias=self.attnpool.c_proj.bias,
            use_separate_proj_weight=True,
            training=False,
            need_weights=False,
        )
        global_feat = attn_out[0].float()
        spatial_feat = attn_out[1:].permute(1, 2, 0).reshape(batch, -1, height, width).float()
        return global_feat, spatial_feat


class FrozenViTSpatialEncoder(nn.Module):
    """Frozen CLIP VisionTransformer encoder returning global and spatial patch features."""

    def __init__(self, clip_model):
        super().__init__()
        self.encoder = clip_model.visual
        self.patch_size = int(self.encoder.conv1.kernel_size[0])

    @torch.no_grad()
    def forward(self, x: torch.Tensor):
        enc = self.encoder
        x = enc.conv1(x.type(enc.conv1.weight.dtype))
        batch, width, height, grid_w = x.shape
        x = x.reshape(batch, width, -1).permute(0, 2, 1)
        cls_token = enc.class_embedding.to(x.dtype) + torch.zeros(
            batch, 1, width, dtype=x.dtype, device=x.device
        )
        x = torch.cat([cls_token, x], dim=1)
        pos = enc.positional_embedding.to(x.dtype)
        if x.shape[1] != pos.shape[0]:
            src_dim = int(round((pos.shape[0] - 1) ** 0.5))
            cls_pos = pos[:1, :]
            spatial_pos = pos[1:].reshape(1, src_dim, src_dim, width).permute(0, 3, 1, 2)
            spatial_pos = F.interpolate(spatial_pos, size=(height, grid_w), mode="bilinear", align_corners=False)
            spatial_pos = spatial_pos.reshape(width, height * grid_w).permute(1, 0)
            pos = torch.cat([cls_pos, spatial_pos], dim=0)
        x = x + pos
        x = enc.ln_pre(x)
        x = enc.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)

        global_feat = enc.ln_post(x[:, 0, :])
        spatial_tokens = enc.ln_post(x[:, 1:, :])
        if enc.proj is not None:
            global_feat = global_feat @ enc.proj
            spatial_tokens = spatial_tokens @ enc.proj
        spatial_feat = spatial_tokens.permute(0, 2, 1).reshape(batch, -1, height, grid_w)
        return global_feat.float(), spatial_feat.float()


class FrozenTextContextEncoder(nn.Module):
    """Frozen CLIP text encoder returning EOS embeddings and full token embeddings."""

    def __init__(self, clip_model):
        super().__init__()
        self.clip = clip_model

    def forward(self, prompts: torch.Tensor, tokenized_prompts: torch.Tensor):
        dtype = self.clip.dtype
        pos = self.clip.positional_embedding[: prompts.shape[1]].type(dtype)
        x = prompts.type(dtype) + pos
        x = self.clip.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
        x = self.clip.ln_final(x).type(dtype)
        eos_indices = tokenized_prompts.argmax(dim=-1)
        text_eos = x[torch.arange(x.shape[0], device=x.device), eos_indices] @ self.clip.text_projection
        text_all = x @ self.clip.text_projection
        return text_eos.float(), text_all.float()


class _CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        batch, n_q, dim = q.shape
        n_k = k.shape[1]
        head_dim = dim // self.num_heads
        qh = self.q_proj(q).reshape(batch, n_q, self.num_heads, head_dim)
        kh = self.k_proj(k).reshape(batch, n_k, self.num_heads, head_dim)
        vh = self.v_proj(v).reshape(batch, n_k, self.num_heads, head_dim)
        attn = torch.einsum("bnkc,bmkc->bknm", qh, kh) * self.scale
        attn = attn.softmax(dim=-1)
        out = torch.einsum("bknm,bmkc->bnkc", attn, vh).reshape(batch, n_q, dim)
        return self.drop(self.out_proj(out))


class _TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = _CrossAttention(d_model, nhead, dropout=dropout)
        self.cross_attn = _CrossAttention(d_model, nhead, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )

    def forward(self, x: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        n1 = self.norm1(x)
        x = x + self.self_attn(n1, n1, n1)
        x = x + self.cross_attn(self.norm2(x), mem, mem)
        x = x + self.dropout(self.mlp(self.norm3(x)))
        return x


class _HSwish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * (F.relu6(x + 3.0) / 6.0)


class CoordAtt(nn.Module):
    """Coordinate attention block from CMKUDA causal disentanglement."""

    def __init__(self, inp: int, oup: int, reduction: int = 32):
        super().__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, inp // reduction)
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = _HSwish()
        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, height, width = x.shape
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = self.act(self.bn1(self.conv1(torch.cat([x_h, x_w], dim=2))))
        x_h, x_w = torch.split(y, [height, width], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        return self.conv_w(x_w).sigmoid() * self.conv_h(x_h).sigmoid()


class CausalDisentangler(nn.Module):
    """Counterfactual domain/semantic separator handling both N=1 (visual) and N=K (text)."""

    def __init__(self, dim: int = 256, n_tokens: int = 65):
        super().__init__()
        self.dim = int(dim)
        self.n_tokens = int(n_tokens)
        self.ca = CoordAtt(self.dim, self.dim)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.linear1 = nn.Linear(self.dim, self.dim)
        self.linear3 = nn.Sequential(nn.Linear(self.dim, self.dim), nn.BatchNorm1d(self.dim))

        side = int(math.isqrt(self.n_tokens))
        self.grid_side = max(1, side)
        self.exact_square = (self.grid_side * self.grid_side == self.n_tokens)
        if not self.exact_square and self.n_tokens > 1:
            grid_len = self.grid_side * self.grid_side
            self.token_down = nn.Linear(self.n_tokens, grid_len)
            self.token_up = nn.Linear(grid_len, self.n_tokens)
            self.token_bn = nn.BatchNorm1d(self.dim)
        else:
            self.token_down = None
            self.token_up = None
            self.token_bn = nn.BatchNorm1d(self.dim) if self.n_tokens > 1 else None

    def forward(self, x: torch.Tensor):
        batch, tokens, channels = x.shape
        if channels != self.dim:
            raise ValueError(f"expected feature dim {self.dim}, got {channels}")
        if tokens == 1:
            f_vec = self.linear1(x.reshape(batch, channels))
            f_map = f_vec.reshape(batch, channels, 1, 1)
            weight = self.ca(f_map)
            b_map = weight * f_map
            e_map = (1.0 - weight) * f_map
            f2 = f_map.reshape(batch, channels)
            b2 = b_map.reshape(batch, channels)
            e2 = e_map.reshape(batch, channels)
            b_tokens = self.linear3(b2).reshape(batch, 1, channels)
            return f2, b2, e2, b_tokens

        if tokens != self.n_tokens:
            raise ValueError(f"expected {self.n_tokens} text tokens, got {tokens}")
        side = self.grid_side
        if self.exact_square:
            f_tok = self.linear1(x.reshape(batch * tokens, channels)).reshape(batch, tokens, channels)
            f_map = f_tok.transpose(1, 2).reshape(batch, channels, side, side)
            weight = self.ca(f_map)
            b_map = weight * f_map
            e_map = (1.0 - weight) * f_map
            b_tok = b_map.reshape(batch, channels, tokens).transpose(1, 2)
            b_tok = self.token_bn(b_tok.transpose(1, 2)).transpose(1, 2)
        else:
            f_proj = self.token_down(x.transpose(1, 2))
            f_map = f_proj.reshape(batch, channels, side, side)
            weight = self.ca(f_map)
            b_map = weight * f_map
            e_map = (1.0 - weight) * f_map
            b_tok = self.token_up(b_map.reshape(batch, channels, side * side))
            b_tok = self.token_bn(b_tok).transpose(1, 2)

        f2 = self.avgpool(f_map).flatten(1)
        b2 = self.avgpool(b_map).flatten(1)
        e2 = self.avgpool(e_map).flatten(1)
        return f2, b2, e2, b_tok


class ContextDecoder(nn.Module):
    """Cross-modal prompt transformer decoder shared between DAMP and CMKUDA."""

    def __init__(
        self,
        visual_dim: int,
        n_cls: int = 65,
        use_causal: bool = False,
        transformer_width: int = 256,
        transformer_heads: int = 4,
        transformer_layers: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.memory_proj = nn.Sequential(
            nn.LayerNorm(visual_dim),
            nn.Linear(visual_dim, transformer_width),
            nn.LayerNorm(transformer_width),
        )
        self.text_proj = nn.Sequential(
            nn.LayerNorm(visual_dim),
            nn.Linear(visual_dim, transformer_width),
        )
        self.decoder = nn.ModuleList(
            [_TransformerDecoderLayer(transformer_width, transformer_heads, dropout) for _ in range(transformer_layers)]
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(transformer_width),
            nn.Linear(transformer_width, visual_dim),
        )
        self.causal = CausalDisentangler(transformer_width, n_tokens=n_cls) if use_causal else None
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0.0)
            nn.init.constant_(module.weight, 1.0)

    def forward(self, text: torch.Tensor, visual: torch.Tensor):
        mem = self.memory_proj(visual)
        x = self.text_proj(text)
        f = b = e = None
        if self.causal is not None:
            f, b, e, b_tok = self.causal(x)
            x = x + b_tok
        for layer in self.decoder:
            x = layer(x, mem)
        out = self.out_proj(x)
        if self.causal is not None:
            return out, f, b, e
        return out


class ModalitySeparation(nn.Module):
    def __init__(self, fea_dim: int):
        super().__init__()
        self.vis_proj = nn.Linear(fea_dim, fea_dim)
        self.txt_proj = nn.Linear(fea_dim, fea_dim)

    def forward(self, x: torch.Tensor):
        return self.vis_proj(x), self.txt_proj(x)


class FeatBottleneck(nn.Module):
    def __init__(self, fea_dim: int, bottleneck_dim: int = 256):
        super().__init__()
        self.bottleneck = nn.Linear(fea_dim, bottleneck_dim)
        self.bn = nn.BatchNorm1d(bottleneck_dim, affine=True)
        nn.init.xavier_normal_(self.bottleneck.weight)
        nn.init.zeros_(self.bottleneck.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.bottleneck(x))


class FeatClassifier(nn.Module):
    def __init__(self, class_num: int, bottleneck_dim: int = 256):
        super().__init__()
        fc = nn.Linear(bottleneck_dim, class_num)
        nn.init.xavier_normal_(fc.weight)
        nn.init.zeros_(fc.bias)
        self.fc = _weight_norm(fc, name="weight")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class EvidenceClassifier(nn.Module):
    def __init__(self, class_num: int, bottleneck_dim: int = 256):
        super().__init__()
        self.fc = nn.Linear(bottleneck_dim, class_num)
        nn.init.xavier_normal_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)
        self.activation = nn.Softplus()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.fc(x))


class WeightGenerator(nn.Module):
    def __init__(self, fea_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(fea_dim, 256)
        self.fc2 = nn.Linear(256, 1)
        self.activate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activate(self.fc2(self.fc1(x)))


class DomainDiscriminator(nn.Module):
    """Domain discriminator returning raw logits for BCEWithLogitsLoss."""

    def __init__(self, in_feature: int = 256, hidden_size: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_feature, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SpatialPromptLearner(nn.Module):
    """Prompt learner shared by DAMP and CMKUDA, plus optional CMKUDA auxiliary heads."""

    def __init__(
        self,
        classnames,
        clip_model,
        tokenize,
        targets,
        n_ctx: int = 32,
        cmkuda_heads: bool = False,
    ):
        super().__init__()
        self.n_cls = len(classnames)
        self.n_ctx = int(n_ctx)
        self.targets = tuple(targets)
        self.cmkuda_heads = bool(cmkuda_heads)

        ctx_dim = int(clip_model.ln_final.weight.shape[0])
        fea_dim = int(clip_model.text_projection.shape[1])
        self.fea_dim = fea_dim
        self.bottleneck_dim = 256

        ctx_vectors = torch.empty(self.n_ctx, ctx_dim, dtype=torch.float32)
        nn.init.normal_(ctx_vectors, std=0.02)
        self.ctx = nn.Parameter(ctx_vectors)
        self.gamma_t = nn.Parameter(torch.ones(1, dtype=torch.float32) * 0.01)
        self.gamma_v = nn.Parameter(torch.ones(1, dtype=torch.float32) * 0.01)

        cleaned = [name.replace("_", " ") for name in classnames]
        prefix_str = " ".join(["X"] * self.n_ctx)
        prompts = [f"{prefix_str} {name}." for name in cleaned]
        tokenized = tokenize(prompts).to(clip_model.ln_final.weight.device)
        if (tokenized.argmax(-1) <= 1 + self.n_ctx).any():
            raise ValueError("DAMP/CMKUDA context length leaves no room for class names")

        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized).float()
        self.register_buffer("tokenized_prompts", tokenized.cpu())
        self.register_buffer("token_prefix", embedding[:, :1, :].clone().cpu())
        self.register_buffer("token_suffix", embedding[:, 1 + self.n_ctx :, :].clone().cpu())

        if self.cmkuda_heads:
            self.mos = ModalitySeparation(fea_dim)
            self.bottleneck = FeatBottleneck(fea_dim, self.bottleneck_dim)
            self.clf = FeatClassifier(self.n_cls, self.bottleneck_dim)
            self.weight = WeightGenerator(fea_dim)
            self.evidence = EvidenceClassifier(self.n_cls, self.bottleneck_dim)

    def forward(self) -> torch.Tensor:
        ctx = self.ctx.unsqueeze(0).expand(self.n_cls, -1, -1)
        return torch.cat([self.token_prefix, ctx, self.token_suffix], dim=1)


def _build_spatial_image_encoder(clip_model):
    if hasattr(clip_model.visual, "layer1"):
        return FrozenResNetSpatialEncoder(clip_model)
    if hasattr(clip_model.visual, "transformer") and hasattr(clip_model.visual, "conv1"):
        return FrozenViTSpatialEncoder(clip_model)
    raise ValueError("CLIP visual encoder must be ResNet or VisionTransformer")


def _build_naive_embeddings(clip_model, tokenize, classnames, targets):
    device = clip_model.ln_final.weight.device
    cleaned = [name.replace("_", " ") for name in classnames]
    table = {}
    with torch.no_grad():
        for domain in targets:
            d_text = domain.replace("_", " ").lower()
            prompts = [f"a {d_text} photo of a {name}." for name in cleaned]
            tokens = tokenize(prompts).to(device)
            feats = F.normalize(clip_model.encode_text(tokens).float(), dim=-1)
            table[domain] = feats.cpu()
    return table


def _propagate_proxies(outputs, proxies):
    tensors, grads = [], []
    for out, proxy in zip(outputs, proxies):
        if proxy.grad is not None:
            tensors.append(out)
            grads.append(proxy.grad)
    if tensors:
        torch.autograd.backward(tensors, grads)


class _BaseSpatialPromptMTDA(nn.Module):
    """Shared training/inference skeleton for DAMP and CMKUDA."""

    use_causal = False

    def __init__(
        self,
        clip_model,
        clip_module,
        classnames,
        source,
        targets,
        threshold: float = 0.6,
        u_weight: float = 1.0,
        n_ctx: int = 32,
        transformer_layers: int = 6,
    ):
        super().__init__()
        self.clip = clip_model.float().eval().requires_grad_(False)
        self.source = source
        self.targets = tuple(targets)
        self.target_keys = {d: f"t{i}" for i, d in enumerate(self.targets)}
        self.classnames = tuple(classnames)
        self.n_cls = len(classnames)
        self.threshold = float(threshold)
        self.u_weight = float(u_weight)
        self.n_ctx = int(n_ctx)

        self.image_encoder = _build_spatial_image_encoder(self.clip)
        self.text_encoder = FrozenTextContextEncoder(self.clip)
        visual_dim = int(self.clip.text_projection.shape[1])
        self.context_decoder = ContextDecoder(
            visual_dim=visual_dim,
            n_cls=self.n_cls,
            use_causal=self.use_causal,
            transformer_layers=transformer_layers,
        )
        self.prompt_learner = SpatialPromptLearner(
            classnames=classnames,
            clip_model=self.clip,
            tokenize=clip_module.tokenize,
            targets=self.targets,
            n_ctx=self.n_ctx,
            cmkuda_heads=self.use_causal,
        )

        naive = _build_naive_embeddings(self.clip, clip_module.tokenize, classnames, self.targets)
        for domain, emb in naive.items():
            self.register_buffer(f"naive_text_{self.target_keys[domain]}", emb)

    @property
    def scale(self) -> torch.Tensor:
        return self.clip.logit_scale.exp().detach()

    def train(self, mode: bool = True):
        super().train(mode)
        self.clip.eval()
        self.image_encoder.eval()
        self.text_encoder.eval()
        return self

    def naive_text(self, domain: str) -> torch.Tensor:
        return getattr(self, f"naive_text_{self.target_keys[domain]}")

    @torch.no_grad()
    def encode_spatial(self, images: torch.Tensor):
        return self.image_encoder(images)

    def encode_prompts(self):
        raw_prompt = self.prompt_learner()
        text_eos, text_all = self.text_encoder(raw_prompt, self.prompt_learner.tokenized_prompts)
        return text_eos, text_all

    def trainable_state_dict(self):
        state = {
            "prompt_learner": self.prompt_learner.state_dict(),
            "context_decoder": self.context_decoder.state_dict(),
        }
        if hasattr(self, "domain_discriminator"):
            state["domain_discriminator"] = self.domain_discriminator.state_dict()
        return state

    def load_trainable_state_dict(self, state):
        self.prompt_learner.load_state_dict(state["prompt_learner"])
        self.context_decoder.load_state_dict(state["context_decoder"])
        if hasattr(self, "domain_discriminator"):
            self.domain_discriminator.load_state_dict(state["domain_discriminator"])

    def trainable_parameters(self):
        params = [
            *self.prompt_learner.parameters(),
            *self.context_decoder.parameters(),
        ]
        if hasattr(self, "domain_discriminator"):
            params.extend(self.domain_discriminator.parameters())
        return [p for p in params if p.requires_grad]

    @torch.no_grad()
    def predict_logits(self, images: torch.Tensor, cached_text=None) -> torch.Tensor:
        global_feat, spatial_feat = self.encode_spatial(images)
        return self.forward_features(global_feat, spatial_feat, cached_text=cached_text)[0]


class DAMPMTDA(_BaseSpatialPromptMTDA):
    """DAMP (CVPR 2024) adapted to SS-MTDA with shared prompt decoder across targets."""

    use_causal = False

    def forward_features(self, global_feat, spatial_feat, target_domain=None, ind=False, pse=False, cached_text=None):
        batch, channels, height, width = spatial_feat.shape
        visual_contexts = torch.cat(
            [global_feat.reshape(batch, channels, 1), spatial_feat.reshape(batch, channels, height * width)],
            dim=2,
        ).permute(0, 2, 1)

        text_eos, text_all = self.encode_prompts() if cached_text is None else cached_text
        text_embeddings = text_eos.unsqueeze(0).expand(batch, -1, -1)
        text_contexts = text_all.unsqueeze(0).expand(batch, -1, -1, -1)[:, 0, : self.n_ctx, :]

        vis_diff = self.context_decoder(global_feat.unsqueeze(1), text_contexts).squeeze(1)
        updated_vis = global_feat + self.prompt_learner.gamma_v * vis_diff

        text_diff = self.context_decoder(text_embeddings, visual_contexts)
        updated_text = text_embeddings + self.prompt_learner.gamma_t * text_diff

        visual_norm = F.normalize(updated_vis, dim=1, p=2)
        text_norm = F.normalize(updated_text, dim=2, p=2)
        scale = self.scale
        logits = scale * torch.einsum("bc,bkc->bk", visual_norm, text_norm)

        outputs = [logits]
        if ind:
            logits_ind = scale * (visual_norm @ text_norm.mean(dim=1).t())
            outputs.append(logits_ind)
        if pse:
            if target_domain is None:
                raise ValueError("target_domain is required when pse=True")
            raw_norm = F.normalize(global_feat, dim=-1)
            naive = self.naive_text(target_domain)
            outputs.append(scale * (raw_norm @ naive.t()))
        return tuple(outputs)

    def compute_loss(self, src_spatial, src_labels, tgt_spatial_dict, step: int, total_steps: int):
        cached_text = self.encode_prompts()
        mix_lambda = float(step - 1) / float(max(1, total_steps))
        src_global, src_map = src_spatial
        output_x, output_x_ind = self.forward_features(src_global, src_map, ind=True, pse=False, cached_text=cached_text)

        loss_x = F.cross_entropy(output_x, src_labels)
        x_ind_lbl = torch.arange(src_labels.shape[0], dtype=torch.long, device=src_labels.device)
        loss_x_ind = 0.5 * (
            F.cross_entropy(output_x_ind, x_ind_lbl) + F.cross_entropy(output_x_ind.t(), x_ind_lbl)
        )

        loss_u_list, loss_u_ind_list, loss_im_list = [], [], []
        for domain in self.targets:
            t_global, t_map = tgt_spatial_dict[domain]
            output_u, output_u_ind, pseudo_logits = self.forward_features(
                t_global, t_map, target_domain=domain, ind=True, pse=True, cached_text=cached_text
            )
            pseudo_prob = (
                F.softmax(output_u, dim=-1) * mix_lambda + F.softmax(pseudo_logits, dim=-1) * (1.0 - mix_lambda)
            ).detach()
            max_probs, label_p = torch.max(pseudo_prob, dim=-1)
            mask_ge = max_probs.ge(self.threshold).float()
            mask_lt = max_probs.lt(1.0)
            if mask_ge.sum() == 0:
                loss_u_t = output_u.new_tensor(0.0)
            else:
                loss_u_t = (F.cross_entropy(output_u, label_p, reduction="none") * mask_ge).sum() / mask_ge.sum()
            u_ind_lbl = torch.arange(output_u.shape[0], dtype=torch.long, device=output_u.device)
            loss_u_ind_t = 0.5 * (
                F.cross_entropy(output_u_ind, u_ind_lbl) + F.cross_entropy(output_u_ind.t(), u_ind_lbl)
            )
            loss_im_t = im_loss(output_u, mask_lt)
            loss_u_list.append(loss_u_t)
            loss_u_ind_list.append(loss_u_ind_t)
            loss_im_list.append(loss_im_t)

        loss_u = torch.stack(loss_u_list).mean()
        loss_u_ind = torch.stack(loss_u_ind_list).mean()
        loss_im = torch.stack(loss_im_list).mean()
        loss_ind = loss_x_ind + loss_u_ind
        total = loss_x + self.u_weight * loss_u + loss_ind + loss_im
        components = {
            "loss_x": float(loss_x.detach()),
            "loss_u": float(loss_u.detach()),
            "loss_ind": float(loss_ind.detach()),
            "loss_im": float(loss_im.detach()),
        }
        return total, components

    def backward_loss(self, src_spatial, src_labels, tgt_spatial_dict, step: int, total_steps: int):
        """Exact chain-rule per-domain backward to avoid holding all target graphs simultaneously."""
        text_eos, text_all = self.encode_prompts()
        te_proxy = text_eos.detach().requires_grad_(True)
        ta_proxy = text_all.detach().requires_grad_(True)
        cached_proxy = (te_proxy, ta_proxy)

        mix_lambda = float(step - 1) / float(max(1, total_steps))
        src_global, src_map = src_spatial
        output_x, output_x_ind = self.forward_features(src_global, src_map, ind=True, pse=False, cached_text=cached_proxy)

        loss_x = F.cross_entropy(output_x, src_labels)
        x_ind_lbl = torch.arange(src_labels.shape[0], dtype=torch.long, device=src_labels.device)
        loss_x_ind = 0.5 * (
            F.cross_entropy(output_x_ind, x_ind_lbl) + F.cross_entropy(output_x_ind.t(), x_ind_lbl)
        )
        src_loss = loss_x + loss_x_ind
        if not torch.isfinite(src_loss):
            raise ValueError("nonfinite DAMP source loss")
        src_loss_val = float(loss_x.detach())
        src_ind_val = float(loss_x_ind.detach())
        src_loss.backward()

        n_targets = len(self.targets)
        loss_u_vals, loss_u_ind_vals, loss_im_vals = [], [], []
        for domain in self.targets:
            t_global, t_map = tgt_spatial_dict[domain]
            output_u, output_u_ind, pseudo_logits = self.forward_features(
                t_global, t_map, target_domain=domain, ind=True, pse=True, cached_text=cached_proxy
            )
            pseudo_prob = (
                F.softmax(output_u, dim=-1) * mix_lambda + F.softmax(pseudo_logits, dim=-1) * (1.0 - mix_lambda)
            ).detach()
            max_probs, label_p = torch.max(pseudo_prob, dim=-1)
            mask_ge = max_probs.ge(self.threshold).float()
            mask_lt = max_probs.lt(1.0)
            if mask_ge.sum() == 0:
                loss_u_t = output_u.new_tensor(0.0)
            else:
                loss_u_t = (F.cross_entropy(output_u, label_p, reduction="none") * mask_ge).sum() / mask_ge.sum()
            u_ind_lbl = torch.arange(output_u.shape[0], dtype=torch.long, device=output_u.device)
            loss_u_ind_t = 0.5 * (
                F.cross_entropy(output_u_ind, u_ind_lbl) + F.cross_entropy(output_u_ind.t(), u_ind_lbl)
            )
            loss_im_t = im_loss(output_u, mask_lt)
            tgt_loss = (self.u_weight * loss_u_t + loss_u_ind_t + loss_im_t) / n_targets
            if not torch.isfinite(tgt_loss):
                raise ValueError(f"nonfinite DAMP target loss: {domain}")
            loss_u_vals.append(float(loss_u_t.detach()))
            loss_u_ind_vals.append(float(loss_u_ind_t.detach()))
            loss_im_vals.append(float(loss_im_t.detach()))
            tgt_loss.backward()

        _propagate_proxies((text_eos, text_all), (te_proxy, ta_proxy))

        loss_u_val = sum(loss_u_vals) / n_targets
        loss_ind_val = src_ind_val + sum(loss_u_ind_vals) / n_targets
        loss_im_val = sum(loss_im_vals) / n_targets
        total_val = src_loss_val + self.u_weight * loss_u_val + loss_ind_val + loss_im_val
        components = {
            "loss_x": src_loss_val,
            "loss_u": loss_u_val,
            "loss_ind": loss_ind_val,
            "loss_im": loss_im_val,
        }
        return total_val, components


class CMKUDAMTDA(_BaseSpatialPromptMTDA):
    """CMKUDA (IJCAI 2025) adapted to SS-MTDA with counterfactual disentanglement & DKM."""

    use_causal = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.domain_discriminator = DomainDiscriminator(in_feature=256, hidden_size=128)

    def forward_features(self, global_feat, spatial_feat, target_domain=None, ind=False, pse=False, cached_text=None):
        batch, channels, height, width = spatial_feat.shape
        vis_fea, txt_fea = self.prompt_learner.mos(global_feat)
        visual_contexts = torch.cat(
            [txt_fea.reshape(batch, channels, 1), spatial_feat.reshape(batch, channels, height * width)],
            dim=2,
        ).permute(0, 2, 1)

        text_eos, text_all = self.encode_prompts() if cached_text is None else cached_text
        text_embeddings = text_eos.unsqueeze(0).expand(batch, -1, -1)
        text_contexts = text_all.unsqueeze(0).expand(batch, -1, -1, -1)[:, 0, : self.n_ctx, :]

        vis_diff, f1, b1, e1 = self.context_decoder(global_feat.unsqueeze(1), text_contexts)
        updated_vis = global_feat + self.prompt_learner.gamma_v * vis_diff.squeeze(1)

        text_diff, f2, b2, e2 = self.context_decoder(text_embeddings, visual_contexts)
        updated_text = text_embeddings + self.prompt_learner.gamma_t * text_diff

        f = f1 + f2
        b = b1 + b2
        e = e1 + e2

        visual_norm = F.normalize(updated_vis, dim=1, p=2)
        text_norm = F.normalize(updated_text, dim=2, p=2)
        scale = self.scale
        logits = scale * torch.einsum("bc,bkc->bk", visual_norm, text_norm)

        outputs = [logits]
        if ind:
            logits_ind = scale * (visual_norm @ text_norm.mean(dim=1).t())
            outputs.append(logits_ind)
        if pse:
            if target_domain is None:
                raise ValueError("target_domain is required when pse=True")
            raw_norm = F.normalize(global_feat, dim=-1)
            naive = self.naive_text(target_domain)
            outputs.append(scale * (raw_norm @ naive.t()))
        outputs.extend((vis_fea, txt_fea, f, b, e))
        return tuple(outputs)

    def compute_loss(self, src_spatial, src_labels, tgt_spatial_dict, step: int, total_steps: int):
        cached_text = self.encode_prompts()
        mix_lambda = float(step - 1) / float(max(1, total_steps))
        src_global, src_map = src_spatial
        output_x, output_x_ind, src_vis_fea, src_txt_fea, _, b_s, e_s = self.forward_features(
            src_global, src_map, ind=True, pse=False, cached_text=cached_text
        )

        src_len = src_labels.shape[0]
        loss_x = F.cross_entropy(output_x, src_labels)
        x_ind_lbl = torch.arange(src_len, dtype=torch.long, device=src_labels.device)
        loss_x_ind = 0.5 * (
            F.cross_entropy(output_x_ind, x_ind_lbl) + F.cross_entropy(output_x_ind.t(), x_ind_lbl)
        )

        loss_u_list, loss_u_ind_list, loss_im_list = [], [], []
        causal_list, unimos_list, evi_list = [], [], []
        for domain in self.targets:
            t_global, t_map = tgt_spatial_dict[domain]
            output_u, output_u_ind, pseudo_logits, tar_vis_fea, tar_txt_fea, _, b_t, e_t = self.forward_features(
                t_global, t_map, target_domain=domain, ind=True, pse=True, cached_text=cached_text
            )
            tar_len = output_u.shape[0]
            pseudo_prob = (
                F.softmax(output_u, dim=-1) * mix_lambda + F.softmax(pseudo_logits, dim=-1) * (1.0 - mix_lambda)
            ).detach()
            max_probs, label_p = torch.max(pseudo_prob, dim=-1)
            mask_ge = max_probs.ge(self.threshold).float()
            mask_lt = max_probs.lt(1.0)
            if mask_ge.sum() == 0:
                loss_u_t = output_u.new_tensor(0.0)
            else:
                loss_u_t = (F.cross_entropy(output_u, label_p, reduction="none") * mask_ge).sum() / mask_ge.sum()
            u_ind_lbl = torch.arange(tar_len, dtype=torch.long, device=output_u.device)
            loss_u_ind_t = 0.5 * (
                F.cross_entropy(output_u_ind, u_ind_lbl) + F.cross_entropy(output_u_ind.t(), u_ind_lbl)
            )
            loss_im_t = im_loss(output_u, mask_lt)

            # Counterfactual domain-semantic disentanglement across source and this target
            min_b = min(src_len, tar_len)
            fs_ori = b_s[:min_b] + e_s[:min_b]
            ft_ori = b_t[:min_b] + e_t[:min_b]
            fs_rec = b_s[:min_b] + e_t[:min_b]
            ft_rec = b_t[:min_b] + e_s[:min_b]
            f_ori = torch.cat([fs_ori, ft_ori], dim=0)
            f_rec = torch.cat([ft_rec, fs_rec], dim=0)
            dom_labels = torch.cat(
                [torch.zeros(min_b, 1, device=f_ori.device), torch.ones(min_b, 1, device=f_ori.device)], dim=0
            )
            causal_t = 2.0 * (
                F.binary_cross_entropy_with_logits(self.domain_discriminator(f_ori), dom_labels)
                + F.binary_cross_entropy_with_logits(self.domain_discriminator(f_rec), dom_labels)
            )

            # UniMos discriminative maintenance + Evidential uncertainty
            vis_fea = torch.cat([src_vis_fea, tar_vis_fea], dim=0)
            bottleneck_fea = self.prompt_learner.bottleneck(vis_fea)
            vis_out = self.prompt_learner.clf(bottleneck_fea)
            src_vis_out, tar_vis_out = vis_out[:src_len], vis_out[src_len:]
            clf_l = self.prompt_learner.weight(tar_vis_fea).mean()
            ens_tar_vis_out = clf_l * tar_vis_out + (1.0 - clf_l) * output_u

            alpha = self.prompt_learner.evidence(bottleneck_fea) + 1.0
            loss_evi_t = evidential_ce_loss(src_labels, alpha[:src_len], self.n_cls) + evidential_ce_loss(
                label_p, alpha[src_len:], self.n_cls
            )

            vis_celoss_t = F.cross_entropy(src_vis_out, src_labels) + F.cross_entropy(ens_tar_vis_out, label_p)
            src_sep = (src_txt_fea * src_vis_fea).sum(dim=-1).pow(2).sum()
            tar_sep = (tar_txt_fea * tar_vis_fea).sum(dim=-1).pow(2).sum()
            sep_loss_t = 0.01 * (src_sep + tar_sep)
            unimos_t = vis_celoss_t + sep_loss_t + im_loss(ens_tar_vis_out, mask_lt)

            loss_u_list.append(loss_u_t)
            loss_u_ind_list.append(loss_u_ind_t)
            loss_im_list.append(loss_im_t)
            causal_list.append(causal_t)
            unimos_list.append(unimos_t)
            evi_list.append(loss_evi_t)

        loss_u = torch.stack(loss_u_list).mean()
        loss_u_ind = torch.stack(loss_u_ind_list).mean()
        loss_im = torch.stack(loss_im_list).mean()
        loss_causal = torch.stack(causal_list).mean()
        loss_unimos = torch.stack(unimos_list).mean()
        loss_evi = torch.stack(evi_list).mean()
        loss_ind = loss_x_ind + loss_u_ind
        total = loss_x + self.u_weight * loss_u + loss_ind + loss_im + loss_causal + loss_unimos + loss_evi
        components = {
            "loss_x": float(loss_x.detach()),
            "loss_u": float(loss_u.detach()),
            "loss_ind": float(loss_ind.detach()),
            "loss_im": float(loss_im.detach()),
            "loss_causal": float(loss_causal.detach()),
            "loss_unimos": float(loss_unimos.detach()),
            "loss_evi": float(loss_evi.detach()),
        }
        return total, components

    def backward_loss(self, src_spatial, src_labels, tgt_spatial_dict, step: int, total_steps: int):
        """Exact chain-rule per-domain backward to bound activation memory across targets."""
        text_eos, text_all = self.encode_prompts()
        te_proxy = text_eos.detach().requires_grad_(True)
        ta_proxy = text_all.detach().requires_grad_(True)
        cached_proxy = (te_proxy, ta_proxy)

        mix_lambda = float(step - 1) / float(max(1, total_steps))
        src_global, src_map = src_spatial
        output_x, output_x_ind, src_vis_fea, src_txt_fea, _, b_s, e_s = self.forward_features(
            src_global, src_map, ind=True, pse=False, cached_text=cached_proxy
        )

        src_len = src_labels.shape[0]
        loss_x = F.cross_entropy(output_x, src_labels)
        x_ind_lbl = torch.arange(src_len, dtype=torch.long, device=src_labels.device)
        loss_x_ind = 0.5 * (
            F.cross_entropy(output_x_ind, x_ind_lbl) + F.cross_entropy(output_x_ind.t(), x_ind_lbl)
        )
        src_loss = loss_x + loss_x_ind
        if not torch.isfinite(src_loss):
            raise ValueError("nonfinite CMKUDA source loss")
        loss_x_val = float(loss_x.detach())
        loss_x_ind_val = float(loss_x_ind.detach())

        sv_proxy = src_vis_fea.detach().requires_grad_(True)
        st_proxy = src_txt_fea.detach().requires_grad_(True)
        bs_proxy = b_s.detach().requires_grad_(True)
        es_proxy = e_s.detach().requires_grad_(True)

        n_targets = len(self.targets)
        loss_u_vals, loss_u_ind_vals, loss_im_vals = [], [], []
        causal_vals, unimos_vals, evi_vals = [], [], []
        for domain in self.targets:
            t_global, t_map = tgt_spatial_dict[domain]
            output_u, output_u_ind, pseudo_logits, tar_vis_fea, tar_txt_fea, _, b_t, e_t = self.forward_features(
                t_global, t_map, target_domain=domain, ind=True, pse=True, cached_text=cached_proxy
            )
            tar_len = output_u.shape[0]
            pseudo_prob = (
                F.softmax(output_u, dim=-1) * mix_lambda + F.softmax(pseudo_logits, dim=-1) * (1.0 - mix_lambda)
            ).detach()
            max_probs, label_p = torch.max(pseudo_prob, dim=-1)
            mask_ge = max_probs.ge(self.threshold).float()
            mask_lt = max_probs.lt(1.0)
            if mask_ge.sum() == 0:
                loss_u_t = output_u.new_tensor(0.0)
            else:
                loss_u_t = (F.cross_entropy(output_u, label_p, reduction="none") * mask_ge).sum() / mask_ge.sum()
            u_ind_lbl = torch.arange(tar_len, dtype=torch.long, device=output_u.device)
            loss_u_ind_t = 0.5 * (
                F.cross_entropy(output_u_ind, u_ind_lbl) + F.cross_entropy(output_u_ind.t(), u_ind_lbl)
            )
            loss_im_t = im_loss(output_u, mask_lt)

            min_b = min(src_len, tar_len)
            fs_ori = bs_proxy[:min_b] + es_proxy[:min_b]
            ft_ori = b_t[:min_b] + e_t[:min_b]
            fs_rec = bs_proxy[:min_b] + e_t[:min_b]
            ft_rec = b_t[:min_b] + es_proxy[:min_b]
            f_ori = torch.cat([fs_ori, ft_ori], dim=0)
            f_rec = torch.cat([ft_rec, fs_rec], dim=0)
            dom_labels = torch.cat(
                [torch.zeros(min_b, 1, device=f_ori.device), torch.ones(min_b, 1, device=f_ori.device)], dim=0
            )
            causal_t = 2.0 * (
                F.binary_cross_entropy_with_logits(self.domain_discriminator(f_ori), dom_labels)
                + F.binary_cross_entropy_with_logits(self.domain_discriminator(f_rec), dom_labels)
            )

            vis_fea = torch.cat([sv_proxy, tar_vis_fea], dim=0)
            bottleneck_fea = self.prompt_learner.bottleneck(vis_fea)
            vis_out = self.prompt_learner.clf(bottleneck_fea)
            src_vis_out, tar_vis_out = vis_out[:src_len], vis_out[src_len:]
            clf_l = self.prompt_learner.weight(tar_vis_fea).mean()
            ens_tar_vis_out = clf_l * tar_vis_out + (1.0 - clf_l) * output_u

            alpha = self.prompt_learner.evidence(bottleneck_fea) + 1.0
            loss_evi_t = evidential_ce_loss(src_labels, alpha[:src_len], self.n_cls) + evidential_ce_loss(
                label_p, alpha[src_len:], self.n_cls
            )

            vis_celoss_t = F.cross_entropy(src_vis_out, src_labels) + F.cross_entropy(ens_tar_vis_out, label_p)
            src_sep = (st_proxy * sv_proxy).sum(dim=-1).pow(2).sum()
            tar_sep = (tar_txt_fea * tar_vis_fea).sum(dim=-1).pow(2).sum()
            sep_loss_t = 0.01 * (src_sep + tar_sep)
            unimos_t = vis_celoss_t + sep_loss_t + im_loss(ens_tar_vis_out, mask_lt)

            pair_loss = (
                self.u_weight * loss_u_t + loss_u_ind_t + loss_im_t + causal_t + unimos_t + loss_evi_t
            ) / n_targets
            if not torch.isfinite(pair_loss):
                raise ValueError(f"nonfinite CMKUDA target loss: {domain}")

            loss_u_vals.append(float(loss_u_t.detach()))
            loss_u_ind_vals.append(float(loss_u_ind_t.detach()))
            loss_im_vals.append(float(loss_im_t.detach()))
            causal_vals.append(float(causal_t.detach()))
            unimos_vals.append(float(unimos_t.detach()))
            evi_vals.append(float(loss_evi_t.detach()))
            pair_loss.backward()

        torch.autograd.backward(
            [
                src_loss,
                *(
                    t
                    for t, p in zip((src_vis_fea, src_txt_fea, b_s, e_s), (sv_proxy, st_proxy, bs_proxy, es_proxy))
                    if p.grad is not None
                ),
            ],
            [
                torch.ones_like(src_loss),
                *(p.grad for p in (sv_proxy, st_proxy, bs_proxy, es_proxy) if p.grad is not None),
            ],
        )
        _propagate_proxies((text_eos, text_all), (te_proxy, ta_proxy))

        loss_u_val = sum(loss_u_vals) / n_targets
        loss_ind_val = loss_x_ind_val + sum(loss_u_ind_vals) / n_targets
        loss_im_val = sum(loss_im_vals) / n_targets
        loss_causal_val = sum(causal_vals) / n_targets
        loss_unimos_val = sum(unimos_vals) / n_targets
        loss_evi_val = sum(evi_vals) / n_targets
        total_val = (
            loss_x_val
            + self.u_weight * loss_u_val
            + loss_ind_val
            + loss_im_val
            + loss_causal_val
            + loss_unimos_val
            + loss_evi_val
        )
        components = {
            "loss_x": loss_x_val,
            "loss_u": loss_u_val,
            "loss_ind": loss_ind_val,
            "loss_im": loss_im_val,
            "loss_causal": loss_causal_val,
            "loss_unimos": loss_unimos_val,
            "loss_evi": loss_evi_val,
        }
        return total_val, components
