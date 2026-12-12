"""Backbone-agnostic cross-modal coupling and spatial decoder models for PCTE enhancements."""

import torch
from torch import nn
from torch.nn import functional as F

from mtda.competitors.damp_cmkuda import (
    ContextDecoder,
    FrozenTextContextEncoder,
    _build_spatial_image_encoder,
)
from .prompts import PromptModel


class PromptCoupledVisualAdapter(nn.Module):
    """Lightweight prompt-conditioned FiLM residual adapter for cached CLIP visual features."""

    def __init__(self, visual_dim: int, text_width: int, bottleneck_dim: int = 256, init_scale: float = 0.1):
        super().__init__()
        self.visual_dim = int(visual_dim)
        self.text_width = int(text_width)
        self.bottleneck_dim = int(bottleneck_dim)
        self.norm = nn.LayerNorm(self.visual_dim)
        self.down = nn.Linear(self.visual_dim, self.bottleneck_dim)
        self.coupling = nn.Linear(self.text_width, 2 * self.bottleneck_dim)
        self.up = nn.Linear(self.bottleneck_dim, self.visual_dim)
        self.gamma_v = nn.Parameter(torch.tensor(float(init_scale), dtype=torch.float32))

        nn.init.trunc_normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.coupling.weight)
        nn.init.zeros_(self.coupling.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, raw_features: torch.Tensor, domain_context: torch.Tensor) -> torch.Tensor:
        z = F.normalize(raw_features.float(), dim=-1)
        ctx = domain_context.float().mean(dim=0)
        gamma, beta = self.coupling(ctx).chunk(2, dim=-1)
        h = F.gelu(self.down(self.norm(z)))
        h = (1.0 + gamma) * h + beta
        delta = self.up(h)
        return F.normalize(z + self.gamma_v * delta, dim=-1)

    @staticmethod
    def apply_state(raw_features: torch.Tensor, domain_context: torch.Tensor, state: dict) -> torch.Tensor:
        """Pure functional evaluation against a frozen snapshot state dictionary."""
        device = raw_features.device
        z = F.normalize(raw_features.float(), dim=-1)
        ctx = domain_context.to(device=device, dtype=torch.float32).mean(dim=0)
        normed = F.layer_norm(
            z,
            (z.shape[-1],),
            weight=state["norm.weight"].to(device=device, dtype=torch.float32),
            bias=state["norm.bias"].to(device=device, dtype=torch.float32),
            eps=1e-5,
        )
        h = F.gelu(
            F.linear(
                normed,
                state["down.weight"].to(device=device, dtype=torch.float32),
                state["down.bias"].to(device=device, dtype=torch.float32),
            )
        )
        gamma, beta = F.linear(
            ctx,
            state["coupling.weight"].to(device=device, dtype=torch.float32),
            state["coupling.bias"].to(device=device, dtype=torch.float32),
        ).chunk(2, dim=-1)
        h = (1.0 + gamma) * h + beta
        delta = F.linear(
            h,
            state["up.weight"].to(device=device, dtype=torch.float32),
            state["up.bias"].to(device=device, dtype=torch.float32),
        )
        gamma_v = state["gamma_v"].to(device=device, dtype=torch.float32)
        return F.normalize(z + gamma_v * delta, dim=-1)


class CoupledPCTEModel(PromptModel):
    """Scheme A: PCTE with prompt-coupled residual adaptation on cached global CLIP visual features."""

    def __init__(self, clip_model, prompts, base_tokens, adapter_dim: int = 256, init_scale: float = 0.1):
        super().__init__(clip_model, prompts, base_tokens)
        visual_dim = int(self.base_features.shape[-1])
        text_width = int(clip_model.ln_final.weight.numel())
        self.visual_adapter = PromptCoupledVisualAdapter(
            visual_dim=visual_dim,
            text_width=text_width,
            bottleneck_dim=adapter_dim,
            init_scale=init_scale,
        )

    def adapt_visual(self, raw_features: torch.Tensor, domain: str) -> torch.Tensor:
        return self.visual_adapter(raw_features, self.prompts.domain_context(domain))

    def forward_logits(self, raw_features: torch.Tensor, domain: str, cached_text=None) -> torch.Tensor:
        visual = self.adapt_visual(raw_features, domain)
        text = self.forward_text(domain) if cached_text is None else cached_text
        return self.scale * visual @ text.T

    def adapter_parameters(self):
        return list(self.visual_adapter.parameters())


def _apply_context_decoder(decoder, gamma_v, gamma_t, global_feat, spatial_feat, text_eos, dom_ctx):
    batch, channels, height, width = spatial_feat.shape
    visual_contexts = torch.cat(
        [global_feat.reshape(batch, channels, 1), spatial_feat.reshape(batch, channels, height * width)],
        dim=2,
    ).permute(0, 2, 1)
    vis_diff = decoder(global_feat.unsqueeze(1), dom_ctx.unsqueeze(0).expand(batch, -1, -1)).squeeze(1)
    updated_vis = F.normalize(global_feat.float() + gamma_v * vis_diff, dim=-1)
    text_emb = text_eos.unsqueeze(0).expand(batch, -1, -1)
    text_diff = decoder(text_emb, visual_contexts)
    updated_text = F.normalize(text_emb + gamma_t * text_diff, dim=-1)
    return torch.einsum("bc,bkc->bk", updated_vis, updated_text)


class SpatialPCTEModel(nn.Module):
    """Scheme B: PCTE with domain-specific prompts and shared lightweight spatial ContextDecoder."""

    def __init__(
        self,
        clip_model,
        prompts,
        base_tokens,
        decoder_layers: int = 2,
        transformer_width: int = 256,
        transformer_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.clip = clip_model.float().eval().requires_grad_(False)
        self.prompts = prompts
        with torch.no_grad():
            base = F.normalize(self.clip.encode_text(base_tokens).float(), dim=-1)
        self.register_buffer("base_features", base)
        self.image_encoder = _build_spatial_image_encoder(self.clip)
        self.text_encoder = FrozenTextContextEncoder(self.clip)
        visual_dim = int(self.base_features.shape[-1])
        n_cls = len(prompts.classnames)
        self.context_decoder = ContextDecoder(
            visual_dim=visual_dim,
            n_cls=n_cls,
            use_causal=False,
            transformer_width=transformer_width,
            transformer_heads=transformer_heads,
            transformer_layers=decoder_layers,
            dropout=dropout,
        )
        self.gamma_v = nn.Parameter(torch.tensor(0.01, dtype=torch.float32))
        self.gamma_t = nn.Parameter(torch.tensor(0.01, dtype=torch.float32))
        teacher_decoder = ContextDecoder(
            visual_dim=visual_dim,
            n_cls=n_cls,
            use_causal=False,
            transformer_width=transformer_width,
            transformer_heads=transformer_heads,
            transformer_layers=decoder_layers,
            dropout=dropout,
        ).eval().requires_grad_(False)
        object.__setattr__(self, "_teacher_decoder", teacher_decoder)

    @property
    def scale(self) -> torch.Tensor:
        return self.clip.logit_scale.exp().detach()

    def train(self, mode: bool = True):
        super().train(mode)
        self.clip.eval()
        self.image_encoder.eval()
        self.text_encoder.eval()
        self._teacher_decoder.eval()
        return self

    @torch.no_grad()
    def encode_spatial(self, images: torch.Tensor):
        return self.image_encoder(images)

    def encode_domain_text(self, domain: str):
        raw_prompt = self.prompts(domain)
        text_eos, text_all = self.text_encoder(raw_prompt, self.prompts.tokenized_prompts)
        m1 = self.prompts.class_context(domain).shape[1]
        m2 = self.prompts.domain_context(domain).shape[0]
        dom_ctx = text_all[:, 1 + m1 : 1 + m1 + m2, :].mean(dim=0)
        return text_eos, dom_ctx

    def forward_text(self, domain: str) -> torch.Tensor:
        return F.normalize(self.encode_domain_text(domain)[0], dim=-1)

    def forward_source_text(self) -> torch.Tensor:
        return self.forward_text(self.prompts.source)

    def forward_target_text(self, target_id) -> torch.Tensor:
        domain = self.prompts.targets[target_id] if isinstance(target_id, int) else target_id
        if domain not in self.prompts.targets:
            raise ValueError(f"not a target domain: {domain}")
        return self.forward_text(domain)

    def forward_spatial_logits(
        self,
        global_feat: torch.Tensor,
        spatial_feat: torch.Tensor,
        domain: str,
        cached_text=None,
    ) -> torch.Tensor:
        text_eos, dom_ctx = self.encode_domain_text(domain) if cached_text is None else cached_text
        sim = _apply_context_decoder(
            self.context_decoder,
            self.gamma_v,
            self.gamma_t,
            global_feat,
            spatial_feat,
            text_eos,
            dom_ctx,
        )
        return self.scale * sim

    @torch.no_grad()
    def score_with_snapshot(
        self,
        global_feat: torch.Tensor,
        spatial_feat: torch.Tensor,
        text_eos: torch.Tensor,
        dom_ctx: torch.Tensor,
        decoder_state: dict,
        gamma_v: torch.Tensor,
        gamma_t: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate cosine similarity deterministically through the eval-only scratch decoder."""
        device = global_feat.device
        self._teacher_decoder.to(device).eval()
        self._teacher_decoder.load_state_dict(decoder_state)
        return _apply_context_decoder(
            self._teacher_decoder,
            gamma_v.to(device=device, dtype=torch.float32),
            gamma_t.to(device=device, dtype=torch.float32),
            global_feat,
            spatial_feat,
            text_eos.to(device=device, dtype=torch.float32),
            dom_ctx.to(device=device, dtype=torch.float32),
        )

    def decoder_parameters(self):
        return [*self.context_decoder.parameters(), self.gamma_v, self.gamma_t]

    def decoder_state_dict(self):
        return {
            "context_decoder": self.context_decoder.state_dict(),
            "gamma_v": self.gamma_v.detach().cpu().clone(),
            "gamma_t": self.gamma_t.detach().cpu().clone(),
        }

    @torch.no_grad()
    def load_decoder_state_dict(self, state: dict):
        self.context_decoder.load_state_dict(state["context_decoder"])
        self.gamma_v.copy_(state["gamma_v"].to(device=self.gamma_v.device, dtype=self.gamma_v.dtype))
        self.gamma_t.copy_(state["gamma_t"].to(device=self.gamma_t.device, dtype=self.gamma_t.dtype))
