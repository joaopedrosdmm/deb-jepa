"""T-JEPA for tabular inputs, after Thimonier et al. (ICLR 2025) and github.com/jose-melo/t-jepa.

Each semantic input feature becomes one token. A context encoder sees a random subset
of tokens; an EMA target encoder sees all of them; a transformer predictor maps the
context to the target encoder's representations of held-out tokens. One or more
learned regularization tokens ([REG]) are prepended in both encoders, never masked,
and dropped from their outputs.
"""
import copy
import math

import torch
import torch.nn as nn


def token_groups(columns, group_prefixes):
    """Group column indices: columns sharing a listed prefix form one token, others stand alone."""
    groups, by_prefix = [], {}
    for index, column in enumerate(columns):
        prefix = next((p for p in group_prefixes if column.startswith(p)), None)
        if prefix is None:
            groups.append(([column], [index]))
        elif prefix in by_prefix:
            by_prefix[prefix][0].append(column)
            by_prefix[prefix][1].append(index)
        else:
            by_prefix[prefix] = ([column], [index])
            groups.append(by_prefix[prefix])
    return [{"columns": cols, "indices": idx} for cols, idx in groups]


def gather_tokens(x, index):
    """x: (B, T, D); index: (B, K) -> (B, K, D)."""
    return torch.gather(x, 1, index.unsqueeze(-1).expand(-1, -1, x.size(-1)))


def _transformer(width, layers, heads, feedforward, dropout, final_norm=True):
    layer = nn.TransformerEncoderLayer(width, heads, feedforward, dropout, batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(width) if final_norm else None,
                                 enable_nested_tensor=False)


def variance_term(z, eps=1e-4):
    """VICReg hinge on the per-dimension standard deviation across the batch."""
    return nn.functional.relu(1 - torch.sqrt(z.var(dim=0) + eps)).mean()


def covariance_term(z):
    """VICReg penalty on off-diagonal covariance, normalized by the dimension."""
    z = z - z.mean(dim=0)
    cov = z.T @ z / (z.size(0) - 1)
    off = cov - torch.diag(torch.diag(cov))
    return off.pow(2).sum() / z.size(1)


def sigreg(z, generator, slices=256, knots=17):
    """LeJEPA's sketched isotropic-Gaussian test: Epps-Pulley statistic on random 1-D projections."""
    a = torch.randn(z.size(1), slices, generator=generator)
    a = a / a.norm(dim=0)
    t = torch.linspace(-5, 5, knots)
    window = torch.exp(-0.5 * t ** 2)
    projected = (z @ a).unsqueeze(-1) * t
    error = (torch.cos(projected).mean(0) - window) ** 2 + torch.sin(projected).mean(0) ** 2
    return torch.trapz(error * window, t, dim=-1).mean() * z.size(0)


class FeatureTokenizer(nn.Module):
    """One Linear(width_j, hidden) per feature group plus a learned feature-index embedding."""

    def __init__(self, groups, hidden):
        super().__init__()
        self.indices = [g["indices"] for g in groups]
        self.project = nn.ModuleList(nn.Linear(len(i), hidden) for i in self.indices)
        self.feature_embedding = nn.Parameter(torch.zeros(1, len(groups), hidden))
        nn.init.trunc_normal_(self.feature_embedding, std=0.02)

    def forward(self, x):
        tokens = torch.stack([p(x[:, i]) for p, i in zip(self.project, self.indices)], dim=1)
        return tokens + self.feature_embedding


class Encoder(nn.Module):
    def __init__(self, groups, hidden, layers, heads, feedforward, dropout, reg_tokens, final_norm=True):
        super().__init__()
        self.tokenizer = FeatureTokenizer(groups, hidden)
        self.reg_tokens = reg_tokens
        self.reg = nn.Parameter(torch.zeros(1, reg_tokens, hidden)) if reg_tokens else None
        if self.reg is not None:
            nn.init.trunc_normal_(self.reg, std=0.02)
        self.blocks = _transformer(hidden, layers, heads, feedforward, dropout, final_norm)

    def forward(self, x, keep=None):
        """x: (B, n_inputs) transformed inputs; keep: (B, K) visible token indices or None for all."""
        tokens = self.tokenizer(x)
        if keep is not None:
            tokens = gather_tokens(tokens, keep)
        if self.reg is not None:
            tokens = torch.cat([self.reg.expand(tokens.size(0), -1, -1), tokens], dim=1)
        return self.blocks(tokens)[:, self.reg_tokens:]


class Predictor(nn.Module):
    def __init__(self, n_tokens, hidden, width, layers, heads, feedforward, dropout, residual_bias=None):
        super().__init__()
        self.inp = nn.Linear(hidden, width)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, width))
        self.position = nn.Parameter(torch.zeros(1, n_tokens, width))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.position, std=0.02)
        self.blocks = _transformer(width, layers, heads, feedforward, dropout)
        self.out = nn.Linear(width, hidden)
        # ResidualPred (Drive vs. Decay): a learned additive bias on each token's attention to itself.
        self.residual_bias = None if residual_bias is None else nn.Parameter(torch.tensor(float(residual_bias)))

    def forward(self, context, context_index, target_index):
        position = self.position.expand(context.size(0), -1, -1)
        visible = self.inp(context) + gather_tokens(position, context_index)
        queries = self.mask_token.expand(context.size(0), target_index.size(1), -1) \
            + gather_tokens(position, target_index)
        x = torch.cat([visible, queries], dim=1)
        mask = None if self.residual_bias is None else torch.eye(x.size(1)) * self.residual_bias
        x = self.blocks(x, mask=mask)
        return self.out(x[:, context.size(1):])


class TJEPA(nn.Module):
    def __init__(self, groups, cfg):
        super().__init__()
        self.n_tokens = len(groups)
        self.context_encoder = Encoder(groups, cfg["hidden"], cfg["encoder_layers"], cfg["encoder_heads"],
                                       cfg["encoder_ff"], cfg["encoder_dropout"], cfg["reg_tokens"],
                                       cfg.get("final_norm", True))
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.predictor = Predictor(self.n_tokens, cfg["hidden"], cfg["predictor_dim"], cfg["predictor_layers"],
                                   cfg["predictor_heads"], cfg["predictor_ff"], cfg["predictor_dropout"],
                                   cfg.get("predictor_residual_bias"))
        self.last_terms = {}

    def loss(self, x, context_index, target_indices, regularizer=None, generator=None):
        """Mean squared error between predicted and target token representations.

        Without ``regularizer`` this is T-JEPA's loss against the EMA target encoder. ``vicreg``
        adds variance and covariance terms on the pooled context-encoder output. ``sigreg``
        drops the EMA teacher: the target comes from the context encoder itself, with gradient,
        and LeJEPA's SIGReg acts on the pooled full-input representation.
        """
        kind = None if regularizer is None else regularizer["kind"]
        context = self.context_encoder(x, context_index)
        if kind == "sigreg":
            target = self.context_encoder(x)
        else:
            with torch.no_grad():
                target = self.target_encoder(x)
        n = len(target_indices)
        targets = torch.cat(target_indices, dim=0)
        predicted = self.predictor(context.repeat(n, 1, 1), context_index.repeat(n, 1), targets)
        prediction = nn.functional.mse_loss(predicted, gather_tokens(target.repeat(n, 1, 1), targets))
        self.last_terms = {"prediction": prediction.item()}
        if kind is None:
            return prediction
        if kind == "vicreg":
            pooled = context.mean(dim=1)
            var, cov = variance_term(pooled), covariance_term(pooled)
            self.last_terms.update(variance=var.item(), covariance=cov.item())
            return prediction + regularizer["variance"] * var + regularizer["covariance"] * cov
        if kind == "sigreg":
            reg = sigreg(target.mean(dim=1), generator, regularizer.get("slices", 256))
            self.last_terms.update(sigreg=reg.item())
            return (1 - regularizer["weight"]) * prediction + regularizer["weight"] * reg
        raise ValueError(f"unknown regularizer {kind!r}")

    @torch.no_grad()
    def update_target(self, momentum):
        for q, k in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            k.mul_(momentum).add_(q.detach(), alpha=1 - momentum)

    @torch.no_grad()
    def encode_tokens(self, x, batch_size=1024):
        """Target-encoder representation of every token, without masking: (N, T, h)."""
        was_training = self.training
        self.eval()
        out = torch.cat([self.target_encoder(x[i:i + batch_size]) for i in range(0, x.size(0), batch_size)])
        self.train(was_training)
        return out

    def embed(self, x, batch_size=1024):
        """Mean-pooled target-encoder representation of all tokens, without masking."""
        return self.encode_tokens(x, batch_size).mean(dim=1)


def _count(n_tokens, share, u):
    low = max(1, round(n_tokens * share[0]))
    high = max(low, round(n_tokens * share[1]))
    return low + round((high - low) * u)


def sample_masks(batch, n_tokens, generator, context_share, target_share, n_targets):
    """Per-sample masks with batch-shared sizes; targets never overlap the context."""
    u = torch.rand(2, generator=generator).tolist()
    n_context = _count(n_tokens, context_share, u[0])
    n_target = _count(n_tokens, target_share, u[1])
    n_target = max(1, min(n_target, n_tokens - n_context))
    if n_context + n_target > n_tokens:
        n_context = n_tokens - n_target
    order = torch.argsort(torch.rand(batch, n_tokens, generator=generator), dim=1)
    context, rest = order[:, :n_context], order[:, n_context:]
    targets = []
    for _ in range(n_targets):
        pick = torch.argsort(torch.rand(batch, rest.size(1), generator=generator), dim=1)[:, :n_target]
        targets.append(torch.gather(rest, 1, pick))
    return context, targets


def momentum_schedule(step, total_steps, start, end):
    """Linear EMA momentum ramp, as in the official T-JEPA code."""
    return start + (end - start) * min(step, total_steps) / max(total_steps, 1)


def learning_rate(step, total_steps, warmup_steps, peak):
    if step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return peak * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
