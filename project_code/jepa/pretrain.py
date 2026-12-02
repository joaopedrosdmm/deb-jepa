"""Self-supervised T-JEPA pretraining loop and collapse diagnostics."""
import math

import numpy as np
import torch

from .model import learning_rate, momentum_schedule, sample_masks


def effective_rank(z):
    """exp(entropy) of the normalized singular values of centered z (RankMe)."""
    z = np.asarray(z, dtype=float)
    s = np.linalg.svd(z - z.mean(axis=0), compute_uv=False)
    p = s / s.sum() if s.sum() > 0 else np.ones_like(s) / len(s)
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def ridge_probe(train, val, alpha):
    """Masked ridge regression per output column; returns the validation MSE over eligible entries.

    ``train``/``val`` are (features, targets, mask) arrays. Features are standardized with
    training statistics; each output column is fitted on its eligible training rows only.
    """
    squared, count = _ridge_errors(train, val, alpha)
    return squared / count


def cv_ridge_probe(x, y, m, alpha, folds=5, seed=0):
    """K-fold masked ridge probe inside one split; MSE pooled over all held-out eligible entries."""
    order = np.random.default_rng(seed).permutation(len(x))
    squared, count = 0.0, 0
    for held in np.array_split(order, folds):
        fit = np.setdiff1d(order, held)
        s, c = _ridge_errors((x[fit], y[fit], m[fit]), (x[held], y[held], m[held]), alpha)
        squared, count = squared + s, count + c
    return squared / count


def _ridge_errors(train, val, alpha):
    (x, y, m), (xv, yv, mv) = train, val
    x, y, xv, yv = (np.asarray(a, dtype=float) for a in (x, y, xv, yv))
    m, mv = np.asarray(m, dtype=bool), np.asarray(mv, dtype=bool)
    mean, std = x.mean(axis=0), x.std(axis=0)
    std[std == 0] = 1.0
    x, xv = (x - mean) / std, (xv - mean) / std
    squared, count = 0.0, 0
    for j in range(y.shape[1]):
        rows = m[:, j]
        xj, yj = x[rows], y[rows, j]
        x_mean, y_mean = xj.mean(axis=0), yj.mean()
        xc = xj - x_mean
        w = np.linalg.solve(xc.T @ xc + alpha * np.eye(x.shape[1]), xc.T @ (yj - y_mean))
        prediction = (xv[mv[:, j]] - x_mean) @ w + y_mean
        squared += float(((prediction - yv[mv[:, j], j]) ** 2).sum())
        count += int(mv[:, j].sum())
    return squared, count


def screen_diagnostics(model, x, y, m, alpha):
    """Collapse and probe indicators computed on the training split only (5-fold probes).

    ``x`` transformed inputs (tensor), ``y`` transformed targets and ``m`` eligibility (arrays).
    """
    tokens = model.encode_tokens(x).double().numpy()
    z = tokens.mean(axis=1)
    std = z.std(axis=0)
    unit = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    n = len(z)
    raw = x.double().numpy()
    return {"z_std_min": float(std.min()), "z_std_median": float(np.median(std)),
            "z_dims_below_1pct": int((std < 0.01 * std.max()).sum()),
            "token_spread_min": float(tokens.std(axis=0).mean(axis=1).min()),
            "rank_pooled": effective_rank(z), "rank_tokens": effective_rank(tokens.reshape(n, -1)),
            "cosine_mean": float(((unit @ unit.T).sum() - n) / (n * (n - 1))),
            "probe_z": cv_ridge_probe(z, y, m, alpha),
            "probe_raw_z": cv_ridge_probe(np.hstack([raw, z]), y, m, alpha),
            "probe_inputs_from_z": cv_ridge_probe(z, raw, np.ones_like(raw, dtype=bool), alpha)}


def diagnostics(model, x, y, m, alpha):
    """Collapse and usefulness indicators of the pooled target-encoder representation."""
    z = {s: model.embed(x[s]).double().numpy() for s in ("train", "val")}
    std = z["train"].std(axis=0)
    return {"z_std_mean": float(std.mean()), "z_std_min": float(std.min()),
            "z_effective_rank": effective_rank(z["train"]),
            "probe_val_mse": ridge_probe((z["train"], y["train"], m["train"]),
                                         (z["val"], y["val"], m["val"]), alpha)}


def pretrain(model, x_train, cfg, generator, on_epoch=None):
    """Train the context encoder and predictor; the target encoder follows by EMA.

    ``on_epoch(epoch, mean_loss)`` is called after every epoch (1-based). With
    ``cfg["regularizer"]`` of kind ``sigreg`` there is no EMA teacher: the target encoder is
    kept an exact copy of the context encoder, so ``embed`` reads the trained encoder.
    """
    regularizer = cfg.get("regularizer")
    shared = regularizer is not None and regularizer["kind"] == "sigreg"
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    n, batch = x_train.size(0), cfg["batch_size"]
    steps_per_epoch = math.ceil(n / batch)
    total = cfg["epochs"] * steps_per_epoch
    warmup = cfg["warmup_epochs"] * steps_per_epoch
    step = 0
    model.train()
    for epoch in range(1, cfg["epochs"] + 1):
        order = torch.randperm(n, generator=generator)
        losses = []
        for start in range(0, n, batch):
            xb = x_train[order[start:start + batch]]
            context, targets = sample_masks(xb.size(0), model.n_tokens, generator, cfg["context_share"],
                                            cfg["target_share"], cfg["n_targets"])
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, total, warmup, cfg["learning_rate"])
            loss = model.loss(xb, context, targets) if regularizer is None else \
                model.loss(xb, context, targets, regularizer, generator)
            if not torch.isfinite(loss):
                raise ValueError(f"non-finite pretraining loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
            optimizer.step()
            step += 1
            model.update_target(0.0 if shared else momentum_schedule(step, total, cfg["ema_start"], cfg["ema_end"]))
            losses.append(loss.item())
        if on_epoch is not None:
            on_epoch(epoch, float(np.mean(losses)))
    return step
