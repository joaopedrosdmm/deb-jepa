"""J1: the T-JEPA encoder and DEBNetHC trained together (linear probing, then fine-tuning).

``JointDEBNet`` takes E0's transformed inputs x, embeds them with a T-JEPA encoder
(z = mean of its tokens, as in E1), standardizes z with fixed training statistics and
feeds ``[x, z]`` to a DEBNetHC head with 34 + 64 inputs. It is E1 made differentiable:

* The head is built first and the encoder inside ``torch.random.fork_rng``, so the head's
  initial weights and every later random draw (dropout, data order) match E1's
  downstream run for the same seed.
* LP-FT (Kumar et al., 2022): the encoder starts frozen; ``lp_ft_schedule`` unfreezes it at
  a fixed epoch and adds it to the optimizer as a second parameter group with its own
  learning rate and weight decay.
* The encoder always runs in eval mode (its dropout is 0 in the no-reg config), and z's
  standardization stays fixed, so unfreezing changes only the weights.

With ``z_only=True`` (J1-z) the head sees z alone, with 64 inputs, as in E1-z: everything
the head learns then passes through the encoder.
"""
import copy

import numpy as np
import torch
import torch.nn as nn

from ..algorithms.neural_networks import DEBNet, DEBNetHC
from ..data.prepare_data_pytorch import LogScaleTensorTransformer
from .model import TJEPA, Encoder
from .pretrain import effective_rank, ridge_probe

Z_PREFIX = "z_"


def augment_types(types, n_z):
    """Column types of E1's derived dataset: the raw inputs followed by z_0..z_{n-1} (scale only)."""
    out = copy.deepcopy(types)
    z_cols = [f"{Z_PREFIX}{i}" for i in range(n_z)]
    if set(out["input"]["all"]).intersection(z_cols):
        raise ValueError("inputs already contain z columns")
    out["input"]["all"] += z_cols
    out["input"]["scale"] += z_cols
    return out


def z_only_types(types, n_z):
    """Column types of E1-z's derived dataset: the raw inputs replaced by z_0..z_{n-1} (scale only)."""
    out = copy.deepcopy(types)
    raw = set(out["input"]["all"])
    for key, cols in out["input"].items():
        out["input"][key] = [c for c in cols if c not in raw]
    return augment_types(out, n_z)


def head_types(types, n_z, z_only):
    return z_only_types(types, n_z) if z_only else augment_types(types, n_z)


def build_encoder(groups, cfg):
    return Encoder(groups, cfg["hidden"], cfg["encoder_layers"], cfg["encoder_heads"], cfg["encoder_ff"],
                   cfg["encoder_dropout"], cfg["reg_tokens"], cfg.get("final_norm", True))


def initial_encoder(seed, groups, cfg):
    """The encoder weights E1 starts from for ``seed`` (run_e1: manual_seed, then TJEPA), without touching the RNG."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        encoder = TJEPA(groups, cfg).target_encoder
    return {k: v.detach().clone() for k, v in encoder.state_dict().items()}


def load_encoder(path, input_columns, input_scaler):
    """Target-encoder weights saved by run_e1, after checking they were trained on the same inputs."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["input_columns"] != list(input_columns):
        raise ValueError(f"{path}: encoder input columns differ from the dataset")
    for key in ("mean", "std"):
        if not torch.equal(saved["input_scaler"][key], getattr(input_scaler, key).cpu()):
            raise ValueError(f"{path}: encoder input scaler {key} differs from the dataset")
    return saved


@torch.no_grad()
def embed(encoder_state, groups, cfg, x, batch_size=1024):
    """Mean-pooled token representation of transformed inputs x, in eval mode."""
    with torch.random.fork_rng(devices=[]):
        encoder = build_encoder(groups, cfg)
    encoder.load_state_dict(encoder_state)
    encoder.eval()
    return torch.cat([encoder(x[i:i + batch_size]).mean(1) for i in range(0, x.size(0), batch_size)])


def z_stats(z_train):
    """Mean and (unbiased) std of training z, as LogScaleTensorTransformer.fit computes them."""
    std, mean = torch.std_mean(z_train, dim=0)
    return mean, std


class JointDEBNet(nn.Module):
    def __init__(self, col_types, shared_hidden_layers, par_hidden_layers, dropout_prob, output_transformer,
                 input_transformer, use_skip_connection=True, clamp_function="logsigmoid", *, groups, encoder_cfg,
                 encoder_state, z_mean, z_std, z_only=False):
        super().__init__()
        n_z = encoder_cfg["hidden"]
        self.col_types = col_types
        self.z_only = z_only
        self.input_transformer = input_transformer
        self.output_transformer = output_transformer
        # Head first: it consumes the global RNG exactly as E1's 98-input (E1-z's 64-input) DEBNetHC does.
        self.head = DEBNetHC(head_types(col_types, n_z, z_only), shared_hidden_layers, par_hidden_layers,
                             dropout_prob, output_transformer, input_transformer, use_skip_connection, clamp_function)
        with torch.random.fork_rng(devices=[]):
            self.encoder = build_encoder(groups, encoder_cfg)
        self.encoder.load_state_dict(encoder_state)
        self.register_buffer("z_mean", z_mean.detach().clone().float())
        self.register_buffer("z_std", z_std.detach().clone().float())
        self.encoder_trainable = False
        self.encoder.requires_grad_(False)
        self.encoder.eval()

    def unfreeze_encoder(self):
        self.encoder_trainable = True
        self.encoder.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()  # never in training mode: fixed behaviour, no RNG use
        return self

    def z(self, x):
        if self.encoder_trainable and torch.is_grad_enabled():
            z = self.encoder(x).mean(1)
        else:
            with torch.no_grad():
                z = self.encoder(x).mean(1)
        return (z - self.z_mean) / self.z_std

    def forward(self, x):
        z = self.z(x)
        return self.head(z if self.z_only else torch.cat([x, z], dim=1))

    predict = DEBNet.predict


def make_factory(training, groups, encoder_cfg, encoder_state, z_mean, z_std, z_only=False):
    """A model_class for train_neural_network; the trainer does not pass clamp_function to factories."""
    def factory(**kwargs):
        kwargs.setdefault("clamp_function", training["clamp_function"])
        return JointDEBNet(**kwargs, groups=groups, encoder_cfg=encoder_cfg, encoder_state=encoder_state,
                           z_mean=z_mean, z_std=z_std, z_only=z_only)
    return factory


def optimizer_factory(model, config):
    """E0's AdamW over the head only, in the head's parameter order (as E1's optimizer sees them)."""
    return torch.optim.AdamW(model.head.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])


class LPFTSchedule:
    """on_epoch_start hook: unfreeze the encoder at ``unfreeze_epoch``; log diagnostics every ``every`` epochs.

    Diagnostics use no randomness: relative drift of the encoder weights from their start,
    the effective rank of validation z, and a ridge probe of z from train to validation.
    """

    def __init__(self, unfreeze_epoch, encoder_lr, encoder_weight_decay, every, x, y, m, probe_ridge=1.0):
        self.unfreeze_epoch, self.encoder_lr, self.encoder_wd = unfreeze_epoch, encoder_lr, encoder_weight_decay
        self.every, self.x, self.y, self.m, self.alpha = every, x, y, m, probe_ridge
        self.start = None
        self.rows = []

    def __call__(self, epoch, model, optimizer):
        if self.start is None:
            self.start = {k: v.detach().clone() for k, v in model.encoder.state_dict().items()}
        if epoch == self.unfreeze_epoch:
            model.unfreeze_encoder()
            optimizer.add_param_group({"params": list(model.encoder.parameters()), "lr": self.encoder_lr,
                                       "weight_decay": self.encoder_wd})
        if epoch % self.every == 0:
            self.log(epoch, model)

    @torch.no_grad()
    def log(self, epoch, model):
        state = model.encoder.state_dict()
        diff = sum(float((state[k] - v).pow(2).sum()) for k, v in self.start.items())
        norm = sum(float(v.pow(2).sum()) for v in self.start.values())
        z = {s: model.z(self.x[s]).double().numpy() for s in ("train", "val")}
        self.rows.append({"epoch": epoch, "encoder_trainable": model.encoder_trainable,
                          "encoder_relative_drift": (diff / norm) ** 0.5,
                          "z_effective_rank_val": effective_rank(z["val"]),
                          "z_probe_val_mse": ridge_probe((z["train"], self.y["train"], self.m["train"]),
                                                         (z["val"], self.y["val"], self.m["val"]), self.alpha)})


def checkpoint_payload(model, config, types, joint):
    return {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": config, "joint": joint, "column_types": types,
            "encoder_trainable": model.encoder_trainable,
            "scalers": {k: {a: getattr(model.input_transformer if k == "input" else model.output_transformer,
                                       a).detach().cpu() for a in ("mean", "std")}
                        for k in ("input", "output")}}


def restore_checkpoint(path, col_types=None):
    """Rebuild a JointDEBNet from its checkpoint (strict) in eval mode.

    With ``col_types`` the checkpoint must have been trained on exactly those columns.
    """
    saved = torch.load(path, map_location="cpu", weights_only=True)
    types, training, joint = saved["column_types"], saved["config"]["training"], saved["joint"]
    if col_types is not None and types != col_types:
        raise ValueError(f"{path}: checkpoint column types differ from the dataset")
    scalers = {}
    for kind in ("input", "output"):
        cols = types[kind]
        scalers[kind] = LogScaleTensorTransformer(cols["all"], cols["log"], cols["scale"])
        for key in ("mean", "std"):
            setattr(scalers[kind], key, saved["scalers"][kind][key])
    state = saved["state_dict"]
    encoder_state = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}
    model = JointDEBNet(types, training["shared_hidden_layers"], training["par_hidden_layers"], training["dropout_prob"],
                        scalers["output"], scalers["input"], training["use_skip_connection"],
                        training["clamp_function"], groups=joint["groups"], encoder_cfg=joint["encoder_model"],
                        encoder_state=encoder_state, z_mean=state["z_mean"], z_std=state["z_std"],
                        z_only=joint.get("z_only", False))
    if saved["encoder_trainable"]:
        model.unfreeze_encoder()
    model.load_state_dict(state, strict=True)
    return model.eval()
