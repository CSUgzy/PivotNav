"""Train-only geometry supervision on causal GDN observation readouts."""

import json
from contextlib import contextmanager

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from qwen_vl.eval.habitat_r2r import sha256


MAX_REFERENCE_ERROR_M = 1.
MAX_BLOCKED_POS_WEIGHT = 10.
WAYPOINT_HORIZONS = (4, 8, 16)
GRADIENT_MONITOR_STEPS = 50
COMPONENT_STEPS = (10, 50, 128, 256, 384, 512)
RECIPES = {
    "original": dict(beta=1., pos_weight_cap=MAX_BLOCKED_POS_WEIGHT, blocked_coefficient=1.),
    "balanced": dict(beta=.1, pos_weight_cap=4., blocked_coefficient=.25),
}


class GeometryTask(nn.Module):
    def __init__(self, directory, episode_ids, hidden_size, layer, recipe="original"):
        super().__init__()
        self.recipe = recipe
        self.settings = RECIPES[recipe]
        manifest = json.loads((directory / "manifest.json").read_text())
        label_path = directory / "labels.npz"
        self.digest = sha256(label_path)
        if manifest["labels_sha256"] != self.digest:
            raise ValueError("Geometry label archive hash is inconsistent")
        entries = {row["uid"]: row for row in manifest["episodes"] if row["partition"] == "train"}
        if set(episode_ids) - entries.keys():
            raise ValueError("Episode list extends outside the training geometry archive")
        self.offsets = {uid: (entries[uid]["start"], entries[uid]["end"]) for uid in episode_ids}
        self.layer = layer
        self.head = nn.Sequential(nn.Linear(2 * hidden_size, 256), nn.GELU(), nn.Linear(256, 20))
        with np.load(label_path) as src:
            self.actions = src["actions"]
            n = len(self.actions)
            waypoints, waypoint_valid = src["waypoint_xz_m"], src["waypoint_valid"]
            train_frames = np.concatenate([np.arange(a, b) for a, b in self.offsets.values()])
            aligned = np.isfinite(src["ref_position_error_m"]) & (src["ref_position_error_m"] <= MAX_REFERENCE_ERROR_M)
            waypoint_valid &= aligned[:, None]
            bearing_valid = src["bearing_valid"] & aligned[:, None]
            for i, horizon in enumerate(WAYPOINT_HORIZONS):
                waypoint_valid[:-horizon, i] &= aligned[horizon:]
                waypoint_valid[-horizon:, i] = False
                bearing_valid[:, i] &= waypoint_valid[:, i]

            travel_valid = src["travel_valid"][:, 0] & aligned[:, None]
            blocked = src["blocked"][:, 0]
            present = travel_valid[train_frames]
            labels_blocked = blocked[train_frames]
            positives = np.count_nonzero(present & labels_blocked, axis=0)
            negatives = np.count_nonzero(present & ~labels_blocked, axis=0)
            ratio = np.divide(negatives, positives, out=np.ones(3), where=positives > 0)
            pos_weight = np.clip(ratio, 1., self.settings["pos_weight_cap"])
            self.register_buffer("blocked_pos_weight", torch.tensor(pos_weight, dtype=torch.float32), persistent=False)
            self.blocked_counts = dict(positive=positives.tolist(), negative=negatives.tolist())
            self.blocked_weight = pos_weight.tolist()
            self.excluded_train_frames = int(np.count_nonzero(~aligned[train_frames]))

            norms = np.linalg.norm(waypoints, axis=-1)
            self.waypoint_scale = [
                max(.25, float(np.quantile(observed, .95))) if len(observed) else 1.
                for observed in (norms[train_frames, i][waypoint_valid[train_frames, i]] for i in range(3))]
            coordinates = waypoints / np.asarray(self.waypoint_scale)[None, :, None]
            labels = [
                coordinates.reshape(n, 6), src["waypoint_sin_cos"].reshape(n, 6),
                src["dtg_normalized"][:, None], src["reference_progress"][:, None],
                src["travel_m"][:, 0] / .25, blocked,
            ]
            masks = [
                np.repeat(waypoint_valid, 2, axis=1), np.repeat(bearing_valid, 2, axis=1),
                (src["dtg_valid"] & aligned)[:, None], (src["progress_valid"] & aligned)[:, None],
                travel_valid, travel_valid,
            ]
            mask = np.concatenate(masks, axis=1)
            self.targets = torch.from_numpy(np.where(mask, np.concatenate(labels, axis=1), 0).astype(np.float32))
            self.valid = torch.from_numpy(mask)
        self.slices = dict(waypoints=slice(0, 6), bearings=slice(6, 12), dtg=slice(12, 13),
                           progress=slice(13, 14), travel=slice(14, 17), blocked=slice(17, 20))

    def predict(self, hidden):
        hidden = hidden.float()
        delta = torch.cat((torch.zeros_like(hidden[:1]), hidden[1:] - hidden[:-1]))
        return self.head(torch.cat((hidden, delta), dim=-1))

    def loss(self, episode, hidden):
        start, end = self.offsets[episode.uid]
        if len(hidden) != end - start or not np.array_equal(self.actions[start:end], episode.actions):
            raise ValueError(f"Geometry labels differ from the physical actions for {episode.uid}")
        # The observation at t and the differences from t-1 are both available before predicting a_t.
        prediction = self.predict(hidden)
        target = self.targets[start:end].to(prediction.device)
        valid = self.valid[start:end].to(prediction.device)
        losses = {}
        for name, sl in self.slices.items():
            if name == "blocked":
                error = F.binary_cross_entropy_with_logits(
                    prediction[:, sl], target[:, sl], pos_weight=self.blocked_pos_weight, reduction="none")
            else:
                error = F.smooth_l1_loss(prediction[:, sl], target[:, sl], beta=self.settings["beta"], reduction="none")
            mask = valid[:, sl]
            losses[name] = (error * mask).sum() / mask.sum().clamp_min(1)
        return torch.stack(list(self.weighted(losses).values())).mean(), losses

    def weighted(self, raw):
        return dict(raw, blocked=raw["blocked"] * self.settings["blocked_coefficient"])


class GeometryGradients:
    """Accumulate episode gradients without writing to the optimizer's .grad."""

    def __init__(self, parameter, names=()):
        self.parameter = parameter
        self.names = tuple(names)
        self.buffer = parameter.new_zeros((len(self.names) or 1, *parameter.shape), dtype=torch.float32)

    @contextmanager
    def capture(self, model, layer, sequence):
        """Save only the observation rows needed for the out_proj B Jacobian."""
        decoder = model.backbone.model.language_model.layers[layer]
        rows = torch.tensor([g.response_start - 1 for g in sequence.groups], device=self.parameter.device)
        inputs = []

        def save_rows(module, args):
            inputs.append(args[0].detach()[0].index_select(0, rows))

        with decoder.linear_attn.out_proj.register_forward_pre_hook(save_rows), \
                decoder.post_attention_layernorm.register_forward_pre_hook(save_rows):
            yield
        self.decoder = decoder
        self.inputs = inputs

    def add_local(self, task, episode, hidden, scale):
        # After out_proj every operation in this layer is token-local. Anchor values at
        # the actual BF16 activations while differentiating just the LoRA B path.
        x, residual = self.inputs
        self.inputs = None
        proj = self.decoder.linear_attn.out_proj
        low_rank = F.linear(x, proj.a.detach().to(x.dtype))
        delta = F.linear(low_rank, self.parameter.to(x.dtype)) * proj.scale
        residual = residual + (delta - delta.detach())
        y = residual + self.decoder.mlp(self.decoder.post_attention_layernorm(residual))
        local = hidden.detach() + (y - y.detach())
        auxiliary, raw = task.loss(episode, local)
        self.add(task, auxiliary, raw, scale)

    def add(self, task, auxiliary, raw, scale):
        terms = task.weighted(raw) if self.names else {"total": auxiliary}
        for buffer, term in zip(self.buffer, terms.values(), strict=True):
            grad, = torch.autograd.grad(term * (scale / len(terms)), self.parameter, retain_graph=True)
            buffer.add_(grad.detach())
            del grad

    def measure(self, total, *, parallel=False):
        if parallel:
            torch.distributed.all_reduce(self.buffer, op=torch.distributed.ReduceOp.SUM)
        aux = self.buffer.sum(0)
        action = total.detach() - aux
        aux_norm, action_norm = torch.stack((aux.norm(), action.norm())).tolist()
        if not np.isfinite([aux_norm, action_norm]).all() or min(aux_norm, action_norm) <= 0:
            raise RuntimeError("Invalid auxiliary or action gradient at the monitored GDN layer")
        result = dict(weighted_aux_norm=aux_norm, action_norm=action_norm,
                      aux_over_action=aux_norm / action_norm)
        if self.names:
            vectors = self.buffer.flatten(1)
            norms = vectors.norm(dim=1)
            cosines = F.cosine_similarity(vectors, action.flatten()[None], dim=1, eps=1e-30)
            stats = torch.stack((norms, norms / norms.sum(), cosines), dim=1).tolist()
            result["components"] = {
                name: dict(norm=n, share=share, action_cosine=cos if n else None)
                for name, (n, share, cos) in zip(self.names, stats, strict=True)}
        return result
