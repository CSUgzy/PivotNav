"""LoRA for the language mixer projections and native evaluator export."""

import math
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from qwen_vl.eval.habitat_r2r import atomic_json


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        factory = {"device": base.weight.device, "dtype": torch.float32}
        self.a = nn.Parameter(torch.empty(rank, base.in_features, **factory))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, **factory))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        delta = F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype))
        return self.base(x) + delta * self.scale

    @torch.no_grad()
    def merged_weight(self):
        weight = self.base.weight
        return torch.addmm(weight.float(), self.b, self.a, alpha=self.scale).to(weight.dtype)


def add_adapters(model, rank, alpha, expanded=True):
    model.requires_grad_(False)
    adapters = {}
    for index, decoder in enumerate(model.backbone.model.language_model.layers):
        if decoder.layer_type == "linear_attention":
            mixer_name, projections = "linear_attn", ("in_proj_qkv", "out_proj")
            if expanded:
                projections += ("in_proj_z", "in_proj_a", "in_proj_b")
        else:
            mixer_name, projections = "self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")
        targets = [(mixer_name, projections)]
        if expanded:
            targets.append(("mlp", ("gate_proj", "up_proj", "down_proj")))
        for group, names in targets:
            parent = getattr(decoder, group)
            for name in names:
                base = getattr(parent, name)
                effective_rank = min(rank, base.out_features // 2) if name in ("in_proj_a", "in_proj_b") else rank
                linear = LoRALinear(base, effective_rank, alpha * effective_rank / rank)
                setattr(parent, name, linear)
                adapters[f"layers.{index}.{group}.{name}"] = (parent, name, linear)
    return adapters


def adapter_parameters(adapters):
    return [param for _, _, adapter in adapters.values() for param in (adapter.a, adapter.b)]


def adapter_state(adapters):
    return {path: {"a": module.a.detach(), "b": module.b.detach()}
            for path, (_, _, module) in adapters.items()}


@torch.no_grad()
def restore_adapters(adapters, state):
    if adapters.keys() != state.keys():
        raise ValueError("Checkpoint and current LoRA modules differ")
    for path, (_, _, adapter) in adapters.items():
        adapter.load_state_dict({"base." + k: v for k, v in adapter.base.state_dict().items()}
                                | state[path], strict=True)


def gradient_groups(adapters):
    groups = {}
    for path, (_, _, adapter) in adapters.items():
        _, _, group, projection = path.split(".")
        if group == "linear_attn":
            group = {"in_proj_z": "gdn_z", "in_proj_a": "gdn_a", "in_proj_b": "gdn_b"}.get(
                projection, "gdn_qkv_out")
        groups.setdefault(group, []).extend((adapter.a, adapter.b))
    return groups


def shared_text_weights(model):
    backbone = model.backbone
    input_weight = backbone.model.language_model.embed_tokens.weight
    output_weight = backbone.lm_head.weight
    shared = input_weight.data_ptr() == output_weight.data_ptr()
    if shared != backbone.config.tie_word_embeddings:
        raise ValueError("Shared input embeddings and LM head differ from the base configuration")
    return shared


@torch.no_grad()
def merged_state_dict(model, adapters):
    """Independent CPU snapshot at native parameter names, with the shared LM head."""
    shared = shared_text_weights(model)
    prefix = "backbone.model.language_model."
    adapters = {prefix + name: adapter for name, (_, _, adapter) in adapters.items()}
    duplicate = "backbone.model.language_model.embed_tokens.weight"
    metadata = {duplicate: "backbone.lm_head.weight"} if shared else {}
    weights = {}
    for name, tensor in model.state_dict().items():
        if name in metadata:
            continue
        if ".parametrizations." in name:
            module_path, suffix = name.split(".parametrizations.", 1)
            parameter, _, source = suffix.partition(".")
            if source != "original":
                raise ValueError(f"Unexpected native parametrization state {name}")
            name = f"{module_path}.{parameter}"
            tensor = getattr(model.get_submodule(module_path), parameter)
        parent, parameter = name.rsplit(".", 1)
        if parent in adapters:
            continue
        if parent.endswith(".base") and parent[:-5] in adapters:
            adapter = adapters[parent[:-5]]
            if parameter == "weight":
                tensor = adapter.merged_weight()
            name = f"{parent[:-5]}.{parameter}"
        weights[name] = tensor.detach().to(device="cpu", copy=True).contiguous()
    return weights, metadata, shared


def export_merged_checkpoint(model, serializer, adapters, path, calibration, run):
    """Atomically publish a native snapshot without mutating the live training model."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state, metadata, shared = merged_state_dict(model, adapters)
    with tempfile.TemporaryDirectory(prefix=f".{path.name}-", dir=path.parent) as directory:
        temporary = Path(directory) / "export"
        temporary.mkdir()
        weights = temporary / "model.safetensors"
        navigation = temporary / "navigation.json"
        save_file(state, str(weights), metadata=metadata)
        atomic_json(navigation, serializer.metadata())
        weights.chmod(navigation.stat().st_mode & 0o777)
        atomic_json(temporary / "calibration.json", calibration)
        atomic_json(temporary / "sft_run.json", run | {"shared_text_weights": shared})
        temporary.rename(path)
    return shared


class NativeParameterCast(nn.Module):
    """Use a native compute dtype with an FP32 optimizer parameter."""

    def __init__(self, dtype):
        super().__init__()
        self.dtype = dtype

    def forward(self, master):
        return master.to(self.dtype)


def configure_native(model, variant):
    """Unfreeze exactly the native parameters selected by the experiment."""
    from torch.nn.utils import parametrize

    if variant not in ("lora", "merger", "gdn", "merger-gdn"):
        raise ValueError(f"Unknown native training variant {variant}")
    backbone = model.backbone.model
    roots = []
    if variant in ("merger", "merger-gdn"):
        roots.append(("merger", "backbone.model.visual.merger", backbone.visual.merger))
    if variant in ("gdn", "merger-gdn"):
        for i, decoder in enumerate(backbone.language_model.layers):
            if decoder.layer_type != "linear_attention":
                continue
            mixer = decoder.linear_attn
            prefix = f"backbone.model.language_model.layers.{i}.linear_attn"
            roots.extend(("gdn", path, module) for path, module in (
                (prefix, mixer), (prefix + ".conv1d", mixer.conv1d), (prefix + ".norm", mixer.norm)))

    native = {}
    for group, prefix, module in roots:
        for name, value in list(module.named_parameters(recurse=group == "merger")):
            if group == "gdn" and prefix.endswith(".linear_attn"):
                if name not in ("A_log", "dt_bias"):
                    continue
            path, _, leaf = name.rpartition(".")
            owner = module.get_submodule(path) if path else module
            if value.dtype != torch.float32:
                dtype = value.dtype
                setattr(owner, leaf, nn.Parameter(value.detach().float(), requires_grad=False))
                parametrize.register_parametrization(owner, leaf, NativeParameterCast(dtype), unsafe=True)
                value = owner.parametrizations[leaf].original
            value.requires_grad_(True)
            decay = (value.ndim >= 2 and leaf == "weight"
                     and (group == "merger" or prefix.endswith(".conv1d")))
            native[f"{prefix}.{name}"] = (group, value, decay)
    return native


def optimizer_groups(adapters, native, lr, decay, model=None, *, gdn_weight_decay=0.01, gdn_lr=1e-5):
    groups = [dict(params=adapter_parameters(adapters), lr=lr, weight_decay=decay, name="lora")]
    for name, peak, weight_decay in (("merger", 2e-5, 0.01), ("gdn", gdn_lr, gdn_weight_decay)):
        for apply_decay in (True, False):
            params = [p for group, p, decayed in native.values() if group == name and decayed == apply_decay]
            if params:
                groups.append(dict(params=params, lr=peak, weight_decay=weight_decay if apply_decay else 0.,
                                   name=f"{name}_{'weight' if apply_decay else 'no_decay'}"))
    ids = [id(p) for group in groups for p in group["params"]]
    if (len(set(ids)) != len(ids)
            or (model is not None and set(ids) != {id(p) for p in model.parameters() if p.requires_grad})):
        raise ValueError("Trainable parameter IDs do not match the optimizer groups")
    return groups


@torch.no_grad()
def restore_native(native, state):
    if native.keys() != state.keys():
        raise ValueError("Checkpoint and configured native trainable parameters differ")
    for name, (_, param, _) in native.items():
        param.copy_(state[name])
