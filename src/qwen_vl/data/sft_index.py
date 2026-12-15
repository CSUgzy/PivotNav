"""Index official navigation instructions and pre-action RGB trajectories."""

import gzip
import hashlib
import io
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image

from qwen_vl.contracts import ACTIONS
from qwen_vl.data.episode_serializer import MAX_RESPONSE_TOKENS
from qwen_vl.data.sft_actions import (
    HABITAT_TO_CLASS, REPLAY_DATASETS, replay_actions, replay_geometry, validate_expert_actions,
)
from qwen_vl.eval.habitat_r2r import atomic_json, sha256
from qwen_vl.memory.contract import canonical_sha256

DATASETS = {"r2r": "R2R-CE-640x480", "rxr": "RxR-CE-640x480"}
FRAME_NAME = re.compile(r"step_([0-9]+)_([A-Z_]+)\.png")


@dataclass(frozen=True)
class Episode:
    dataset: str
    split: str
    episode_id: str
    scene: str
    instruction: str
    frame_dir: str
    frames: tuple[str, ...]
    actions: tuple[int, ...]
    logical_token_reservation: int | None = None

    @property
    def uid(self):
        return f"{self.dataset}:{self.split}:{self.episode_id}"

    @property
    def expert_actions(self):
        return self.actions

    def __len__(self):
        return len(self.actions)


def _read_gzip(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return json.load(file)


class ContextOverflow(ValueError):
    def __init__(self, reserved, limit, actions):
        super().__init__(f"complete episode requires {reserved} logical tokens (limit {limit})")
        self.details = dict(code="context_overflow", logical_token_reservation=reserved,
                            max_logical_context_tokens=limit, actions=actions)


def context_contract(serializer, observation_tokens):
    return dict(template_sha256=serializer.template_hash,
                action_token_ids=serializer.action_ids, separator_ids=serializer.separator,
                observation_tokens=observation_tokens,
                max_prefix_tokens=serializer.config["observations"]["max_prefix_tokens"],
                max_step_group_tokens=serializer.config["observations"]["max_step_group_tokens"],
                max_logical_context_tokens=serializer.config["runtime"]["max_logical_context_tokens"],
                max_response_tokens=MAX_RESPONSE_TOKENS)


def logical_reservation(prefix_tokens, actions, context):
    observation = context["observation_tokens"]
    separator = len(context["separator_ids"])
    previous = sum(observation + len(context["action_token_ids"][HABITAT_TO_CLASS[a]]) + separator
                   for a in actions[:-1])
    return prefix_tokens + previous + observation + context["max_response_tokens"] + separator


def _audit_episode(data_root, dataset, annotation, ground_truth, replay_contract=None,
                   prefix_tokens=None, context=None):
    episode_id = str(annotation["episode_id"])
    if not episode_id.isdecimal():
        raise ValueError("invalid episode ID")
    instruction = annotation["instruction"]["instruction_text"]
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("missing instruction text")
    gt = ground_truth.get(episode_id)
    if gt is None:
        raise ValueError("missing ground truth")
    actions = gt["actions"]
    validate_expert_actions(actions)
    frame_dir = Path("trajectory_data", DATASETS[dataset], "train", episode_id)
    reservation = None
    if replay_contract is not None:
        frame_dir = Path(REPLAY_DATASETS[dataset][2], episode_id)
        actions = replay_actions(dataset, actions)
        reservation = logical_reservation(prefix_tokens, actions, context)
        limit = context["max_logical_context_tokens"]
        if reservation > limit:
            raise ContextOverflow(reservation, limit, len(actions))
        try:
            replay = json.loads((data_root / frame_dir / "replay.json").read_text())
        except FileNotFoundError as exc:
            raise ValueError("missing 79-degree replay") from exc
        required = dict(replay_contract, episode_id=episode_id, frames=len(actions))
        if any(replay.get(key) != value for key, value in required.items()):
            raise ValueError("Replay metadata differs from the official source or training geometry")
    try:
        with os.scandir(data_root / frame_dir) as entries:
            files = [entry.name for entry in entries if entry.name.lower().endswith(".png")]
    except FileNotFoundError as exc:
        raise ValueError("missing frame directory") from exc
    frames = {}
    for name in sorted(files):
        match = FRAME_NAME.fullmatch(name)
        if match is None:
            raise ValueError(f"invalid frame filename {name}")
        step, label = int(match[1]), match[2]
        if step in frames:
            raise ValueError(f"duplicate frame step {step}")
        frames[step] = (name, label)
    expected = set(range(len(actions)))
    if frames.keys() != expected:
        missing = sorted(expected - frames.keys())
        extra = sorted(frames.keys() - expected)
        raise ValueError(f"invalid frame steps, missing {missing}, unexpected {extra}")
    for step, action in enumerate(actions):
        expected_label = ACTIONS[HABITAT_TO_CLASS[action]]
        if frames[step][1] != expected_label:
            raise ValueError(f"frame {step} label {frames[step][1]} differs from GT {expected_label}")
    return Episode(dataset, "train", episode_id, annotation["scene_id"],
                   instruction.strip(), frame_dir.as_posix(),
                   tuple(frames[i][0] for i in range(len(actions))), tuple(actions), reservation)


def open_frame(data_root, episode, step):
    root = getattr(episode, "frame_root", None)
    path = (Path(root) if root else data_root) / episode.frame_dir / episode.frames[step]
    source = path
    if root:
        path = path.resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"{episode.uid} step {step}: frame leaves the approved root")
        frame = path.read_bytes()
        if hashlib.sha256(frame).hexdigest() != episode.frame_sha256[step]:
            raise ValueError(f"{episode.uid} step {step}: frame digest changed")
        source = io.BytesIO(frame)
    with Image.open(source) as image:
        if (image.format, image.mode, image.size) != ("PNG", "RGB", (640, 480)):
            raise ValueError(f"{episode.uid} step {step}: expected RGB 640x480 PNG at {path}")
        return image.copy()


def build_index(data_root, datasets, seed, dev_scenes, serializer, config_dir,
                audit_samples=8, workers=16):
    """Scan every frame name, then decode every PNG in a fixed sample per dataset."""
    episodes, anomalies, decoded, sources = [], [], {}, {}
    geometry = {}
    scene_ids = set()
    observation = serializer.encode_observation(Image.new("RGB", (640, 480)))
    context = context_contract(serializer, observation["input_ids"].numel())
    for dataset in datasets:
        directory = Path("datasets", dataset, "train")
        name, replay_config, _, _, _ = REPLAY_DATASETS[dataset]
        annotation_path = directory / f"{name}.json.gz"
        gt_path = directory / f"{name}_gt.json.gz"
        annotations = _read_gzip(data_root / annotation_path)["episodes"]
        ground_truth = _read_gzip(data_root / gt_path)
        sources[dataset] = {p.as_posix(): sha256(data_root / p) for p in (annotation_path, gt_path)}
        if dataset == "rxr":
            annotations = [
                item for item in annotations
                if item.get("info", {}).get("role") == "guide"
                and item["instruction"].get("language") in {"en-US", "en-IN"}
            ]
        scene_ids.update(item["scene_id"] for item in annotations)
        replay_contract = dict(replay_geometry(dataset),
                               habitat_config_sha256=sha256(config_dir / replay_config),
                               gt_sha256=sources[dataset][gt_path.as_posix()],
                               annotation_sha256=sources[dataset][annotation_path.as_posix()])
        geometry[dataset] = replay_contract
        ids = Counter(str(item["episode_id"]) for item in annotations)
        prefix_tokens, prefix_errors = {}, {}
        for annotation in annotations:
            key = str(annotation["episode_id"])
            try:
                instruction = annotation["instruction"]["instruction_text"]
                if not isinstance(instruction, str) or not instruction.strip():
                    raise ValueError("missing instruction text")
                prefix_tokens[key] = serializer.encode_prefix(instruction.strip())["input_ids"].numel()
            except (TypeError, ValueError, KeyError, OSError) as exc:
                prefix_errors[key] = str(exc)

        def audit(annotation):
            key = str(annotation["episode_id"])
            try:
                if ids[key] != 1:
                    raise ValueError("duplicate official episode ID")
                if key in prefix_errors:
                    raise ValueError(prefix_errors[key])
                return _audit_episode(data_root, dataset, annotation, ground_truth, replay_contract,
                                      prefix_tokens[key], context)
            except (ValueError, KeyError, OSError) as exc:
                return dict(dataset=dataset, split="train", episode_id=key, reason=str(exc),
                            **getattr(exc, "details", {}))

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(audit, annotations))
        valid = [row for row in results if isinstance(row, Episode)]
        anomalies.extend(row for row in results if isinstance(row, dict))
        sample = sorted(valid, key=lambda ep: canonical_sha256([seed, ep.uid]))[:audit_samples]
        decoded[dataset] = []
        rejected = set()
        for episode in sample:
            try:
                for step in range(len(episode)):
                    open_frame(data_root, episode, step)
            except (ValueError, OSError) as exc:
                rejected.add(episode.uid)
                anomalies.append(dict(dataset=dataset, split="train", episode_id=episode.episode_id,
                                      reason=str(exc)))
            else:
                decoded[dataset].append(dict(episode_id=episode.episode_id, frames=len(episode)))
        episodes.extend(ep for ep in valid if ep.uid not in rejected)

    episodes.sort(key=lambda ep: (ep.dataset, int(ep.episode_id)))
    scenes = sorted(scene_ids, key=lambda scene: canonical_sha256([seed, scene]))
    if not 0 <= dev_scenes < len(scenes):
        raise ValueError(f"Requested {dev_scenes} dev scenes from {len(scenes)} valid scenes")
    dev = set(scenes[:dev_scenes])
    return {
        "version": 2, "seed": seed, "sources": sources, "geometry": geometry, "context": context,
        "episodes": [asdict(ep) for ep in episodes],
        "split": {
            "dev_scenes": sorted(dev),
            "train_scenes": sorted(set(scenes) - dev),
            "train": [ep.uid for ep in episodes if ep.scene not in dev],
            "dev": [ep.uid for ep in episodes if ep.scene in dev],
        },
        "decoded_samples": decoded, "anomalies": anomalies,
    }


def save_index(path, manifest):
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, manifest)


def load_index(path):
    manifest = json.loads(path.read_text())
    if manifest["version"] not in (1, 2):
        raise ValueError(f"Unsupported SFT index version {manifest['version']}")
    episodes = {}
    for row in manifest["episodes"]:
        episode = Episode(**(row | {"actions": tuple(row["actions"]), "frames": tuple(row["frames"])}))
        if manifest["version"] == 2 and (episode.logical_token_reservation is None or
                episode.logical_token_reservation > manifest["context"]["max_logical_context_tokens"]):
            raise ValueError(f"Invalid context reservation for {episode.uid}")
        if episode.uid in episodes:
            raise ValueError(f"Duplicate index entry {episode.uid}")
        episodes[episode.uid] = episode
    return manifest, episodes
