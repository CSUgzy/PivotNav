"""Verified mixed S1/S2 manifests. Online observations always follow executed actions."""

import hashlib
import io
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from qwen_vl.contracts import HABITAT_IDS
from qwen_vl.data.sft_actions import HABITAT_TO_CLASS
from qwen_vl.data.sft_index import Episode, context_contract, load_index, logical_reservation
from qwen_vl.eval.habitat_r2r import atomic_json, sha256
from qwen_vl.memory.contract import canonical_sha256

VERSION = 3
COMPLEMENTARY = "complementary_by_source_uid"


@dataclass(frozen=True)
class DaggerEpisode(Episode):
    source_uid: str = ""
    frame_root: str = ""
    frame_sha256: tuple = ()
    labels: tuple = ()
    proposed_actions: tuple = ()
    interventions: tuple = ()
    takeover_ids: tuple = ()
    termination: str = ""
    episode_digest: str = ""

    @property
    def uid(self):
        return f"dagger/{self.dataset}/{self.split}/{self.episode_id}"

    @property
    def expert_actions(self):
        return self.labels


def _json(path):
    return json.loads(path.read_text())


def _rank(seed, salt, uid):
    return hashlib.sha256(f"{seed}:{salt}:{uid}".encode()).digest()


def _contained(root, relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a relative path within {root}: {relative}")
    path = (root / path).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path leaves the approved root: {path}")
    return path


def _sample(rows, count, seed, salt, uid):
    strata = defaultdict(list)
    for row, ep in rows:
        strata[ep.dataset, ep.scene, min(len(ep) // 50, 4)].append(row)
    total = len(rows)
    if not 0 < count <= total:
        raise ValueError(f"Requested {count} eligible {salt} rows, available {total}")
    quotas = {key: len(values) * count // total for key, values in strata.items()}
    priority = sorted(strata, key=lambda key: (-(len(strata[key]) * count % total), key))
    for key in priority[:count - sum(quotas.values())]:
        quotas[key] += 1
    return [row for key, values in sorted(strata.items())
            for row in sorted(values, key=lambda item: _rank(seed, salt, uid(item)))[:quotas[key]]]


def _validate_actions(executed, expert, proposed, termination, cap):
    def legal(action):
        return type(action) is int and action in HABITAT_IDS

    if not 1 <= len(executed) <= cap or len(executed) != len(expert) or len(executed) != len(proposed):
        raise ValueError("Mismatched or oversized DAgger action arrays")
    if not (all(map(legal, executed)) and all(map(legal, expert))
            and all(a is None or legal(a) for a in proposed)):
        raise ValueError("Invalid DAgger Habitat action")
    if 0 in executed[:-1]:
        raise ValueError("Executed history continues after STOP")
    if termination == "executed_stop" and executed[-1] == 0:
        return
    if termination == "step_cap" and len(executed) == cap and executed[-1] != 0:
        return
    raise ValueError("DAgger executed actions and termination disagree")


def _audit_episode(collection, path, parent, serializer, context, cap, stop_step=None, *, prefix=None,
                   expected_episode_sha256=None, expected_keep=None):
    raw_episode = path.read_bytes()
    episode_digest = hashlib.sha256(raw_episode).hexdigest()
    if expected_episode_sha256 is not None and episode_digest != expected_episode_sha256:
        raise ValueError(f"Raw paper episode differs from its audit: {parent.uid}")
    entry = json.loads(raw_episode.decode("utf-8"))
    if expected_keep is not None and entry["raw_rollout_metrics"]["keep"] != expected_keep:
        raise ValueError(f"Paper retention differs from raw rollout: {parent.uid}")
    if entry.get("dataset") != parent.dataset or str(entry.get("episode_id")) != parent.episode_id:
        raise ValueError(f"DAgger source differs from the frozen index: {path}")
    if entry.get("instruction") != parent.instruction or entry.get("source_scene", entry.get("scene_id")) != parent.scene:
        raise ValueError(f"DAgger instruction/scene differs from the frozen index: {path}")
    rows = entry["actions"]
    if [row["step"] for row in rows] != list(range(len(rows))):
        raise ValueError(f"DAgger steps are not contiguous: {path}")
    executed = [r["executed_action"] for r in rows]
    expert = [r["expert_action"] for r in rows]
    proposed = [r["proposed_action"] for r in rows]
    termination = entry["termination"]
    _validate_actions(executed, expert, proposed, termination, cap)
    if prefix is None:
        prefix = serializer.encode_prefix(parent.instruction)["input_ids"].numel()
    maximum = context["max_logical_context_tokens"]
    observation = context["observation_tokens"]
    separator = len(context["separator_ids"])
    codes = context["action_token_ids"]
    tokens = prefix
    for action, label in zip(executed, expert):
        expert_size = len(codes[HABITAT_TO_CLASS[label]])
        if tokens + observation + expert_size + separator > maximum:
            raise ValueError(f"Expert response exceeds context in {path}")
        tokens += observation + len(codes[HABITAT_TO_CLASS[action]]) + separator
    reserve = logical_reservation(prefix, executed, context)
    if reserve > maximum:
        raise ValueError(f"Executed episode exceeds context in {path}")

    frame_dir = path.parent.relative_to(collection).as_posix()
    expected_names = [f"{i:04d}.png" for i in range(len(executed))]
    if set(expected_names) != {p.name for p in path.parent.glob("*.png")}:
        raise ValueError(f"DAgger frame count or filenames differ in {path.parent}")
    digests = entry["frame_sha256"]
    if len(digests) != len(expected_names):
        raise ValueError(f"DAgger frame digests differ in {path}")
    for name, expected in zip(expected_names, digests):
        frame = _contained(collection, Path(frame_dir) / name)
        raw_frame = frame.read_bytes()
        if hashlib.sha256(raw_frame).hexdigest() != expected:
            raise ValueError(f"DAgger frame digest mismatch: {frame}")
        with Image.open(io.BytesIO(raw_frame)) as image:
            if (image.format, image.mode, image.size) != ("PNG", "RGB", (640, 480)):
                raise ValueError(f"Invalid DAgger frame: {frame}")
            image.verify()
    if stop_step is not None:
        if type(stop_step) is not int or not 0 <= stop_step < len(rows) or proposed[stop_step] != 0:
            raise ValueError(f"Invalid derived STOP position in {path}")
        end = stop_step + 1
        rows, expected_names, digests = rows[:end], expected_names[:end], digests[:end]
        executed, expert, proposed = executed[:stop_step] + [0], expert[:stop_step] + [0], proposed[:end]
        termination = "executed_stop"
        reserve = logical_reservation(prefix, executed, context)
    return dict(sample_uid=f"dagger/{parent.dataset}/train/{parent.episode_id}", source_uid=parent.uid,
                dataset=parent.dataset, episode_id=parent.episode_id, scene=parent.scene,
                instruction=parent.instruction, frame_dir=frame_dir, frames=expected_names, frame_sha256=digests,
                executed_actions=executed, expert_actions=expert, proposed_actions=proposed,
                interventions=[r.get("interventions", r["intervention"]) for r in rows],
                takeover_ids=[r["takeover_id"] for r in rows], termination=termination,
                logical_token_reservation=reserve, episode_digest=episode_digest)


def build_dagger_index(s1_index, collection, count, seed, out, serializer, *, corrections=None, workers=1):
    s1_index, collection, out = (Path(p).resolve() for p in (s1_index, collection, out))
    parent, episodes = load_index(s1_index)
    if parent["version"] != 2:
        raise ValueError("DAgger requires the frozen Stage 1 v2 index")
    parent_sha = sha256(s1_index)
    contract_path = collection / "contract.json"
    contract = _json(contract_path)
    if contract.get("inference") != "exact" or contract.get("index_sha256") != parent_sha:
        raise ValueError("DAgger collection is missing its exact frozen training provenance")
    cap = contract["max_steps"]
    if type(cap) is not int or not 1 <= cap <= 500:
        raise ValueError("Invalid collection step cap")
    context = context_contract(serializer, parent["context"]["observation_tokens"])
    if context != parent["context"]:
        raise ValueError("DAgger serializer and frozen context differ")
    train, dev = set(parent["split"]["train"]), set(parent["split"]["dev"])
    proposed = [f"{dataset}:train:{uid}" for dataset, ids in contract["ids"].items() for uid in ids]
    if len(set(proposed)) != len(proposed) or set(proposed) - train or set(proposed) & dev:
        raise ValueError("Collection has duplicate or non-training source UIDs")

    ready, rejected = [], []
    for uid in proposed:
        ep = episodes[uid]
        directory = _contained(collection, Path(ep.dataset) / ep.episode_id)
        path = _contained(collection, directory.relative_to(collection) / "episode.json")
        if path.is_file():
            ready.append((path, ep))
        elif any((directory / kind).is_file() for kind in ("expert_failure.json", "rejected.json")):
            rejected.append(uid)
        else:
            raise ValueError(f"Collection is incomplete for {uid}")
    mix = {}
    if corrections is None:
        if count is None:
            count = len(ready)
        if count < 2 or count % 2:
            raise ValueError("An even online count of at least two is required for the 2:1 mix")
        selected = set(_sample(ready, count, seed, "online", lambda path: str(path.relative_to(collection))))
        online = [_audit_episode(collection, path, ep, serializer, context, cap)
                  for path, ep in ready if path in selected]
        replay = _sample([(uid, episodes[uid]) for uid in sorted(train)], count // 2,
                         seed, "s1-replay", lambda uid: uid)
    else:
        corrections = Path(corrections).resolve()
        if count is not None or contract.get("takeover_mode") != "paper":
            raise ValueError("Complementary indexing requires the complete paper collection")
        audited = _json(corrections)
        if (audited["collection_sha256"] != sha256(contract_path)
                or set(audited["episodes"]) != set(proposed) or audited["status"] != "go"):
            raise ValueError("Corrections must pass the audit and cover the frozen cohort")
        online = []
        if workers <= 1:
            for path, ep in ready:
                finding = audited["episodes"][ep.uid]
                if finding["keep"]:
                    online.append(_audit_episode(
                        collection, path, ep, serializer, context, cap,
                        stop_step=finding["stop_step"],
                        expected_episode_sha256=finding["raw_episode_sha256"],
                        expected_keep=True,
                    ))
                else:
                    raw_ep = path.read_bytes()
                    if hashlib.sha256(raw_ep).hexdigest() != finding["raw_episode_sha256"]:
                        raise ValueError(f"Raw paper episode differs from its audit: {ep.uid}")
                    if json.loads(raw_ep.decode("utf-8"))["raw_rollout_metrics"]["keep"] != finding["keep"]:
                        raise ValueError(f"Paper retention differs from raw rollout: {ep.uid}")
        else:
            prefixes = {
                ep.uid: serializer.encode_prefix(ep.instruction)["input_ids"].numel()
                for path, ep in ready if audited["episodes"][ep.uid]["keep"]
            }

            def _verify_one(item):
                path, ep = item
                finding = audited["episodes"][ep.uid]
                if finding["keep"]:
                    return _audit_episode(
                        collection, path, ep, serializer, context, cap,
                        stop_step=finding["stop_step"],
                        prefix=prefixes[ep.uid],
                        expected_episode_sha256=finding["raw_episode_sha256"],
                        expected_keep=True,
                    )
                raw_ep = path.read_bytes()
                if hashlib.sha256(raw_ep).hexdigest() != finding["raw_episode_sha256"]:
                    raise ValueError(f"Raw paper episode differs from its audit: {ep.uid}")
                if json.loads(raw_ep.decode("utf-8"))["raw_rollout_metrics"]["keep"] != finding["keep"]:
                    raise ValueError(f"Paper retention differs from raw rollout: {ep.uid}")
                return None

            done = 0
            total_ready = len(ready)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for row in pool.map(_verify_one, ready):
                    if row is not None:
                        online.append(row)
                    done += 1
                    if done % 2000 == 0 or done == total_ready:
                        print(f"  indexed {done}/{total_ready} (online_kept={len(online)})", flush=True)
        selected_uids = {row["source_uid"] for row in online}
        replay = [uid for uid in proposed if uid not in selected_uids]
        count = len(proposed)
        mix = dict(mix_policy=COMPLEMENTARY, corrections=str(corrections), corrections_sha256=sha256(corrections))
    rows = [{"sample_uid": uid, "source_uid": uid, "source": "s1"} for uid in replay]
    rows += [row | {"source": "s2"} for row in online]
    rows.sort(key=lambda row: _rank(seed, "mix-order", row["sample_uid"]))
    order = [row["sample_uid"] for row in rows]
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        staging = Path(tmp) / "index"
        staging.mkdir()
        (staging / "episodes.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
        atomic_json(staging / "mix_order.json", order)
        manifest = dict(version=VERSION, seed=seed, parent_index=str(s1_index), parent_index_sha256=parent_sha,
                        collection_root=str(collection), collection_sha256=sha256(contract_path),
                        weights_sha256=contract["weights_sha256"], calibration_sha256=contract["calibration_sha256"],
                        navigation_sha256=contract["navigation_sha256"], context=context,
                        max_steps=cap, dev=parent["split"]["dev"], episodes_sha256=sha256(staging / "episodes.jsonl"),
                        mix_sha256=sha256(staging / "mix_order.json"), **mix)
        atomic_json(staging / "manifest.json", manifest)
        audit = dict(requested=count, online_counts=dict(Counter(r["dataset"] for r in online)),
                     s1_counts=dict(Counter(episodes[uid].dataset for uid in replay)), rejected=rejected,
                     mix_order_sha256=canonical_sha256(order))
        atomic_json(staging / "audit.json", audit)
        if out.exists():
            if any(sha256(out / p.name) != sha256(p) for p in staging.iterdir()):
                raise ValueError(f"Existing DAgger index differs: {out}")
        else:
            staging.rename(out)
    return audit


def load_dagger_index(path, expected_parent=None):
    path = Path(path).resolve()
    directory = path if path.is_dir() else path.parent
    manifest_path = directory / "manifest.json"
    manifest = _json(manifest_path)
    if manifest["version"] != VERSION:
        raise ValueError("Unsupported DAgger index version")
    parent_path = Path(manifest["parent_index"]).resolve()
    if expected_parent is not None and parent_path != Path(expected_parent).resolve():
        raise ValueError("DAgger parent index differs from --index")
    collection = Path(manifest["collection_root"]).resolve()
    for file, key in ((parent_path, "parent_index_sha256"), (collection / "contract.json", "collection_sha256"),
                      (directory / "episodes.jsonl", "episodes_sha256"), (directory / "mix_order.json", "mix_sha256")):
        if sha256(file) != manifest[key]:
            raise ValueError(f"DAgger provenance digest differs: {file}")
    parent, episodes = load_index(parent_path)
    contract = _json(collection / "contract.json")
    if (parent["version"] != 2 or parent["context"] != manifest["context"] or parent["split"]["dev"] != manifest["dev"]
            or contract.get("inference") != "exact" or contract["index_sha256"] != manifest["parent_index_sha256"]
            or any(contract[key] != manifest[key] for key in ("weights_sha256", "calibration_sha256",
                                                              "navigation_sha256", "max_steps"))):
        raise ValueError("DAgger manifest differs from the source contracts")
    train = set(parent["split"]["train"])
    dev = set(parent["split"]["dev"])
    order = _json(directory / "mix_order.json")
    rows = [json.loads(line) for line in (directory / "episodes.jsonl").read_text().splitlines()]
    if order != [r["sample_uid"] for r in rows] or len(order) != len(set(order)):
        raise ValueError("Invalid DAgger mix order")
    counts = Counter(row["source"] for row in rows)
    policy = manifest.get("mix_policy", "2:1")
    corrected = {}
    if policy == COMPLEMENTARY:
        corrections = Path(manifest["corrections"])
        if sha256(corrections) != manifest["corrections_sha256"]:
            raise ValueError("Paper correction digest differs")
        audit = _json(corrections)
        corrected = audit["episodes"]
        expected = [f"{dataset}:train:{uid}" for dataset, ids in contract["ids"].items() for uid in ids]
        sources = [row["source_uid"] for row in rows]
        if (contract.get("takeover_mode") != "paper" or audit["status"] != "go"
                or audit["collection_sha256"] != manifest["collection_sha256"]
                or len(sources) != len(set(sources)) or set(sources) != set(expected) or set(corrected) != set(expected)
                or any(row["source"] != ("s2" if corrected[row["source_uid"]]["keep"] else "s1")
                       for row in rows)):
            raise ValueError("Complementary index differs from the frozen instruction cohort")
    elif policy != "2:1" or not counts["s1"] or counts["s2"] != 2 * counts["s1"] or counts.keys() != {"s1", "s2"}:
        raise ValueError("Invalid DAgger source proportions")
    for row in rows:
        uid = row["source_uid"]
        if uid not in train or uid in dev:
            raise ValueError(f"DAgger index includes non-training data: {uid}")
        if row["source"] == "s1":
            if uid != row["sample_uid"]:
                raise ValueError("Invalid S1 replay identifier")
            continue
        parent_ep = episodes[uid]
        for key in ("dataset", "episode_id", "scene", "instruction"):
            if row[key] != getattr(parent_ep, key):
                raise ValueError(f"DAgger row differs from its parent: {uid}")
        folder = _contained(collection, row["frame_dir"])
        if folder != _contained(collection, Path(parent_ep.dataset) / parent_ep.episode_id):
            raise ValueError(f"Unexpected DAgger frame directory: {folder}")
        if sha256(folder / "episode.json") != row["episode_digest"]:
            raise ValueError(f"DAgger episode digest changed: {uid}")
        if policy == COMPLEMENTARY:
            finding = corrected[uid]
            raw = _json(folder / "episode.json")
            stop = finding["stop_step"]
            if stop is not None and (type(stop) is not int or not 0 <= stop < len(raw["actions"])
                                     or raw["actions"][stop]["proposed_action"] != 0):
                raise ValueError(f"Invalid audited STOP: {uid}")
            prefix = raw["actions"] if stop is None else raw["actions"][:stop + 1]
            if (finding["raw_episode_sha256"] != row["episode_digest"]
                    or row["frame_sha256"] != raw["frame_sha256"][:len(prefix)]
                    or row["proposed_actions"] != [step["proposed_action"] for step in prefix]):
                raise ValueError(f"Paper row differs from its raw prefix: {uid}")
            for name in ("executed", "expert"):
                actions = [step[f"{name}_action"] for step in prefix]
                if stop is not None:
                    actions[-1] = 0
                if row[f"{name}_actions"] != actions:
                    raise ValueError(f"Paper actions differ from the audited prefix: {uid}")
        executed = tuple(row["executed_actions"])
        expert = tuple(row["expert_actions"])
        proposed = tuple(row["proposed_actions"])
        _validate_actions(executed, expert, proposed, row["termination"], manifest["max_steps"])
        if not (len(executed) == len(row["frame_sha256"]) == len(row["frames"])
                == len(row["interventions"]) == len(row["takeover_ids"])):
            raise ValueError(f"DAgger frame/action alignment differs: {uid}")
        if row["frames"] != [f"{i:04d}.png" for i in range(len(executed))]:
            raise ValueError(f"DAgger frame order differs: {uid}")
        reserved = row["logical_token_reservation"]
        if type(reserved) is not int or not 0 < reserved <= manifest["context"]["max_logical_context_tokens"]:
            raise ValueError(f"Invalid DAgger token reservation: {uid}")
        episode = DaggerEpisode(parent_ep.dataset, "train", parent_ep.episode_id, parent_ep.scene,
                                parent_ep.instruction, row["frame_dir"], tuple(row["frames"]), executed, reserved,
                                uid, str(collection), tuple(row["frame_sha256"]), expert, proposed,
                                tuple(row["interventions"]), tuple(row["takeover_ids"]), row["termination"],
                                row["episode_digest"])
        if episode.uid != row["sample_uid"]:
            raise ValueError(f"DAgger sample UID differs: {uid}")
        episodes[episode.uid] = episode
    return parent | dict(split=parent["split"] | {"train": order}, dagger=manifest), episodes
