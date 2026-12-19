"""Exercise the collector's exact response and online rewind on real recordings."""

import argparse
import json
from pathlib import Path
import statistics

from common import MODEL, OUT, PILOT, ROOT
from phase1_inputs import save_json
from qwen_vl.eval.habitat_r2r import sha256


def fingerprints():
    files = ("src/qwen_vl/stage3/action_forward.py", "src/qwen_vl/stage3/session.py",
             "src/qwen_vl/stage3/server.py", "scripts/stage3_forkpo/phase1_collect.py")
    return {path: sha256(ROOT / path) for path in files}


def check_actions(paths, destination, policy):
    import numpy as np
    import torch

    from phase1_inputs import CONFIG
    from qwen_vl.runtime import load_checkpoint
    from qwen_vl.stage3.session import Stage3Session
    from qwen_vl.training.adapters import add_adapters, configure_native, restore_adapters, restore_native

    torch.set_num_threads(1)
    model, serializer = load_checkpoint(PILOT, MODEL)
    if policy is not None:
        weights = torch.load(policy, map_location="cpu", weights_only=True)
        adapters = add_adapters(model, CONFIG["lora_rank"], CONFIG["lora_alpha"])
        native = configure_native(model, "gdn")
        restore_adapters(adapters, weights["adapters"])
        restore_native(native, weights["native"])
        model.requires_grad_(False)
    tested = []
    for path in paths:
        record = json.loads(path.read_text())
        uid = record["row"]["uid"]
        oracle, fast = Stage3Session(model, serializer), Stage3Session(model, serializer)
        for session in (oracle, fast):
            session.reset(uid, record["row"]["instruction"].strip(), record["main_seed"])
        actions = record["main"]["actions"]
        positions = set(range(min(10, len(actions)))) | set(range(16, len(actions), 37)) | {len(actions) - 1}
        with (path.parent / "main.npy").open("rb") as stream:
            for step, old in enumerate(actions):
                rgb = np.load(stream, allow_pickle=False)
                if step not in positions:
                    oracle.action(uid, step, rgb, action=old["action"], replay_tokens=old["tokens"])
                    continue
                oracle.save_anchor(uid)
                def options(action, *, sample):
                    return dict(action=action, sample=sample, score=sample, cap=step == 499, policy_trace=True)

                for sampled, action in ((True, old["action"]), (False, old["action"])):
                    oracle.rewind(uid)
                    fast.anchors["check"] = oracle.anchors["default"]
                    fast.rewind(uid, name="check")
                    result = oracle.action(uid, step, rgb, **options(action, sample=sampled))
                    actual = fast.action(uid, step, rgb, batched=True, **options(action, sample=sampled))
                    raw = result.get("log_probs", {})
                    error = max((abs(v - actual["log_probs"][k]) for k, v in raw.items()), default=0.)
                    equal = oracle.state_digest(uid) == fast.state_digest(uid)
                    row = dict(uid=uid, rollout=record["rollout_id"], step=step, action=action,
                               scored=sampled, max_log_error=error, state_equal=equal,
                               tokens_equal=result["tokens"] == actual["tokens"],
                               ranked_equal=result.get("ranked") == actual.get("ranked"),
                               oracle_seconds=result["seconds"], batched_seconds=actual["seconds"])
                    tested.append(row)
                    print(row, flush=True)
                # The oracle keeps the executed, recorded prefix for later probes.
    scored = [row for row in tested if row["scored"]]
    result = dict(passed=bool(scored) and all(row["max_log_error"] < 1e-3 and row["state_equal"]
                  and row["ranked_equal"] and row["tokens_equal"] for row in tested), records=tested,
                  max_log_error=max(row["max_log_error"] for row in scored),
                  median_scored_seconds={key: statistics.median(row[key] for row in scored)
                                         for key in ("oracle_seconds", "batched_seconds")},
                  weights_sha256=sha256(policy if policy else PILOT / "model.safetensors"),
                  fingerprints=fingerprints())
    save_json(destination, result)
    if not result["passed"]:
        raise RuntimeError(f"Action equivalence failed. See {destination}")


def check_anchors(paths, destination):
    from phase1_collect import collect
    from rollout import make_model
    from qwen_vl.stage3.habitat import environment

    evidence = []
    model = make_model()
    try:
        for path in paths:
            archived = json.loads(path.read_text())
            row, rollout = archived["row"], archived["rollout_id"]
            location = destination.parent / "anchor_cases" / f"{row['dataset']}_{row['episode_id']}_{rollout}"
            with environment(ROOT, row["dataset"], [row["episode_id"]]) as (env, episodes):
                result = collect(env, episodes[row["episode_id"]], model, row, rollout, "E", "phase1a:0",
                                 location, audit=True)
            branch = result["branch"]
            if (result["trigger"] != archived["trigger"] or branch is None
                    or [a["tokens"] for a in result["main"]["actions"]]
                    != [a["tokens"] for a in archived["main"]["actions"]]):
                raise RuntimeError(f"Online replay changed the archived actions or DTG trigger: {path}")
            evidence.append(dict(uid=row["uid"], rollout=rollout, **branch["anchor_equivalence"]))
    finally:
        model.close()
    passed = {row["step"] == 0 for row in evidence} == {True, False}
    save_json(destination, dict(passed=passed, records=evidence, fingerprints=fingerprints()))
    if not passed:
        raise RuntimeError("Anchor check requires both step 0 and a later DTG minimum")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("actions", "anchors"))
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--policy", type=Path)
    args = parser.parse_args()
    if args.mode == "actions":
        check_actions(args.paths, args.out, args.policy)
    else:
        check_anchors(args.paths, args.out)
