"""Matched observation and retained-frame controls for frozen-policy fork rollouts."""

import numpy as np

from qwen_vl.eval.idea1 import forced_walk, reset_env, rgb_hash


def phase_counts(frames, prefix, outbound):
    return dict(prefix=sum(i < prefix for i in frames),
                outbound=sum(prefix <= i < prefix + outbound for i in frames),
                back=sum(i >= prefix + outbound for i in frames))


def audit_trace(env, episode, case, trace, model, natural):
    """Read the keyframe bank after promotion for both views, before committing any action."""
    uid = case["case_id"] + ":audit"
    n, m = len(trace["prefix"]), len(trace["outbound"])
    observation = reset_env(env, episode)
    model.reset(uid, case["instruction"])
    original = []
    for i, row in enumerate(trace["actions"]):
        if rgb_hash(observation) != row["observation"]["rgb_sha256"]:
            raise ValueError(f"Trace RGB mismatch at {i}")
        if i == n:
            model.snapshot(uid, "anchor")
            anchor = model.probe(uid, i, observation["rgb"])["retained_frames"]
        if natural and n <= i < n + m:
            original.append(observation["rgb"].copy())
        model.advance(uid, i, observation["rgb"], row["action"])
        observation = env.step(row["action"])
    offset = len(trace["actions"])
    if rgb_hash(observation) != trace["returned_sha256"]:
        raise ValueError("Return RGB mismatch")
    full = model.probe(uid, offset, observation["rgb"])["retained_frames"]
    model.restore(uid, offset, "anchor")
    rewind = model.probe(uid, offset, observation["rgb"])["retained_frames"]
    if rewind != anchor:
        raise ValueError("Rewound keyframe bank differs from the original at the anchor")
    report = dict(case_id=case["case_id"], scene=case["scene"], prefix=n, outbound=m,
                  back=len(trace["back"]), anchor=anchor, full=full, rewind=rewind,
                  full_counts={k: phase_counts(v, n, m) for k, v in full.items()})
    if natural:
        returned = []
        forced_walk(env, observation, trace["outbound"], lambda obs: returned.append(obs["rgb"].copy()))
        changes = [np.abs(a.astype(np.int16) - b) for a, b in zip(original, returned)]
        report["pixels"] = [dict(changed=int(np.any(d, axis=2).sum()), total=int(d.shape[0]*d.shape[1]),
                                 max_channel_delta=int(d.max()), mean_channel_delta=float(d.mean()))
                            for d in changes]
        report["views"] = {}
        # Cross the first frame and all subsequent frames on the SAME logged action prefix.
        step = offset
        for name, views in (("original", original), ("physical", returned),
                            ("physical_first", returned[:1] + original[1:]),
                            ("original_first", original[:1] + returned[1:])):
            model.restore(uid, step, "anchor")
            rows = []
            for rgb, action in zip(views, trace["outbound"]):
                probe = model.probe(uid, step, rgb, include_greedy=True)
                greedy = probe["greedy_action"]
                model.advance(uid, step, rgb, action)
                step += 1
                rows.append(dict(actual=action, greedy=greedy, probabilities=probe["probabilities"]))
            report["views"][name] = rows
        report["original_reproduced"] = all(row["actual"] == row["greedy"]
                                            for row in report["views"]["original"])
    return report


def check_physical_control(diagnostic, branch):
    """Compare free C decoding until its first departure from the logged failed actions."""
    checked = 0
    for i, row in enumerate(diagnostic["views"]["physical"]):
        if i >= len(branch["actions"]):
            raise ValueError("C ended before the teacher-forced prefix")
        greedy = branch["actions"][i]["prediction"]["habitat_action_id"]
        if row["greedy"] != greedy:
            raise ValueError(f"C and physical-view control disagree at offset {i}")
        checked += 1
        if greedy != row["actual"]:
            break
    return checked
