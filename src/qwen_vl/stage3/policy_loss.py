"""Global on-policy credit assignment for the five ForkPO arms."""

from dataclasses import dataclass
import math
from statistics import fmean, pstdev

import torch

from qwen_vl.contracts import HABITAT_IDS


@dataclass(frozen=True)
class Credit:
    chosen: tuple
    sampled: tuple
    main: tuple
    branch: tuple
    expert: tuple
    old: tuple


def global_advantages(returns, epsilon=1e-6, floor=.1):
    if len(returns) != 4 or any(len(group) != 4 for group in returns):
        raise ValueError("Expected four instruction groups of four main returns")
    if not all(math.isfinite(value) for group in returns for value in group):
        raise ValueError("Nonfinite main return")
    std = pstdev([value for group in returns for value in group])
    advantages = []
    for group in returns:
        center = fmean(group)
        scale = pstdev(group)
        advantages.append(tuple((value - center) / (scale + epsilon) if scale else 0. for value in group))
    return advantages, std, max(floor, std)


def credit(actions, version, advantage, *, branch_start=None):
    if not math.isfinite(advantage):
        raise ValueError("Nonfinite trajectory advantage")
    chosen, sampled, primary, suffix, expert, old = [], [], [], [], [], []
    for i, action in enumerate(actions):
        if action["policy_version"] != version or action["step"] != i:
            raise ValueError(f"Stale policy or physical step mismatch at {i}")
        source = action["action_source"]
        if source not in ("policy", "expert", "replacement", "forced_stop"):
            raise ValueError(f"Invalid action source {source}")
        if action["forced_stop"] != (source == "forced_stop"):
            raise ValueError("Forced STOP source was overwritten")
        active = branch_start is None or i >= branch_start
        use_policy = active and source == "policy"
        if source == "policy":
            if action["sampled_action"] != action["executed_action"] or action["behavior_log_prob"] is None:
                raise ValueError(f"Missing behavior probability at {i}")
        elif action["behavior_log_prob"] is not None:
            raise ValueError(f"Unexpected behavior probability at {i}")
        if branch_start is None and source in ("expert", "replacement"):
            raise ValueError("Main trajectory contains an intervened action")
        chosen.append(HABITAT_IDS.index(action["executed_action"]))
        sampled.append(use_policy)
        primary.append(advantage if use_policy and branch_start is None else 0.)
        suffix.append(advantage if use_policy and branch_start is not None else 0.)
        expert.append(max(0., advantage) if active and source == "expert" else 0.)
        old.append(action["behavior_log_prob"] if use_policy else 0.)
    return Credit(tuple(chosen), tuple(sampled), tuple(primary), tuple(suffix), tuple(expert), tuple(old))


def trajectory_loss(logp, ref_logp, weights, denominator, beta=.01, *,
                    normalization="global_decisions", branch_length_floor=1.):
    if denominator < 1:
        raise ValueError("Global batch has no sampled main decisions")
    if logp.shape != ref_logp.shape or logp.shape != (len(weights.chosen), len(HABITAT_IDS)):
        raise ValueError("Action distributions and credit do not align")
    if normalization not in ("global_decisions", "per_trajectory"):
        raise ValueError(f"Unsupported loss normalization: {normalization}")
    if branch_length_floor < 1.:
        raise ValueError(f"Invalid branch_length_floor: {branch_length_floor}")

    def tensor(items, dtype=None):
        return torch.as_tensor(items, dtype=dtype, device=logp.device)

    selected = logp.gather(1, tensor(weights.chosen)[:, None]).squeeze(1)
    sampled = tensor(weights.sampled, torch.bool)
    ref = ref_logp.detach()
    main_w = tensor(weights.main)
    branch_w = tensor(weights.branch)
    expert_w = tensor(weights.expert)
    kl = (logp.exp() * (logp - ref)).sum(-1)[sampled]
    ratio = (selected.detach()[sampled] - tensor(weights.old)[sampled]).expm1().abs()

    if normalization == "global_decisions":
        main_loss = -(selected * main_w).sum()
        branch_loss = -(selected * branch_w).sum()
        expert_loss = -(selected * expert_w).sum()
        kl_term = kl.sum()
    else:
        # Standard GRPO per-trajectory normalization on main rollouts; optional length floor
        # on branches/expert segments prevents 1-step expert STOP branches from exploding by 100x.
        main_count = sampled.sum().clamp_min(1)
        branch_active = ((branch_w != 0) | (expert_w != 0)).sum().to(logp.dtype).clamp_min(float(branch_length_floor))
        main_loss = -(selected * main_w).sum() / main_count
        branch_loss = -(selected * branch_w).sum() / branch_active
        expert_loss = -(selected * expert_w).sum() / branch_active
        kl_term = kl.mean() if kl.numel() else selected.new_zeros(())

    return (main_loss + branch_loss + expert_loss + beta * kl_term) / denominator, dict(
        main=main_loss.detach() / denominator, branch=branch_loss.detach() / denominator,
        expert=expert_loss.detach() / denominator, kl=kl.detach(), ratio_error=ratio,
    )
