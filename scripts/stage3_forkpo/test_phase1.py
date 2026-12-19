"""ForkPO credit and protocol regressions."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from common import INDEX, rank
from phase1_collect import alternative, choose_branch, collection_tasks
from phase1_inputs import PHASE, build_manifests, gate1_checks, save_json
from phase1_run import completed, execute
from phase1_train import atomic_torch, lr_for, restore
from qwen_vl.contracts import HABITAT_IDS
from qwen_vl.eval.habitat_r2r import sha256
from qwen_vl.stage3.policy_loss import credit, global_advantages, trajectory_loss
from qwen_vl.stage3.policy_forward import batched_token_logs, candidates, retained_frames, rollout_windows
from qwen_vl.training.forward import Group, Sequence


def action(step, source, *, version="E:2"):
    sampled = 1 if source == "policy" else None
    return dict(step=step, policy_version=version, action_source=source,
                sampled_action=sampled, executed_action=0 if source == "forced_stop" else 1,
                behavior_log_prob=-1.4 if sampled else None, forced_stop=source == "forced_stop")


def test_main_and_branch_global_advantages():
    returns = [[0., 0., 0., 0.], [1., 1., 1., 1.], [1., 0., 1., 0.], [.4, .5, .6, .7]]
    advantages, std, denominator = global_advantages(returns)
    assert advantages[:2] == [(0.,) * 4, (0.,) * 4]
    assert advantages[2] == pytest.approx((1., -1., 1., -1.), abs=3e-6)
    assert denominator == pytest.approx(torch.tensor(returns, dtype=torch.float64).std(correction=0).item())
    _, zero, floor = global_advantages([[0.] * 4] * 4)
    assert zero == 0
    assert floor == .1
    assert (1. - 0.) / floor == 10.
    assert std == denominator


@pytest.mark.parametrize("delta", [-.6, 0., .6])
def test_branch_masks_and_four_way_gradient(delta):
    rows = [action(0, "policy"), action(1, "replacement"), action(2, "policy"),
            action(3, "expert"), action(4, "forced_stop")]
    weights = credit(rows, "E:2", delta, branch_start=1)
    assert weights.sampled == (False, False, True, False, False)
    assert weights.branch == (0., 0., delta, 0., 0.)
    assert weights.expert == (0., 0., 0., max(0., delta), 0.)
    scores = torch.tensor([[.1, -.3, .2, 1.]] * 5, requires_grad=True)
    logp = scores.log_softmax(-1)
    ref_scores = torch.zeros_like(scores, requires_grad=True)
    loss, metrics = trajectory_loss(logp, ref_scores.log_softmax(-1), weights, 17, beta=.01)
    loss.backward()
    assert ref_scores.grad is None
    assert metrics["ratio_error"].numel() == metrics["kl"].numel() == 1
    assert scores.grad[2].count_nonzero() == 4
    assert torch.count_nonzero(scores.grad[[0, 1, 4]]) == 0
    assert bool(scores.grad[3].count_nonzero()) == (delta > 0.)


def test_b_first_action_and_stale_version():
    rows = [action(0, "policy"), action(1, "policy"), action(2, "policy")]
    weights = credit(rows, "E:2", -1., branch_start=1)
    assert weights.sampled == (False, True, True)
    assert weights.branch == (0., -1., -1.)
    with pytest.raises(ValueError, match="Stale policy"):
        credit(rows, "E:3", 1.)


def test_global_accumulation_matches_combined_grpo():
    raw = torch.randn(5, 4, generator=torch.Generator().manual_seed(429), dtype=torch.float64,
                      requires_grad=True)
    ref = torch.zeros_like(raw).log_softmax(-1)
    weights = (credit([action(i, "policy") for i in range(2)], "E:2", -1.),
               credit([action(i, "policy") for i in range(3)], "E:2", 2.))
    logp = raw.log_softmax(-1)
    split = sum(trajectory_loss(p, r, w, 5)[0] for p, r, w in zip(logp.split((2, 3)), ref.split((2, 3)), weights))
    chosen = HABITAT_IDS.index(1)
    main = (logp[:2, chosen].sum() - 2 * logp[2:, chosen].sum()) / 5
    direct = main + .01 * (logp.exp() * (logp - ref)).sum() / 5
    assert torch.allclose(split, direct)
    grad_split, = torch.autograd.grad(split, raw, retain_graph=True)
    grad_direct, = torch.autograd.grad(direct, raw)
    torch.testing.assert_close(grad_split, grad_direct)


def test_dispatch_and_alternatives():
    for arm, source in (("B", "resampled"), ("C", "expert"), ("D", "dtg_top2"), ("E", "expert")):
        assert choose_branch(arm, 8, True) == (8, source)
        assert choose_branch(arm, 8, False) == (8, source)
        assert choose_branch(arm, 8, True, branch_only_on_failure=True) is None
        assert choose_branch(arm, 8, False, branch_only_on_failure=True) == (8, source)
        assert choose_branch(arm, None, True) is None
        assert choose_branch(arm, None, False) == ((0, "step0") if arm in ("D", "E") else None)
        assert choose_branch(arm, None, False, branch_only_on_failure=True) == ((0, "step0") if arm in ("D", "E") else None)
    assert choose_branch("A", 8, False) is None
    assert alternative(dict(ranked=[0, 1, 2, 3], sampled_action=0)) == 1
    assert alternative(dict(ranked=[0, 1, 2, 3], sampled_action=1)) == 2


def test_per_trajectory_branch_length_floor_defuses_short_expert_stop():
    scores = torch.tensor([[.1, -.3, .2, 1.], [.2, .1, -.1, .5]], dtype=torch.float64, requires_grad=True)
    logp = scores.log_softmax(-1)
    ref = torch.zeros_like(scores).log_softmax(-1)
    short_branch = credit([action(0, "policy"), action(1, "expert")], "E:2", 2.0, branch_start=1)
    unfloored, m_un = trajectory_loss(logp, ref, short_branch, 16, beta=.04,
                                      normalization="per_trajectory", branch_length_floor=1.)
    floored, m_fl = trajectory_loss(logp, ref, short_branch, 16, beta=.04,
                                    normalization="per_trajectory", branch_length_floor=100.)
    assert torch.allclose(floored, unfloored / 100.)
    assert torch.allclose(m_fl["expert"], m_un["expert"] / 100.)
    # When active branch length exceeds floor, denominator equals active length (no length bias).
    long_scores = torch.zeros((6, 4), dtype=torch.float64)
    long_branch = credit([action(0, "policy"), *[action(i, "policy") for i in range(1, 6)]], "E:2", 2.0, branch_start=1)
    long_loss, _ = trajectory_loss(long_scores.log_softmax(-1), long_scores.log_softmax(-1), long_branch, 16,
                                   beta=.04, normalization="per_trajectory", branch_length_floor=3.)
    long_unfloored, _ = trajectory_loss(long_scores.log_softmax(-1), long_scores.log_softmax(-1), long_branch, 16,
                                        beta=.04, normalization="per_trajectory", branch_length_floor=1.)
    assert torch.allclose(long_loss, long_unfloored)


def test_manifests_and_independent_rng():
    manifests = build_manifests(json.loads(INDEX.read_text()), sha256(INDEX))
    for size, manifest in manifests.items():
        target = Path(PHASE) / f"manifest_{size}.json"
        assert manifest == json.loads(target.read_text())
        seeds = set()
        for offset in range(0, size, 4):
            rows = manifest["rows"][offset:offset + 4]
            assert [r["dataset"] for r in rows] == ["r2r", "r2r", "rxr", "rxr"]
            for row in rows:
                for rollout, main_seed in enumerate(row["main_seeds"]):
                    branch_seed = rank(row["batch_id"], row["uid"], rollout, "branch", 0)
                    assert main_seed == rank(row["batch_id"], row["uid"], rollout, "main", 0)
                    assert main_seed != branch_seed
                    assert main_seed not in seeds and branch_seed not in seeds
                    seeds.update((main_seed, branch_seed))


def test_candidate_mapping_scores_eos_and_shares_token_prefixes():
    serializer = SimpleNamespace(action_ids=[[4, 5, 3], [6, 7, 3], [6, 8, 3], [9, 3]], eos=3,
                                 separator=[10])
    model = SimpleNamespace(embed=torch.nn.Embedding(32, 8))
    tokens = torch.tensor([[12, 13, 14, 15, 6, 8, 3, 10]])
    main = Sequence(model.embed(tokens), torch.arange(8).repeat(4, 1, 1),
                    (Group(1, 2, 4, 8, 3),), torch.tensor([3, 4, 5]), torch.tensor([6, 8, 3]))
    layout = candidates(model, serializer, main, [3])
    for code, indices in zip(serializer.action_ids, layout.score_indices[0], strict=True):
        valid = indices[indices >= 0]
        assert layout.targets[valid].tolist() == code
        assert layout.predictors[valid][0].item() == 3
    left, right = layout.score_indices[0, 1:3, 1]
    assert layout.predictors[left] == layout.predictors[right] == 4
    assert layout.predictors[layout.score_indices[0, 2, 2]].item() == 5


def test_linear_warmup_constant_rate():
    assert [lr_for(step, 64) for step in range(5)] == [.25, .5, .75, 1., 1.]
    assert lr_for(63, 64) == 1.
    assert all(lr_for(step, 8) == 1. for step in range(8))


def test_recorded_windows_keep_recent_groups_and_reject_eviction_reversal():
    groups = tuple(Group(8 + i * 310, 10 + i * 310, 312 + i * 310, 318 + i * 310, 5)
                   for i in range(6))
    spec = SimpleNamespace(frame_budget=2, recent_groups=2)
    old = [[], [], [0], [0, 1], [1, 2], [1, 3]]
    windows = rollout_windows(groups, spec, old)
    assert retained_frames(windows, spec.recent_groups) == old
    assert windows[1].frames == (0,)
    assert windows[6].key_ranges == ((0, 8), (320, 620), (940, 1240), (1248, 1868))
    with pytest.raises(ValueError, match="Invalid recorded frame admissions at decision 5"):
        rollout_windows(groups, spec, [*old[:-1], [0, 3]])


def test_batched_lm_head_shares_denominator_with_gradients():
    torch.manual_seed(429)
    head = torch.nn.Linear(7, 17, bias=False)
    model = SimpleNamespace(backbone=SimpleNamespace(
        lm_head=head, model=SimpleNamespace(language_model=SimpleNamespace(norm=torch.nn.Identity()))))
    hidden = torch.randn(4, 7, requires_grad=True)
    predictors = torch.tensor([2, 0, 2, 1, 0, 2])
    targets = torch.tensor([1, 2, 3, 4, 5, 6])
    layout = SimpleNamespace(predictors=predictors, targets=targets)
    packed = batched_token_logs(model, hidden, layout, logit_block=2, checkpointed=True)
    expected = head(hidden[predictors]).log_softmax(-1)[torch.arange(len(targets)), targets]
    torch.testing.assert_close(packed, expected)
    actual_grad = torch.autograd.grad(packed.sum(), (hidden, head.weight))
    expected_grad = torch.autograd.grad(expected.sum(), (hidden, head.weight))
    torch.testing.assert_close(actual_grad, expected_grad)


def test_throughput_review_hold_prevents_startup(tmp_path, monkeypatch):
    save_json(tmp_path / "status.json", dict(status="pause", reason="user_requested_throughput_revision"))
    def unexpected_prepare(*args):
        pytest.fail("Paused pipeline attempted to initialize training")
    monkeypatch.setattr("phase1_run.prepare", unexpected_prepare)
    execute(tmp_path)


def test_collection_tasks_split_each_instruction_across_devices():
    rows = [dict(dataset=name) for name in ("r2r", "r2r", "rxr", "rxr")]
    tasks = collection_tasks(rows)
    assert len(tasks) == len({(row, rollout) for _, row, rollout in tasks}) == 16
    assert all(rows[row]["dataset"] == "rxr" for _, row, _ in tasks[:8])
    for gpu in (0, 1):
        assert [sum(device == gpu and row == i for device, row, _ in tasks) for i in range(4)] == [2] * 4


def test_revised_gate1_thresholds_and_gradient_are_independent():
    group = dict(cosine=.999, relative_l2=.02, missing_gradient_disagreements=[])
    evidence = dict(passed=True, gradient=dict(lora=dict(group), gdn=dict(group)))
    stats = dict(count=100, four_action_kl_mean=.0019, ratio_error=dict(p50=.0009),
                 ratio_mae=.029, top1_matches=98, retained_frame_mismatch_steps=0)
    assert gate1_checks(stats, evidence)["passed"]
    for value in (dict(four_action_kl_mean=.002), dict(ratio_error=dict(p50=.001)),
                  dict(ratio_mae=.03), dict(top1_matches=97), dict(retained_frame_mismatch_steps=1),
                  dict(count=0, ratio_mae=None, ratio_error=None, four_action_kl_mean=None)):
        assert not gate1_checks(stats | value, evidence)["passed"]
    evidence["gradient"]["gdn"]["relative_l2"] = .0201
    assert not gate1_checks(stats, evidence)["passed"]


def test_atomic_commit_rejects_partial_and_foreign_snapshots(tmp_path):
    resume = tmp_path / "resume"
    resume.mkdir()
    holding = resume / ".commit-incomplete"
    holding.mkdir()
    assert completed(tmp_path) == 0
    atomic_torch(holding / "policy.pt", {"version": "E:1"})
    atomic_torch(holding / "training.pt", dict(contract={"arm": "E"}, step=1, cursor=4))
    save_json(holding / "metrics.json", dict(step=1))
    commitment = resume / "step_000001"
    holding.rename(commitment)
    assert completed(tmp_path) == 1
    with pytest.raises(RuntimeError, match="Resume contract"):
        restore(commitment / "training.pt", {"arm": "C"}, 1, None, None, None)
    with pytest.raises(RuntimeError, match="Resume contract"):
        restore(commitment / "training.pt", {"arm": "E"}, 2, None, None, None)
    (resume / "step_000002").mkdir()
    with pytest.raises(ValueError, match="Incomplete committed snapshot"):
        completed(tmp_path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
def test_native_recurrent_adjoint_matches_autograd():
    from qwen_vl.stage3.recurrent_adjoint import recurrent_adjoint

    generator = torch.Generator(device="cuda").manual_seed(429)
    shape = (1, 1, 8, 128)
    q, k, v = [torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator).requires_grad_()
               for _ in range(3)]
    decay = -torch.rand(shape[:3], device="cuda", generator=generator).requires_grad_()
    beta = torch.rand(shape[:3], device="cuda", dtype=torch.bfloat16, generator=generator).requires_grad_()
    state = torch.randn((1, 8, 128, 128), device="cuda", generator=generator).requires_grad_()
    q1, k1, v1 = (tensor[:, 0].float() for tensor in (q, k, v))
    q1 = q1 * torch.rsqrt(q1.square().sum(-1, keepdim=True) + 1e-6) * (128 ** -.5)
    k1 = k1 * torch.rsqrt(k1.square().sum(-1, keepdim=True) + 1e-6)
    decayed = state * decay[:, 0, :, None, None].exp()
    update = beta[:, 0, :, None] * (v1 - (decayed * k1[..., None]).sum(-2))
    after = decayed + k1[..., None] * update[..., None, :]
    out = (after * q1[..., None]).sum(-2)[:, None].to(q.dtype)
    dy = torch.randn(v.shape, device="cuda", dtype=v.dtype, generator=generator)
    dh = torch.randn(state.shape, device="cuda", generator=generator)
    inputs = (q, k, v, decay, beta, state)
    reference = torch.autograd.grad((out, after), inputs, (dy, dh))
    result = recurrent_adjoint(*inputs, dy, dh)
    for actual, expected in zip(result, reference, strict=True):
        bfloat = actual.dtype == torch.bfloat16
        torch.testing.assert_close(actual, expected, rtol=.016 if bfloat else 2e-5,
                                   atol=.001 if bfloat else 3e-5)
