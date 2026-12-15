#!/usr/bin/env python3
"""Replay test100 action prefixes through exact and fast, then branch in Habitat."""

import argparse
from contextlib import contextmanager, redirect_stdout
import fcntl
import hashlib
import json
import mmap
import os
from pathlib import Path
import selectors
import subprocess
import sys
import tempfile

import stage0 as stage
from evaluate import CONFIGS, DATASETS, child_env, default_python, plan_groups
from qwen_vl.contracts import HABITAT_IDS
from stage0_report import success


def freeze_cohort():
    cohort = {}
    for dataset in DATASETS:
        paired = []
        for mode in ('exact', 'fast_v2'):
            path = stage.JOINT / f'habitat_test100_{mode}' / dataset / 'merged/episodes.jsonl'
            paired.append({r['episode_id']: r for r in stage.journal(path)})
        exact, fast = paired
        if exact.keys() != fast.keys() or len(exact) != 100:
            raise ValueError(f'Test100 pairing failed for {dataset}')
        flips = [i for i in exact if success(exact[i]) != success(fast[i])]
        ties = [i for i in exact if i not in flips]
        cases = []
        for i in sorted(flips, key=lambda i: stage.score_key(dataset, 'flip', i)):
            def match(j):
                return (exact[i]['scene_id'] != exact[j]['scene_id'],
                        success(exact[i]) != success(exact[j]),
                        abs(len(exact[i]['actions']) - len(exact[j]['actions'])),
                        stage.score_key(dataset, 'tie', j))
            j = min(ties, key=match)
            ties.remove(j)
            for kind, uid in [('flip', i), ('tie', j)]:
                a, b = exact[uid], fast[uid]
                cases.append(dict(episode_id=uid, scene=a['scene_id'], kind=kind, matched_flip=i,
                                  historical_success={'exact': success(a), 'fast': success(b)},
                                  exact_executed=[act['executed'] for act in a['actions']]))
        cohort[dataset] = cases
    stage.freeze(stage.OUT / 'replay_cohort.json', cohort)
    return cohort


@contextmanager
def habitat_env(dataset, config_name, ids, split):
    import habitat
    from habitat.config.default import get_config
    from habitat.datasets import make_dataset

    if dataset == 'rxr':
        sys.path.insert(0, str(stage.ROOT / 'third_party'))
        from habitat_extensions import measures, task  # noqa: F401

    spec = DATASETS[dataset]
    config = get_config(str(CONFIGS / config_name))
    with habitat.config.read_write(config):
        config.habitat.dataset.split = split
        config.habitat.dataset.scenes_dir = str((stage.DATA / 'scene_datasets').resolve())
        config.habitat.dataset.data_path = str(stage.DATA / spec['data'])
        config.habitat.seed = 42
        config.habitat.environment.iterator_options.shuffle = False
        config.habitat.simulator.habitat_sim_v0.gpu_device_id = -1
        if dataset == 'rxr':
            config.habitat.task.measurements.ndtw.gt_path = str(stage.DATA / spec['gt'])
    dataset_obj = make_dataset(config.habitat.dataset.type, config=config.habitat.dataset)
    selected = [ep for ep in dataset_obj.episodes if str(ep.episode_id) in ids]
    dataset_obj.episodes = selected
    if {str(ep.episode_id) for ep in selected} != set(ids):
        raise ValueError('Episode missing from the Habitat dataset')
    with habitat.Env(config=config, dataset=dataset_obj) as env:
        yield env, {str(ep.episode_id): ep for ep in selected}, config.habitat.simulator


def active_navmeshes():
    """Hash each loaded or rebuilt mesh using Habitat's own serialization."""
    manifest = stage.load(stage.OUT / 'panel.json')
    meshes = {}
    for dataset, panel in manifest['datasets'].items():
        by_scene = {ep['scene']: ep['episode_id'] for ep in panel['episodes']}
        with habitat_env(dataset, panel['habitat_config'], by_scene.values(), 'train') as (env, episodes, sim):
            geometry = dict(height=sim.agents.main_agent.height, radius=sim.agents.main_agent.radius,
                            allow_sliding=sim.habitat_sim_v0.allow_sliding)
            meshes[dataset] = {}
            for scene, uid in sorted(by_scene.items()):
                env.current_episode = episodes[uid]
                env.reset()
                with tempfile.TemporaryDirectory() as path:
                    artifact = Path(path) / 'active.navmesh'
                    env.sim.pathfinder.save_nav_mesh(str(artifact))
                    meshes[dataset][scene] = dict(sha256=stage.sha256(artifact), agent=geometry)
    stage.freeze(stage.OUT / 'active_panel_navmeshes.json', meshes)


@contextmanager
def probe_process(python, gpu):
    from qwen_vl.stream.transport import RGB_BYTES

    with tempfile.TemporaryFile(dir='/dev/shm') as frame, selectors.DefaultSelector() as ready:
        frame.truncate(RGB_BYTES)
        with mmap.mmap(frame.fileno(), RGB_BYTES) as rgb:
            command = [python, '-u', str(Path(__file__).resolve()), 'worker', '--rgb-fd', str(frame.fileno())]
            process = subprocess.Popen(command, env=child_env(gpu, 2), text=True,
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       pass_fds=(frame.fileno(),))
            ready.register(process.stdout, selectors.EVENT_READ)

            def read():
                if not ready.select(600):
                    raise TimeoutError('Stage 0 model request timed out')
                line = process.stdout.readline()
                if not line:
                    raise RuntimeError(f'Stage 0 model process exited ({process.poll()})')
                response = json.loads(line)
                if 'error' in response:
                    raise RuntimeError(response['error'])
                return response

            def call(operation, image=None, **kwargs):
                if image is not None:
                    rgb[:] = image.tobytes()
                process.stdin.write(json.dumps(dict(operation=operation, **kwargs)) + '\n')
                process.stdin.flush()
                return read()

            try:
                read()
                yield call
            finally:
                process.stdin.close()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                process.stdout.close()


def worker(fd):
    extension = Path(sys.prefix) / 'opt/causal-conv1d'
    if extension.is_dir():
        sys.path.insert(0, str(extension))
    import numpy as np
    import torch
    from qwen_vl.runtime import load_checkpoint
    from qwen_vl.stream.session import StreamSession
    from qwen_vl.stream.transport import RGB_BYTES, SHAPE
    from transformers.models.qwen3_5 import modeling_qwen3_5

    with redirect_stdout(sys.stderr):
        model, serializer = load_checkpoint(stage.WEIGHTS[3592], stage.ROOT / 'checkpoints/Qwen3.5-4B')
        if modeling_qwen3_5.causal_conv1d_fn is None:
            raise RuntimeError('Stage 0 requires the fast_v2 causal-conv1d backend')
        sessions = {name: StreamSession(model, serializer, fast=name == 'fast') for name in ('exact', 'fast')}
        mixers = [layer.linear_attn for layer in model.backbone.model.language_model.layers
                  if hasattr(layer, 'linear_attn')]
        fused_backends = [(mixer.causal_conv1d_fn, mixer.causal_conv1d_update) for mixer in mixers]
        exact_backend = (None, modeling_qwen3_5.torch_causal_conv1d_update)

    def select_backend(session):
        # The exact evaluator's worker starts without the optional causal-conv1d extension.
        for mixer, fused_backend in zip(mixers, fused_backends):
            mixer.causal_conv1d_fn, mixer.causal_conv1d_update = (
                fused_backend if session.fast else exact_backend)

    def diagnostic(session, rgb):
        select_backend(session)
        committed = session._state()
        session._load_state(committed.clone())
        try:
            hidden = session._read_observation(rgb, None)
            logits = model.backbone.lm_head(hidden[0, -1]).float()
            banks = {k: bank.frame_sources.tolist() for k, bank in session.memory.running.items()}
            state = {i: layer.recurrent_states.clone() for i, layer in enumerate(session.cache.layers)
                     if getattr(layer, 'is_recurrent_states_initialized', False)}
            decode = session._decode_fast if session.fast else session._decode_action
            try:
                cls, tokens, _ = decode(hidden)
                action = dict(action=HABITAT_IDS[cls], tokens=tokens)
            except ValueError as exc:
                action = dict(action=None, error=str(exc))
            return logits, banks, state, action
        finally:
            session._load_state(committed)

    def delta(left, right):
        diff = (right - left).abs()
        return dict(max_abs=float(diff.max()), rms=float(diff.square().mean().sqrt()),
                    relative_l2=float(diff.norm() / left.norm().clamp_min(1e-12)))

    def compare(rgb, step, forced_action, stop_on_difference):
        a, b = [diagnostic(session, rgb) for session in sessions.values()]
        layer_diffs = {i: delta(a[2][i], b[2][i]) for i in a[2]}
        logits = dict(delta(a[0], b[0]), first_token=[a[0].argmax().item(), b[0].argmax().item()])
        for name, observed in zip(sessions, [a, b]):
            values, tokens = observed[0].topk(5)
            logits[name] = dict(top_ids=tokens.tolist(), top_logits=values.tolist())
        actions = {name: observed[3] for name, observed in zip(sessions, [a, b])}
        different = a[3]['action'] != b[3]['action']
        if not (different and stop_on_difference):
            for session in sessions.values():
                select_backend(session)
                session.advance(session.episode_uid, step, rgb, forced_action)
        return dict(step=step, logits=logits, gdn=layer_diffs, frames=dict(exact=a[1], fast=b[1]),
                    greedy=actions, action_differs=different)

    def dispatch(request, rgb):
        operation = request['operation']
        if operation == 'reset':
            for session in sessions.values():
                select_backend(session)
                session.reset(request['uid'], request['instruction'])
            return {}
        if operation == 'compare':
            return compare(rgb, request['step'], request['forced_action'], request['stop_on_difference'])
        if operation == 'observe':
            session = sessions[request['mode']]
            select_backend(session)
            return session.observe(session.episode_uid, request['step'], rgb)
        raise ValueError(f'Unknown operation {operation}')

    with mmap.mmap(fd, RGB_BYTES, access=mmap.ACCESS_READ) as frame, torch.inference_mode():
        rgb = np.ndarray(SHAPE, dtype=np.uint8, buffer=frame)
        print('{}', flush=True)
        for line in sys.stdin:
            try:
                with redirect_stdout(sys.stderr):
                    response = dispatch(json.loads(line), rgb)
            except Exception as exc:
                response = dict(error=f'{type(exc).__name__}: {exc}')
            print(json.dumps(response, allow_nan=False), flush=True)
        del rgb


def reset(env, episode):
    env.current_episode = episode
    return env.reset()


def scan(env, observation, history, probe):
    trace = []
    for step, action in enumerate(history):
        rgb = observation['rgb']
        item = probe('compare', rgb, step=step, forced_action=action, stop_on_difference=True)
        item['rgb_sha256'] = hashlib.sha256(rgb.tobytes()).hexdigest()
        item['reference_executed'] = action
        trace.append(item)
        if item['action_differs']:
            break
        observation = env.step(action)
    return trace


def branch(env, episode, mode, history, first_hash, probe):
    from qwen_vl.eval.habitat_r2r import goal_distance, scalar_metrics, validate_prediction

    observation = reset(env, episode)
    distances, actions = [], []
    distance = goal_distance(env)
    if distance is not None:
        distances.append(distance)
    for action in history:
        observation = env.step(action)
        distance = goal_distance(env)
        if distance is not None:
            distances.append(distance)
    if hashlib.sha256(observation['rgb'].tobytes()).hexdigest() != first_hash:
        raise ValueError('Branch view differs from the replay view after reset')
    for step in range(len(history), 500):
        try:
            predicted = validate_prediction(probe('observe', observation['rgb'], mode=mode, step=step))
        except RuntimeError as exc:
            if str(exc).startswith('ValueError:'):
                return dict(actions=actions, metrics=scalar_metrics(env), failed=True, failure_reason=str(exc))
            raise
        action = 0 if step == 499 else predicted
        actions.append([predicted, action])
        observation = env.step(action)
        distance = goal_distance(env)
        if distance is not None:
            distances.append(distance)
        if env.episode_over:
            break
    metrics = scalar_metrics(env)
    if distances:
        metrics['oracle_success'] = float(min(distances) < 3)
    return dict(actions=actions, metrics=metrics, failed=False,
                forced_stop=bool(actions and actions[-1][0] != actions[-1][1]))


def replay_case(env, episode, case, probe):
    uid = str(episode.episode_id)
    probe('reset', uid=uid, instruction=episode.instruction.instruction_text.strip())
    history = case['exact_executed']
    trace = scan(env, reset(env, episode), history, probe)
    first = trace[-1] if trace and trace[-1]['action_differs'] else None
    result = dict(trace=trace, first_greedy_difference=None, branches={})
    if first is not None:
        step = first['step']
        result['first_greedy_difference'] = step
        result['branches'] = {mode: branch(env, episode, mode, history[:step], first['rgb_sha256'], probe)
                              for mode in ['exact', 'fast']}
    return result


def run(args):
    cohort = freeze_cohort()
    cases_path = stage.OUT / 'replay'
    cases_path.mkdir(exist_ok=True)
    with probe_process(args.model_python, args.gpu) as probe:
        for dataset, cases in cohort.items():
            by_id = {case['episode_id']: case for case in cases}
            repeats = {next(c['episode_id'] for c in cases if c['kind'] == kind) for kind in ('flip', 'tie')}
            for _, config, ids in plan_groups(dataset, list(by_id), True):
                with habitat_env(dataset, config, ids, 'val_unseen') as (env, episodes, _):
                    for uid in ids:
                        path = cases_path / f'{dataset}_{uid}.json'
                        if path.exists():
                            continue
                        case = by_id[uid]
                        result = replay_case(env, episodes[uid], case, probe)
                        if uid in repeats:
                            result['repeat'] = replay_case(env, episodes[uid], case, probe)
                        stage.freeze(path, dict(case, habitat_config=config, **result))
                        print(dataset, uid, case['kind'], result['first_greedy_difference'], flush=True)
    results = [stage.load(cases_path / f'{ds}_{c["episode_id"]}.json')
               for ds, cases in cohort.items() for c in cases]
    print(f'Completed {len(results)} replay cases', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('run', 'worker', 'meshes'))
    p.add_argument('--rgb-fd', type=int)
    p.add_argument('--gpu', default=0, type=int)
    p.add_argument('--model-python', default=default_python('glancenav'))
    args = p.parse_args()
    if args.phase == 'worker':
        worker(args.rgb_fd)
        return
    os.environ.update(__EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/50_mesa.json',
                      LIBGL_ALWAYS_SOFTWARE='1')
    os.environ.setdefault('LP_NUM_THREADS', '1')
    with (stage.OUT / f'.replay_{args.phase}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == 'meshes':
            active_navmeshes()
        else:
            run(args)


if __name__ == '__main__':
    main()
