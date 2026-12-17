#!/usr/bin/env python3
"""Evaluate a GlanceNav checkpoint on R2R-CE and RxR-CE Habitat trajectories.

The script starts Habitat and model workers with their respective Python environments. It

1. builds the evaluator's scene-grouped episode order,
2. splits it into contiguous shards and runs ``qwen_vl.eval.habitat_r2r`` on them,
   several workers per GPU (every episode is independent: fresh model memory and
   Habitat reset per episode, greedy decoding, seed 42),
3. merges the shard journals, checks that every scheduled episode is present exactly
   once under one evaluation contract, and prints the metrics.

RxR-CE: the 99 episodes of scene ``oLBMNvg9in8`` listed in
``configs/eval/rxr_rxrce_agent_episodes.json`` are evaluated on the navmesh of the RxR-CE agent
(0.88 m / 0.18 m, ``configs/eval/vln_rxr_rxrce_agent.yaml``), all others on the R2R agent's navmesh.
Rerunning the same command resumes unfinished shards.

Examples::

    python scripts/evaluate.py --checkpoint checkpoints/GlanceNav/stage3_rl --dataset r2r --max-episodes 2
    python scripts/evaluate.py --checkpoint checkpoints/GlanceNav/stage3_rl --dataset r2r --gpus 0,1 --workers-per-gpu 4
    python scripts/evaluate.py --checkpoint checkpoints/GlanceNav/stage3_rl --dataset rxr --gpus 0 --workers-per-gpu 6
"""
import argparse
import fcntl
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from threading import Thread

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from qwen_vl.eval.metrics import summarize  # noqa: E402  (the evaluator's own summary)

STAGES = ('stage1_sft', 'stage2_dagger', 'stage3_rl')
CONFIGS = ROOT / 'configs' / 'eval'
DATASETS = {
    'r2r': dict(kind='r2r', config='vln_r2r.yaml',
                data='datasets/r2r/{split}/{split}.json.gz'),
    'rxr': dict(kind='rxr', config='vln_rxr.yaml',
                data='datasets/rxr/{split}/{split}_{role}.json.gz',
                gt='datasets/rxr/{split}/{split}_{role}_gt.json.gz',
                fix_config='vln_rxr_rxrce_agent.yaml'),
}
# Paper results (val_unseen; SR, SPL, OS and nDTW in %, NE in m).
REFERENCE = {
    ('stage1_sft', 'r2r'): dict(sr=52.4, spl=48.7, navigation_error=5.71, oracle_success=58.0),
    ('stage2_dagger', 'r2r'): dict(sr=63.7, spl=56.7, navigation_error=4.23, oracle_success=70.6),
    ('stage3_rl', 'r2r'): dict(sr=71.9, spl=63.7, navigation_error=3.32, oracle_success=78.6),
    ('stage1_sft', 'rxr'): dict(sr=56.6),
    ('stage2_dagger', 'rxr'): dict(sr=67.2),
    ('stage3_rl', 'rxr'): dict(sr=73.6, spl=59.6, navigation_error=3.55, oracle_success=80.7, ndtw=70.7),
}
UNSCOREABLE = 'Required simulator metrics unavailable'
TEST_EPISODES = 100


def default_python(environment):
    """Find a named Conda environment next to the launcher or active environment."""
    sibling = Path(sys.executable).parent.parent.parent / environment / 'bin' / 'python'
    if sibling.is_file():
        return str(sibling)
    prefix = os.environ.get('CONDA_PREFIX')
    if prefix:
        prefix = Path(prefix)
        envs = prefix.parent if prefix.parent.name == 'envs' else prefix / 'envs'
        candidate = envs / environment / 'bin' / 'python'
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def log(*parts):
    print(time.strftime('[%H:%M:%S]'), *parts, flush=True)


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def canonical_episodes(dataset, data_root, split):
    """Episode IDs in the evaluator's order: sorted by (scene, episode ID), as in ``select_episodes``."""
    spec = DATASETS[dataset]
    path = Path(data_root) / spec['data'].format(split=split, role='guide')
    with gzip.open(path, 'rt') as handle:
        episodes = json.load(handle)['episodes']
    if dataset == 'rxr':  # the RxRVLNCE-v1 loader keeps English guide instructions only
        episodes = [e for e in episodes if e['instruction']['language'] in ('en-US', 'en-IN')]
    keys = [(e['scene_id'], str(e['episode_id'])) for e in episodes]
    if len({k[1] for k in keys}) != len(keys):
        raise ValueError(f'{path} has duplicate episode IDs')
    return [episode for _, episode in sorted(keys)], path


def selected_episodes(args):
    order, data_file = canonical_episodes(args.dataset, args.data_root, args.split)
    if args.mode == 'test':
        # Sample across the split, then retain scene order for efficient rendering.
        def sample_key(episode):
            key = f'{args.dataset}:{args.split}:{episode}'
            return hashlib.sha256(key.encode()).digest()

        wanted = set(sorted(order, key=sample_key)[:TEST_EPISODES])
        order = [episode for episode in order if episode in wanted]
    if args.episode_list:
        wanted = {str(episode) for episode in json.loads(Path(args.episode_list).read_text())}
        if wanted - set(order):
            raise ValueError('episode list contains IDs that are not in the split')
        order = [episode for episode in order if episode in wanted]
    if args.max_episodes:
        order = order[:args.max_episodes]
    if not order:
        raise ValueError(f'No selected episodes in {args.dataset} {args.split}')
    return order, data_file


def contiguous_shards(ids, count):
    """Split an ordered list into at most ``count`` contiguous, nearly equal, nonempty chunks."""
    count = max(1, min(count, len(ids)))
    size = math.ceil(len(ids) / count)
    return [ids[i:i + size] for i in range(0, len(ids), size)]


def plan_groups(dataset, ids, rxrce_fix):
    """[(group name, habitat config, episode IDs)] covering ``ids`` exactly once."""
    if dataset == 'r2r':
        return [('r2r', DATASETS['r2r']['config'], ids)]
    if not rxrce_fix:
        return [('rxr', DATASETS['rxr']['config'], ids)]
    fix = set(json.loads((CONFIGS / 'rxr_rxrce_agent_episodes.json').read_text()))
    main = [i for i in ids if i not in fix]
    agent = [i for i in ids if i in fix]
    groups = [('rxr', DATASETS['rxr']['config'], main)]
    if agent:
        groups.append(('rxr_rxrce_agent', DATASETS['rxr']['fix_config'], agent))
    return [g for g in groups if g[2]]


def shard_state(directory, ids):
    """'done', 'fatal' (last record is a model-process failure) or 'pending'."""
    journal = directory / 'episodes.jsonl'
    if not journal.exists():
        return 'pending'
    content = journal.read_bytes()
    lines = content.splitlines()
    if lines and not content.endswith(b'\n'):
        try:
            json.loads(lines[-1])
        except (ValueError, UnicodeDecodeError):
            return 'pending'  # The worker repairs a partial final record under its journal lock.
    rows = [json.loads(line) for line in lines if line.strip()]
    if rows and rows[-1].get('fatal'):
        return 'fatal'
    summary = directory / 'summary.json'
    if summary.exists() and json.loads(summary.read_text()).get('complete') and len(rows) == len(ids):
        return 'done'
    return 'pending'


def release_fatal_record(directory):
    """Move a final fatal record (model process crash, e.g. out of host memory) aside so a relaunch
    re-runs that episode; the move is logged in infra_retries.jsonl."""
    journal = directory / 'episodes.jsonl'
    lines = journal.read_text().splitlines()
    row = json.loads(lines[-1])
    with (directory / 'infra_retries.jsonl').open('a') as handle:
        handle.write(json.dumps(dict(episode_id=row['episode_id'], failure_reason=row.get('failure_reason'),
                                     steps=len(row.get('actions', [])), time=time.time())) + '\n')
    tmp = journal.with_suffix('.tmp')
    tmp.write_text(''.join(line + '\n' for line in lines[:-1]))
    tmp.replace(journal)
    return row['episode_id']


def evaluator_command(args, dataset, config, data_template, episode_list, out_dir):
    spec = DATASETS[dataset]
    cmd = [args.habitat_python, '-u', '-m', 'qwen_vl.eval.habitat_r2r',
           '--dataset-kind', spec['kind'], '--checkpoint', str(args.checkpoint),
           '--model-python', str(args.model_python), '--model-path', str(args.base_model),
           '--habitat-config', str(CONFIGS / config), '--data-path', data_template,
           '--scenes-dir', str(Path(args.data_root) / 'scene_datasets'),
           '--habitat-renderer', args.habitat_renderer,
           '--gpu', '0', '--split', args.split, '--episode-list', str(episode_list),
           '--max-steps', str(args.max_steps),
           '--model-startup-timeout', str(args.model_startup_timeout), '--out', str(out_dir)]
    if getattr(args, 'fast_inference', False):
        cmd.append('--fast-inference')
    if getattr(args, 'frame_selector', 'checkpoint') != 'checkpoint':
        cmd += ['--frame-selector', args.frame_selector]
    if getattr(args, 'report_frames', False):
        cmd.append('--report-frames')
    if getattr(args, 'rgb_transport', 'base64') != 'base64':
        cmd += ['--rgb-transport', args.rgb_transport]
    if args.record_video:
        cmd.append('--record-video')
    if dataset == 'rxr':
        cmd += ['--simulator-source', str(ROOT / 'third_party'),
                '--ground-truth-path', str(Path(args.data_root) / spec['gt'])]
    return cmd


def child_env(gpu, workers_per_gpu=1, *, source=None):
    env = dict(os.environ)
    path = [str(source or ROOT / 'src'), str(ROOT / 'third_party')]
    if env.get('PYTHONPATH'):
        path.append(env['PYTHONPATH'])
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=os.pathsep.join(path),
               OPENBLAS_NUM_THREADS='1',
               TOKENIZERS_PARALLELISM='false', PYTORCH_ALLOC_CONF='expandable_segments:True')
    threads = '2' if workers_per_gpu > 1 else '4'
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'LP_NUM_THREADS'):
        env.setdefault(name, threads)
    for name, value in (('HABITAT_SIM_LOG', 'quiet'), ('MAGNUM_LOG', 'quiet'), ('HF_HUB_OFFLINE', '1')):
        env.setdefault(name, value)  # export HABITAT_SIM_LOG=Debug MAGNUM_LOG=verbose to debug rendering
    return env


def relay_log(source, destination, prefix=""):
    with source:
        for line in source:
            destination.write(line)
            destination.flush()
            print(prefix + line, end="", flush=True)


def run_jobs(args, jobs):
    """Run evaluator jobs on GPU worker slots with bounded concurrent model loads."""
    slots = [(gpu, k) for k in range(args.workers_per_gpu) for gpu in args.gpus]
    queue = [j for j in jobs if shard_state(j['dir'], j['ids']) != 'done']
    for job in jobs:
        if job not in queue:
            log('done already:', job['name'])
    retries = {j['name']: 0 for j in jobs}
    running, failed = {}, []
    stream = getattr(args, 'stream_worker_logs', False)
    while queue or running:
        loading = [r for r in running.values()
                   if r['proc'].poll() is None and not (
                       (r['job']['dir'] / 'runtime.json').exists()
                       and (r['job']['dir'] / 'runtime.json').stat().st_mtime >= r['start'])]
        free = [s for s in slots if s not in running]
        if queue and free and len(loading) < args.concurrent_loads:
            job, slot = queue.pop(0), free[0]
            if shard_state(job['dir'], job['ids']) == 'fatal':
                episode = release_fatal_record(job['dir'])
                log(f"{job['name']}: model process failed on episode {episode}; retrying it")
            handle = open(job['log'], 'a')
            env = child_env(slot[0], args.workers_per_gpu, source=getattr(args, 'evaluator_source', None))
            proc = subprocess.Popen(job['cmd'], cwd=ROOT, env=env,
                                    stdout=subprocess.PIPE if stream else handle, stderr=subprocess.STDOUT,
                                    text=stream, errors='replace' if stream else None)
            relay = None
            if stream:
                relay = Thread(target=relay_log, args=(proc.stdout, handle, f"[{job['name']}] "), daemon=True)
                relay.start()
            running[slot] = dict(job=job, proc=proc, handle=handle, relay=relay, start=time.time() - 1)
            log(f"start {job['name']} ({len(job['ids'])} episodes) on GPU {slot[0]}, log {job['log']}")
            continue
        time.sleep(0.5)
        for slot, r in list(running.items()):
            code = r['proc'].poll()
            if code is None:
                continue
            if r['relay'] is not None:
                r['relay'].join()
            r['handle'].close()
            del running[slot]
            job = r['job']
            state = shard_state(job['dir'], job['ids'])
            if state == 'done':
                log(f"done {job['name']}")
            elif retries[job['name']] < args.max_retries:
                retries[job['name']] += 1
                log(f"{job['name']} exited with code {code} ({state}); "
                    f"retry {retries[job['name']]}/{args.max_retries}, see {job['log']}")
                queue.append(job)
            else:
                log(f"FAILED {job['name']} (exit code {code}); inspect {job['log']}")
                failed.append(job['name'])
    return failed


def merge(args, groups, order, data_path):
    """Combine the shard journals into merged/{episodes.jsonl, summary.json, evaluation_contract.json}."""
    out = Path(args.out)
    merged = out / 'merged'
    rows, contracts, retries = {}, {}, []
    causal_conv_backends = set()
    for name, config, ids in groups:
        for shard in sorted(d for d in (out / name).glob('shard_*') if d.is_dir()):
            contract = json.loads((shard / 'evaluation_contract.json').read_text())
            if contract.get('habitat_renderer', 'default') != args.habitat_renderer:
                raise SystemExit(f'{shard}: rendered with a different backend; use a new --out')
            if contract['max_steps'] != args.max_steps:
                raise SystemExit(f'{shard}: evaluated with a different step cap; use a new --out')
            if ('video_fps' in contract) != args.record_video:
                raise SystemExit(f'{shard}: video setting differs; use a new --out')
            contracts.setdefault(name, []).append(contract)
            if contract.get('fast_inference'):
                runtime = json.loads((shard / 'runtime.json').read_text())
                causal_conv_backends.add(runtime['causal_conv1d'])
            for line in (shard / 'episodes.jsonl').read_text().splitlines():
                row = json.loads(line)
                if row['episode_id'] in rows:
                    raise SystemExit(f"episode {row['episode_id']} appears twice")
                if name == 'rxr_rxrce_agent':
                    row['rxrce_agent_navmesh'] = True
                if args.record_video:
                    for field in ('file', 'frames_file'):
                        path = shard / row['video'][field]
                        if not path.is_file():
                            raise SystemExit(f'Missing episode video artifact: {path}')
                        row['video'][field] = os.path.relpath(path, merged)
                rows[row['episode_id']] = row
            if (shard / 'infra_retries.jsonl').exists():
                retries += [json.loads(x) for x in (shard / 'infra_retries.jsonl').read_text().splitlines()]
    if set(rows) != set(order):
        raise SystemExit(f'merged journals cover {len(rows)} episodes, {len(order)} were scheduled')
    if len(causal_conv_backends) > 1:
        raise SystemExit('Shards used different causal-conv1d versions')
    strip = lambda c: {k: v for k, v in c.items() if k not in ('episode_ids', 'habitat_config_sha256')}
    shared = [strip(c) for cs in contracts.values() for c in cs]
    if any(c != shared[0] for c in shared):
        raise SystemExit('shard evaluation contracts differ (checkpoint, data, code or runtime changed)')
    for name, cs in contracts.items():
        if len({c['habitat_config_sha256'] for c in cs}) != 1:
            raise SystemExit(f'{name}: shards used different Habitat configs')
    records = [rows[i] for i in order]
    summary = dict(summarize(records), scheduled_episodes=len(order), complete=True)
    merged.mkdir(parents=True, exist_ok=True)
    with (merged / 'episodes.jsonl').open('w') as handle:
        for row in records:
            handle.write(json.dumps(row, allow_nan=False) + '\n')
    write_json(merged / 'summary.json', summary)
    write_json(merged / 'evaluation_contract.json', dict(
        shared[0], episode_ids=order, dataset=args.dataset, stage=args.stage,
        groups={name: dict(habitat_config=config, habitat_config_sha256=contracts[name][0]['habitat_config_sha256'],
                           episodes=len(ids), shards=len(contracts[name])) for name, config, ids in groups},
        infra_retries=retries))
    return summary


def report(args, summary):
    pct = lambda v: None if v is None else 100 * v
    shown = dict(sr=pct(summary['sr']), spl=pct(summary['spl']), navigation_error=summary['navigation_error'],
                 oracle_success=pct(summary['oracle_success']), ndtw=pct(summary['ndtw']),
                 trajectory_length=summary['trajectory_length'])
    names = dict(sr='SR', spl='SPL', navigation_error='NE', oracle_success='OS', ndtw='nDTW', trajectory_length='TL')
    fmt = lambda d: '  '.join(f'{names[k]} {v:.2f}' for k, v in d.items() if v is not None)
    title = 'R2R-CE' if args.dataset == 'r2r' else 'RxR-CE'
    print(f"\n{args.stage or args.checkpoint}  {title} {args.split}: {summary['episodes']} episodes, "
          f"{summary['failures']} failed, {summary['forced_stops']} stopped at the {args.max_steps}-action cap")
    print('  ours :', fmt(shown))
    reference = REFERENCE.get((args.stage, args.dataset)) if args.full_protocol else None
    if reference:
        print('  paper:', fmt(reference))
    print(f"  merged results: {Path(args.out) / 'merged'}\n")


def plan_jobs(args, groups, data_template):
    jobs = []
    workers = len(args.gpus) * args.workers_per_gpu
    if getattr(args, 'mode', None) == 'full':
        workers *= 2  # Smaller contiguous jobs leave fewer episodes on the last occupied slot.
    for name, config, ids in groups:
        group_dir = args.out / name
        listings = sorted(group_dir.glob('shard_*.json'), key=lambda path: int(path.stem.split('_')[-1]))
        existing = {path.stem: json.loads(path.read_text()) for path in listings}
        if existing and [episode for shard in existing.values() for episode in shard] == ids:
            shards = existing  # Preserve the shard boundaries when the worker count changes.
        else:
            shards = {f'shard_{k:02d}': shard for k, shard in enumerate(contiguous_shards(ids, workers))}
            if any(shards.get(key) != shard for key, shard in existing.items()):
                raise ValueError(f'{group_dir} contains a different episode plan; use a new --out')
        if any(path.name not in shards for path in group_dir.glob('shard_*') if path.is_dir()):
            raise ValueError(f'{group_dir} contains shards outside its episode plan')
        for key, shard in shards.items():
            directory = group_dir / key
            contract_path = directory / 'evaluation_contract.json'
            if contract_path.exists():
                contract = json.loads(contract_path.read_text())
                if (contract['max_steps'] != args.max_steps or contract['checkpoint'] != str(args.checkpoint)
                        or contract.get('habitat_renderer', 'default') != args.habitat_renderer
                        or ('video_fps' in contract) != args.record_video
                        or contract.get('fast_inference', False) != args.fast_inference
                        or contract.get('frame_selector', 'checkpoint') != getattr(args, 'frame_selector', 'checkpoint')
                        or contract.get('report_frames', False) != getattr(args, 'report_frames', False)
                        or contract.get('transport', 'raw_rgb_base64') != (
                            'shared_rgb_mmap' if args.rgb_transport == 'shared' else 'raw_rgb_base64')
                        or contract['episode_ids'] != shard):
                    raise ValueError(f'{directory} has a different evaluation contract; use a new --out')
            directory.mkdir(parents=True, exist_ok=True)
            listing = group_dir / f'{key}.json'
            if key not in existing:
                write_json(listing, shard)
            jobs.append(dict(name=f'{name}/{key}', ids=shard, dir=directory, log=group_dir / f'{key}.log',
                             cmd=evaluator_command(args, args.dataset, config, data_template, listing, directory)))
    return jobs


def evaluate(args):
    datasets = DATASETS if args.dataset == 'both' else (args.dataset,)
    plans, jobs = [], []
    for dataset in datasets:
        out = args.out if args.dataset != 'both' else args.out / dataset
        job_args = argparse.Namespace(**vars(args))
        job_args.dataset = dataset
        job_args.out = out
        # The paper's numbers apply to the original full val-unseen protocol.
        job_args.full_protocol = (args.split == 'val_unseen' and args.mode != 'test'
                                  and not args.episode_list and not args.max_episodes
                                  and args.max_steps == 500 and args.habitat_renderer == 'default'
                                  and (dataset == 'r2r' or args.rxrce_fix))
        order, data_file = selected_episodes(job_args)
        groups = plan_groups(dataset, order, args.rxrce_fix and args.split == 'val_unseen')
        data_template = str(Path(args.data_root) / DATASETS[dataset]['data'])
        log(f"{args.checkpoint.name}: {dataset} {args.split}, {len(order)} episodes from {data_file}, "
            f"up to {args.max_steps} actions each, GPUs {args.gpus}")
        for name, config, ids in groups:
            log(f'  {name}: {len(ids)} episodes, config {config}')
        jobs.extend(plan_jobs(job_args, groups, data_template))
        plans.append((job_args, groups, order, data_template))

    if not args.merge_only:
        failed = run_jobs(args, jobs)
        if failed:
            raise SystemExit(f'{len(failed)} shard(s) failed: {failed}. Rerun the same command to resume.')
    summaries = {}
    for job_args, groups, order, data_template in plans:
        summary = merge(job_args, groups, order, data_template)
        summaries[job_args.dataset] = summary
        if job_args.dataset == 'rxr' and args.rxrce_fix:
            with (job_args.out / 'merged/episodes.jsonl').open() as handle:
                if any(row.get('failure_reason') == UNSCOREABLE for row in map(json.loads, handle)):
                    log('warning: some episodes had no simulator metrics; check the scene files')
        report(job_args, summary)
    if args.dataset == 'both':
        write_json(args.out / 'summary.json', dict(mode=args.mode, split=args.split, complete=True,
                                                  checkpoint=str(args.checkpoint), by_dataset=summaries))
        log(f'Joint summary: {args.out / "summary.json"}')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--stage', choices=STAGES, help='GlanceNav model in checkpoints/GlanceNav/<stage>')
    p.add_argument('--checkpoint', help='Model directory; overrides --stage')
    p.add_argument('--dataset', choices=('r2r', 'rxr', 'both'), required=True)
    p.add_argument('--mode', choices=('test', 'full'),
                   help='Evaluate a fixed sample of 100 episodes per dataset, or the entire split')
    p.add_argument('--split', default='val_unseen', choices=('val_unseen', 'val_seen', 'train'))
    p.add_argument('--gpus', default='0', help='Comma-separated GPU IDs, e.g. 0,1,2,3')
    p.add_argument('--workers-per-gpu', type=int, default=4,
                   help='Evaluator processes per GPU (default: %(default)s)')
    p.add_argument('--max-episodes', type=int, default=0, help='Evaluate only the first N episodes (smoke test)')
    p.add_argument('--max-steps', type=int, default=500, help='Rollout action cap per episode (1–500)')
    p.add_argument('--episode-list', help='JSON list of episode IDs to evaluate instead of the full split')
    p.add_argument('--no-rxrce-agent-fix', dest='rxrce_fix', action='store_false',
                   help='RxR: evaluate every episode on the R2R-agent navmesh (99 episodes become unscoreable)')
    p.add_argument('--data-root', default=str(ROOT / 'data'))
    p.add_argument('--base-model', default=str(ROOT / 'checkpoints' / 'Qwen3.5-4B'))
    p.add_argument('--model-python', default=default_python('glancenav'),
                   help='Python of the model environment (default: the "glancenav" Conda environment)')
    p.add_argument('--habitat-python', default=default_python('glancenav-habitat'),
                   help='Python of the Habitat environment (default: the "glancenav-habitat" Conda environment)')
    p.add_argument('--habitat-renderer', choices=('default', 'mesa'), default='default',
                   help='Use Mesa software rendering for Habitat on hosts with broken NVIDIA EGL output')
    p.add_argument('--record-video', action='store_true', help='Save first-person MP4s and frame logs per episode')
    p.add_argument('--out', help='Output directory (default: results/<stage>/<dataset>_<split>)')
    p.add_argument('--model-startup-timeout', type=int, default=3600)
    p.add_argument('--concurrent-loads', type=int, default=4,
                   help='Model processes allowed to load at the same time')
    p.add_argument('--rgb-transport', choices=('shared', 'base64'), default='shared',
                   help='Transport for RGB between the Habitat and model processes (default: %(default)s)')
    p.add_argument('--fast-inference', action='store_true',
                   help='Opt in to the faster GDN inference path (default: exact inference)')
    p.add_argument('--frame-selector', choices=('checkpoint', 's8n', 'query', 'shuffled'), default='checkpoint')
    p.add_argument('--report-frames', action='store_true', help='Record retained frame IDs at each step')
    p.add_argument('--max-retries', type=int, default=2,
                   help='Relaunches of a shard whose model process crashed (infrastructure failures)')
    p.add_argument('--merge-only', action='store_true', help='Only merge and report finished shards')
    args = p.parse_args()

    if not (args.stage or args.checkpoint):
        p.error('give --stage or --checkpoint')
    if not 1 <= args.max_steps <= 500:
        p.error('--max-steps must be between 1 and 500')
    if args.mode and (args.max_episodes or args.episode_list):
        p.error('--mode selects the evaluation episodes. Use --max-episodes or --episode-list for a custom subset.')
    if args.dataset == 'both' and args.episode_list:
        p.error('--episode-list requires a single dataset')
    if args.max_episodes < 0 or args.max_retries < 0:
        p.error('Episode and retry limits must be nonnegative')
    if min(args.workers_per_gpu, args.concurrent_loads, args.model_startup_timeout) < 1:
        p.error('Worker settings and model startup timeout must be positive')
    args.checkpoint = Path(args.checkpoint or ROOT / 'checkpoints' / 'GlanceNav' / args.stage).resolve()
    if args.checkpoint.name in STAGES and not args.stage:
        args.stage = args.checkpoint.name
    try:
        args.gpus = [int(g) for g in args.gpus.split(',') if g.strip()]
    except ValueError:
        p.error('--gpus requires comma-separated integer GPU IDs')
    if not args.gpus or min(args.gpus) < 0 or len(set(args.gpus)) != len(args.gpus):
        p.error('--gpus requires unique nonnegative GPU IDs')
    tag = f'{args.dataset}_{args.split}'
    if args.mode:
        tag += '_test100' if args.mode == 'test' else '_full'
    if args.episode_list:
        tag += f'_{Path(args.episode_list).stem}'
    if args.max_episodes:
        tag += f'_first{args.max_episodes}'
    if args.max_steps < 500:
        tag += f'_steps{args.max_steps}'
    if args.dataset != 'r2r' and not args.rxrce_fix:
        tag += '_no_rxrce_agent_fix'
    if args.habitat_renderer == 'mesa':
        tag += '_mesa'
    if args.record_video:
        tag += '_video'
    args.out = Path(args.out or ROOT / 'results' / (args.stage or args.checkpoint.name) / tag).resolve()
    for name, path in (('checkpoint', args.checkpoint / 'navigation.json'), ('base model', Path(args.base_model) / 'config.json'),
                       ('model Python', Path(args.model_python)), ('Habitat Python', Path(args.habitat_python))):
        if not path.exists():
            p.error(f'{name} not found: {path} (see README, "Setup")')

    if not args.merge_only:
        probe = subprocess.run([args.habitat_python, '-c', 'import habitat; import habitat_sim'],
                               capture_output=True, text=True)
        if probe.returncode:
            p.error(f'Habitat imports failed under {args.habitat_python}. '
                    f'Pass the glancenav-habitat interpreter via --habitat-python.\n{probe.stderr.strip()}')
        log(f'Habitat Python {args.habitat_python}, model Python {args.model_python}')

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error(f'{args.out} is already being evaluated')
        try:
            evaluate(args)
        except ValueError as exc:
            p.error(str(exc))


if __name__ == '__main__':
    main()
