#!/usr/bin/env python3
"""Freeze the Stage 0 panel, run exact snapshot evaluations, and audit the baselines."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import evaluate as evaluator
from qwen_vl.data.sft_actions import REPLAY_DATASETS, replay_actions, replay_geometry

ROOT = evaluator.ROOT
DATA = ROOT / 'data'
JOINT = ROOT / 'results/sft/stage1_joint'
INDEX = JOINT.parent / 'episodes_v2.json'
OUT = JOINT.parent / 'stage0'
WEIGHTS = {
    3000: JOINT / 'snapshots/step_003000/checkpoint',
    3500: JOINT / 'snapshots/step_003500/checkpoint',
    3592: JOINT / 'checkpoint',
}
SEED = 429
BUCKETS = ('0–49', '50–99', '100–149', '150–199', '200+')
LEGACY_FULL = JOINT / 'habitat_full_fast_v2'


def load(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as handle:
        return json.load(handle)


def journal(path):
    with path.open() as handle:
        yield from map(json.loads, handle)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while block := handle.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def score_key(*parts):
    return hashlib.sha256(':'.join(map(str, (SEED, *parts))).encode()).digest()


def freeze(path, value):
    if path.exists():
        if load(path) != value:
            raise ValueError(f'Frozen input differs in {path}')
    else:
        evaluator.write_json(path, value)


def sample_panel(dataset, indexed):
    spec = evaluator.DATASETS[dataset]
    filename, config, *_ = REPLAY_DATASETS[dataset]
    annotations_path = DATA / spec['data'].format(split='train', role='guide')
    gt_path = annotations_path.with_name(f'{filename}_gt.json.gz')
    indexed = {episode['episode_id']: episode for episode in indexed}
    annotations = {str(ep['episode_id']): ep for ep in load(annotations_path)['episodes']
                   if str(ep['episode_id']) in indexed}
    gt = load(gt_path)
    routes = defaultdict(list)
    for uid, ep in indexed.items():
        ann = annotations[uid]
        language = ann['instruction'].get('language', 'en')
        if dataset == 'rxr' and language not in ('en-US', 'en-IN'):
            raise ValueError(f'Out-of-scope language {language} for RxR {uid}')
        actions = replay_actions(dataset, gt[uid]['actions'])
        if tuple(ep['actions']) != actions or ep['scene'] != ann['scene_id']:
            raise ValueError(f'Training index differs from official data at {dataset}:{uid}')
        routes[(ep['scene'], str(ann['trajectory_id']))].append((uid, len(actions)))

    strata = defaultdict(list)
    for (scene, route), instructions in sorted(routes.items()):
        if len({steps for _, steps in instructions}) != 1:
            raise ValueError(f'Ambiguous GT length for {dataset}:{scene}:{route}')
        uid, steps = min(instructions, key=lambda x: score_key(dataset, 'instruction', *x))
        strata[(scene, BUCKETS[min(4, steps // 50)])].append((route, uid, steps))

    total = len(routes)
    quota = {k: len(values) * 200 // total for k, values in strata.items()}
    remainder_order = sorted(strata, key=lambda k: (-(len(strata[k]) * 200 % total), k))
    for key in remainder_order[:200 - sum(quota.values())]:
        quota[key] += 1
    episodes, coverage = [], []
    for (scene, bucket), values in sorted(strata.items()):
        count = quota[(scene, bucket)]
        coverage.append(dict(scene=scene, length_bucket=bucket, candidates=len(values), selected=count))
        for route, uid, steps in sorted(values, key=lambda v: score_key(dataset, scene, *v))[:count]:
            ann = annotations[uid]
            ref = gt[uid]['locations']
            ref_valid = (len(ref) == gt[uid]['actions'].count(1) + 1
                         and all(len(p) == 3 and all(math.isfinite(x) for x in p) for p in ref)
                         and math.dist(ref[0], ann['start_position']) < 0.1)
            if not ref_valid:
                raise ValueError(f'Invalid GT reference locations at {dataset}:{uid}')
            if dataset == 'r2r' and math.dist(ref[-1], ann['goals'][0]['position']) >= 3:
                raise ValueError(f'R2R GT final position outside success radius at {uid}')
            episodes.append(dict(episode_id=uid, trajectory_id=route, scene=scene,
                                 language=ann['instruction'].get('language', 'en'),
                                 instruction=ann['instruction']['instruction_text'].strip(),
                                 start_position=ann['start_position'], start_rotation=ann['start_rotation'],
                                 expert_steps=steps, length_bucket=bucket, gt_reference_points=len(ref)))

    order, _ = evaluator.canonical_episodes(dataset, DATA, 'train')
    by_id = {row['episode_id']: row for row in episodes}
    episodes = [by_id[uid] for uid in order if uid in by_id]
    if len(episodes) != 200:
        raise ValueError(f'Expected 200 unique routes for {dataset}')
    meshes = {}
    for scene, _ in sorted(strata):
        mesh = (DATA / 'scene_datasets' / scene).with_suffix('.navmesh')
        meshes[scene] = dict(asset=str(mesh.resolve()), sha256=sha256(mesh))
    return dict(
        annotation_sha256=sha256(annotations_path), gt_sha256=sha256(gt_path),
        habitat_config=config, habitat_config_sha256=sha256(evaluator.CONFIGS / config),
        geometry=replay_geometry(dataset), navmesh_source_files=meshes,
        candidate_routes=total, strata=coverage, episodes=episodes,
        gt_reference_coverage=len(episodes),
    )


def freeze_panel():
    run = load(JOINT / 'run.json')
    index_hash = sha256(INDEX)
    if index_hash != run['index_sha256']:
        raise ValueError('The original Stage 1 training index has changed')
    index = load(INDEX)
    trained, held_out = set(run['train']), set(run['dev'])
    scenes = {'train': set(), 'dev': set()}
    indexed_by_dataset = defaultdict(list)
    for ep in index['episodes']:
        uid = f"{ep['dataset']}:{ep['split']}:{ep['episode_id']}"
        if uid in trained:
            scenes['train'].add(ep['scene'])
        if uid in held_out:
            scenes['dev'].add(ep['scene'])
            indexed_by_dataset[ep['dataset']].append(ep)
    if trained & held_out or scenes['train'] & scenes['dev'] or len(scenes['dev']) != 4:
        raise ValueError(f'Training/development scene split failed: {scenes}')
    with ThreadPoolExecutor(max_workers=3) as pool:
        hashes = {step: pool.submit(sha256, path / 'model.safetensors') for step, path in WEIGHTS.items()}
        datasets = {name: sample_panel(name, indexed_by_dataset[name]) for name in evaluator.DATASETS}
        checkpoints = {str(step): dict(path=str(path), weights_sha256=hashes[step].result(),
                                       navigation_sha256=sha256(path / 'navigation.json'))
                       for step, path in WEIGHTS.items()}
    manifest = dict(seed=SEED, method='Proportional largest remainders by scene and expert step bucket, SHA-256 sample order',
                    annotation_split='train', inference='exact', max_steps=500, habitat_seed=42,
                    train_scenes=sorted(scenes['train']), dev_scenes=sorted(scenes['dev']),
                    index_sha256=index_hash, run_sha256=sha256(JOINT / 'run.json'),
                    checkpoints=checkpoints, datasets=datasets)
    freeze(OUT / 'panel.json', manifest)
    for dataset, panel in datasets.items():
        freeze(OUT / f'dev_{dataset}_ids.json', [ep['episode_id'] for ep in panel['episodes']])
    for dataset, panel in datasets.items():
        lengths = Counter(ep['length_bucket'] for ep in panel['episodes'])
        print(f'{dataset}: {len(panel["episodes"])}/{panel["candidate_routes"]} routes, lengths {dict(lengths)}',
              flush=True)
    return manifest


def evaluation_args(args, dataset, checkpoint, output):
    return argparse.Namespace(
        dataset=dataset, checkpoint=checkpoint, out=output, data_root=str(DATA),
        base_model=ROOT / 'checkpoints/Qwen3.5-4B', model_python=args.model_python,
        habitat_python=args.habitat_python, habitat_renderer='mesa', record_video=False,
        rgb_transport='shared', fast_inference=False, max_steps=500, split='train',
        gpus=args.gpus, workers_per_gpu=args.workers_per_gpu, concurrent_loads=3,
        model_startup_timeout=3600, max_retries=2, mode='full', stage=None, full_protocol=False,
    )


def evaluate_panel(args):
    manifest = load(OUT / 'panel.json')
    jobs, plans = [], []
    # Round robin across the checkpoints within each dataset.
    for dataset, panel in manifest['datasets'].items():
        queue = []
        for step, checkpoint in WEIGHTS.items():
            out = OUT / 'dev_exact' / f'step_{step:06d}' / dataset
            launch = evaluation_args(args, dataset, checkpoint, out)
            ids = [ep['episode_id'] for ep in panel['episodes']]
            group = 'rxr_rxrce_agent' if dataset == 'rxr' else 'r2r'
            groups = [(group, panel['habitat_config'], ids)]
            data_template = str(DATA / evaluator.DATASETS[dataset]['data'])
            scheduled = evaluator.plan_jobs(launch, groups, data_template)
            for job in scheduled:
                job['name'] = f'{step}/{job["name"]}'
            queue.append(scheduled)
            plans.append((launch, groups, ids, data_template, step))
        jobs.extend(job for wave in zip(*queue) for job in wave)
    failed = evaluator.run_jobs(launch, jobs)
    if failed:
        raise SystemExit(f'Panel shards failed: {failed}. Rerun panel to resume.')
    for launch, groups, ids, template, step in plans:
        summary = evaluator.merge(launch, groups, ids, template)
        contract = load(launch.out / 'merged/evaluation_contract.json')
        if contract['weights_sha256'] != manifest['checkpoints'][str(step)]['weights_sha256']:
            raise ValueError(f'Snapshot hash differs from the frozen panel: {step}')
        evaluator.report(launch, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('freeze', 'panel'))
    parser.add_argument('--gpus', type=lambda value: [int(x) for x in value.split(',')], default=[0])
    parser.add_argument('--workers-per-gpu', type=int, default=6)
    parser.add_argument('--model-python', default=evaluator.default_python('glancenav'))
    parser.add_argument('--habitat-python', default=evaluator.default_python('glancenav-habitat'))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f'.{args.phase}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == 'freeze':
            freeze_panel()
        else:
            evaluate_panel(args)


if __name__ == '__main__':
    main()
