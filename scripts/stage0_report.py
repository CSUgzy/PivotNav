#!/usr/bin/env python3
"""Verify the full-split journals and summarize Stage 0 baselines and snapshot pairs."""

import argparse
from collections import Counter
import fcntl
from itertools import groupby
import json
import math
import time

import stage0 as stage
from evaluate import CONFIGS, canonical_episodes, plan_groups, write_json
from qwen_vl.eval.metrics import summarize


TRAINING_FILES = {'training/forward.py', 'training/trainer.py'}


def success(row):
    return int(not row['failed'] and row['metrics'].get('success', 0) == 1)


def compare(first, second):
    if first.keys() != second.keys():
        raise ValueError('Paired episode IDs differ')
    changes = Counter(success(second[i]) - success(row) for i, row in first.items())
    action_changes = sum(
        [a['predicted'] for a in row['actions']] != [a['predicted'] for a in second[i]['actions']]
        for i, row in first.items()
    )
    metric_deltas = {}
    for metric in ('spl', 'ndtw'):
        deltas = []
        for uid, a in first.items():
            b = second[uid]
            if metric == 'spl':
                deltas.append((0.0 if b['failed'] else b['metrics'].get(metric, 0.0))
                              - (0.0 if a['failed'] else a['metrics'].get(metric, 0.0)))
            elif all(metric in r['metrics'] for r in (a, b)):
                deltas.append(b['metrics'][metric] - a['metrics'][metric])
        metric_deltas[metric] = dict(n=len(deltas), delta=sum(deltas) / len(deltas) if deltas else None)
    return dict(n=len(first), wins=changes[1], losses=changes[-1], ties=changes[0],
                different_action_sequences=action_changes, metric_deltas=metric_deltas)


def full_audit(dataset):
    order, annotations = canonical_episodes(dataset, stage.DATA, 'val_unseen')
    expected_n = {'r2r': 1839, 'rxr': 3669}[dataset]
    if len(order) != expected_n:
        raise ValueError(f'Expected {expected_n} official IDs for {dataset}')
    expected_group = {}
    config_hashes = {}
    for group, config, ids in plan_groups(dataset, order, True):
        expected_group.update({uid: group for uid in ids})
        config_hashes[group] = stage.sha256(CONFIGS / config)
    roots = [stage.LEGACY_FULL / dataset]
    if dataset == 'rxr':
        roots.append(stage.OUT / 'rxr_full_missing')
    data_hash = stage.sha256(annotations)
    rows, shared, runtime = {}, None, None
    changed_sources = set()
    included = Counter()
    row_sources, overlaps = {}, []
    shard_dirs = []
    for root in roots:
        for listing in sorted(root.glob('*/shard_*.json')):
            shard = listing.with_suffix('')
            group = shard.parent.name
            ids = stage.load(listing)
            if any(expected_group[i] != group for i in ids):
                raise ValueError(f'Unexpected NavMesh assignment in {listing}')
            if not (shard / 'episodes.jsonl').exists():
                continue
            c = stage.load(shard / 'evaluation_contract.json')
            if (c['episode_ids'] != ids or c['dataset_sha256'] != data_hash or c['max_steps'] != 500
                    or c['habitat_config_sha256'] != config_hashes[group]
                    or not c['fast_inference'] or c['split'] != 'val_unseen'):
                raise ValueError(f'Evaluation contract mismatch in {shard}')
            stripped = {k: v for k, v in c.items() if k not in ('episode_ids', 'habitat_config_sha256')}
            if shared is None:
                shared = stripped
            elif shared != stripped:
                if any(shared.get(k) != stripped.get(k) for k in shared.keys() | stripped.keys()
                       if k != 'source_sha256'):
                    raise ValueError(f'Non-source contract mismatch in {shard}')
                old, new = shared['source_sha256'], stripped['source_sha256']
                changed = {k for k in old.keys() | new.keys() if old.get(k) != new.get(k)}
                if changed - TRAINING_FILES:
                    raise ValueError(f'Runtime source contract mismatch in {shard}: {changed}')
                # Streaming attention only imports training.forward for SFT windows.
                changed_sources.update(changed)
            this_runtime = stage.load(shard / 'runtime.json')
            if runtime is None:
                runtime = this_runtime
            if runtime != this_runtime:
                raise ValueError(f'Runtime mismatch in {shard}')

            shard_dirs.append(str(shard))
            lines = (shard / 'episodes.jsonl').read_bytes().splitlines(keepends=True)
            shard_rows = [json.loads(line) for line in lines if line.endswith(b'\n')]
            if [r['episode_id'] for r in shard_rows] != ids[:len(shard_rows)]:
                raise ValueError(f'Journal differs from scheduled official IDs in {shard}')
            for row in shard_rows:
                uid = row['episode_id']
                if row.get('fatal'):
                    raise ValueError(f'Unfinished infrastructure failure at {dataset}:{uid}')
                if uid in rows:
                    if row_sources[uid] == root:
                        raise ValueError(f'Duplicate {dataset}:{uid} in {root}')
                    overlaps.append(dict(episode_id=uid, same_success=success(rows[uid]) == success(row),
                                         same_actions=[a['predicted'] for a in rows[uid]['actions']]
                                         == [a['predicted'] for a in row['actions']]))
                    continue
                if group == 'rxr_rxrce_agent':
                    row['rxrce_agent_navmesh'] = True
                rows[uid] = row
                row_sources[uid] = root
                included[str(root)] += 1
    missing = set(order) - rows.keys()
    result = dict(official_episodes=len(order), covered_episodes=len(rows), complete=not missing,
                  missing_ids=[i for i in order if i in missing], included_by_root=dict(included),
                  overlaps_kept_from_original=overlaps,
                  navmesh_coverage=dict(Counter(expected_group[i] for i in rows)),
                  habitat_config_sha256=config_hashes, inference='fast_v2', split='val_unseen',
                  weights_sha256=shared['weights_sha256'], source_differences=sorted(changed_sources),
                  runtime=runtime, shard_dirs=shard_dirs)
    if not missing:
        output = stage.OUT / f'full_{dataset}'
        output.mkdir(exist_ok=True)
        tmp = output / 'episodes.jsonl.tmp'
        with tmp.open('w') as handle:
            for uid in order:
                handle.write(json.dumps(rows[uid], allow_nan=False) + '\n')
        tmp.replace(output / 'episodes.jsonl')
        result['metrics'] = summarize(rows.values())
        write_json(output / 'summary.json', result)
    return result


def r2r_ndtw(rows, references):
    from fastdtw import fastdtw

    for row in rows:
        trajectory = [point for point, _ in groupby(row.get('trajectory', []))]
        if trajectory:
            ref = references[row['episode_id']]['locations']
            if math.dist(trajectory[0], ref[0]) >= 0.1:
                raise ValueError(f"R2R rollout starts away from GT at {row['episode_id']}")
            distance, _ = fastdtw(trajectory, ref, dist=math.dist)
            row['metrics']['ndtw'] = math.exp(-distance / (3 * len(ref)))


def panel_results():
    manifest = stage.load(stage.OUT / 'panel.json')
    refs = stage.load(stage.DATA / 'datasets/r2r/train/train_gt.json.gz')
    panels, pairs = {}, {}
    for dataset, panel in manifest['datasets'].items():
        ids = {p['episode_id'] for p in panel['episodes']}
        buckets = {p['episode_id']: p['length_bucket'] for p in panel['episodes']}
        panels[dataset] = runs = {}
        by_snapshot = {}
        for step in stage.WEIGHTS:
            path = stage.OUT / 'dev_exact' / f'step_{step:06d}' / dataset / 'merged'
            if not (path / 'summary.json').exists():
                continue
            c = stage.load(path / 'evaluation_contract.json')
            if (c.get('fast_inference') or c['weights_sha256'] != manifest['checkpoints'][str(step)]['weights_sha256']
                    or {g['habitat_config_sha256'] for g in c['groups'].values()} != {panel['habitat_config_sha256']}):
                raise ValueError(f'Development panel contract mismatch in {path}')
            rows = {r['episode_id']: r for r in stage.journal(path / 'episodes.jsonl')}
            if rows.keys() != ids:
                raise ValueError(f'Development panel IDs differ in {path}')
            if dataset == 'r2r':
                r2r_ndtw(rows.values(), refs)
            stats = summarize(rows.values())
            for field, key, possibilities in [('by_length', 'length_bucket', stage.BUCKETS),
                                               ('by_scene', 'scene_id', manifest['dev_scenes'])]:
                stats[field] = {}
                for value in possibilities:
                    subset = [r for uid, r in rows.items() if
                              (buckets[uid] if key == 'length_bucket' else r[key]) == value]
                    stats[field][value] = summarize(subset) if subset else {'episodes': 0}
            runs[step] = stats
            by_snapshot[step] = rows
        if 3592 in by_snapshot:
            pairs[dataset] = {step: compare(by_snapshot[step], by_snapshot[3592])
                              for step in by_snapshot if step != 3592}
    return panels, pairs


def replay_results():
    path = stage.OUT / 'replay_cohort.json'
    if not path.exists():
        return {}
    result = {}
    for dataset, cases in stage.load(path).items():
        counts, repeats, traces = Counter(), Counter(), []
        for case in cases:
            uid = case['episode_id']
            artifact = stage.OUT / 'replay' / f'{dataset}_{uid}.json'
            if not artifact.exists():
                continue
            row = stage.load(artifact)
            trace = row['trace']
            first = row['first_greedy_difference']
            counts[case['kind']] += 1
            traces.append(dict(
                episode_id=uid, kind=case['kind'], first_greedy_difference=first,
                first_token_difference=next((r['step'] for r in trace
                                             if len(set(r['logits']['first_token'])) > 1), None),
                first_keyframe_difference=next((r['step'] for r in trace
                                                if r['frames']['exact'] != r['frames']['fast']), None),
                first_nonzero_logits_delta=next((r['step'] for r in trace if r['logits']['max_abs'] > 0), None),
                first_nonzero_gdn_delta=next((r['step'] for r in trace
                                              if any(v['max_abs'] > 0 for v in r['gdn'].values())), None),
                branch_success={mode: success(r) for mode, r in row['branches'].items()},
            ))
            if 'repeat' in row:
                for mode in ('exact', 'fast'):
                    before = [(r['greedy'][mode], r['frames'][mode], r['logits'][mode]) for r in trace]
                    after = [(r['greedy'][mode], r['frames'][mode], r['logits'][mode])
                             for r in row['repeat']['trace']]
                    repeats[f'{mode}_cases'] += 1
                    repeats[f'{mode}_trace_differences'] += before != after
                    repeats[f'{mode}_branch_differences'] += (
                        row['branches'].get(mode) != row['repeat']['branches'].get(mode))
        result[dataset] = dict(expected=len(cases), completed=len(traces), by_kind=dict(counts),
                               repeats=dict(repeats), cases=traces)
    return result


def pct(value):
    return '—' if value is None else f'{100 * value:.2f}'


def report(full_only, cached_full=None):
    full = {}
    for dataset in ('r2r', 'rxr'):
        if cached_full and cached_full[dataset]['complete']:
            full[dataset] = cached_full[dataset]
        else:
            full[dataset] = full_audit(dataset)
    rows = []
    test = {}
    for dataset in full:
        if full[dataset]['complete']:
            n = full[dataset]['official_episodes']
            rows.append((3592, 'fast_v2', dataset, 'val_unseen', n, full[dataset]['metrics']))
        else:
            print(f"Full {dataset}: {full[dataset]['covered_episodes']}/{full[dataset]['official_episodes']}")
        for mode in ('exact', 'fast_v2'):
            path = stage.JOINT / f'habitat_test100_{mode}' / dataset / 'merged'
            stats = stage.load(path / 'summary.json')
            test[dataset, mode] = {r['episode_id']: r for r in stage.journal(path / 'episodes.jsonl')}
            rows.append((3592, mode, dataset, 'val_unseen test100', 100, stats))
    panels, snapshot_pairs = ({}, {}) if full_only else panel_results()
    for dataset, runs in panels.items():
        for step, stats in runs.items():
            rows.append((step, 'exact', dataset, 'scene-held-out development panel', 200, stats))
    header = ['Checkpoint step', 'Mode', 'Dataset', 'Split', 'Coverage', 'SR %', 'SPL %',
              'OS %', 'OS − SR pp', 'nDTW %', 'nDTW coverage', 'Action caps', 'Failures']
    markdown = ['# Stage 0 baselines', '', '| ' + ' | '.join(header) + ' |',
                '| ' + ' | '.join('---' for _ in header) + ' |']
    for step, mode, ds, split, denominator, metrics in rows:
        os = metrics['oracle_success']
        values = [step, mode, ds, split, f"{metrics['episodes']}/{denominator}", pct(metrics['sr']),
                  pct(metrics['spl']), pct(os), pct(None if os is None else os - metrics['sr']),
                  pct(metrics['ndtw']), f"{metrics['ndtw_coverage']}/{denominator}",
                  metrics['forced_stops'], metrics['failures']]
        markdown.append('| ' + ' | '.join(map(str, values)) + ' |')
    for dataset, stats in full.items():
        if not stats['complete']:
            markdown += ['', f"Full {dataset} coverage is {stats['covered_episodes']}/{stats['official_episodes']}."]
    out = stage.OUT
    replay = replay_results()
    if replay:
        markdown += ['', '## Matched fixed-history replay', '']
        for dataset, status in replay.items():
            markdown.append(f"- {dataset}: {status['completed']}/{status['expected']} cases traced.")
    tmp = out / 'baselines.md.tmp'
    tmp.write_text('\n'.join(markdown) + '\n')
    tmp.replace(out / 'baselines.md')
    write_json(out / 'baseline_audit.json',
               dict(full=full, development=panels, snapshot_pairs=snapshot_pairs, replay=replay,
                    exact_vs_fast_test100={ds: compare(test[ds, 'exact'], test[ds, 'fast_v2']) for ds in full}))
    return full, panels, replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full-only', action='store_true')
    parser.add_argument('--watch', action='store_true', help='Refresh the report as the Stage 0 runs finish')
    args = parser.parse_args()
    with (stage.OUT / '.report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        full, panels, replay = report(args.full_only)
        while args.watch:
            full_ready = all(row['complete'] for row in full.values())
            panel_ready = (set(panels) == {'r2r', 'rxr'}
                           and all(set(runs) == set(stage.WEIGHTS) for runs in panels.values()))
            replay_ready = (set(replay) == {'r2r', 'rxr'}
                            and all(row['completed'] == row['expected'] for row in replay.values()))
            if full_ready and (args.full_only or (panel_ready and replay_ready)):
                return
            time.sleep(60)
            full, panels, replay = report(args.full_only, full)


if __name__ == '__main__':
    main()
