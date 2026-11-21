#!/usr/bin/env python3
"""Verify the evaluation data and the Qwen3.5-4B base model against configs/eval/checksums.json.

    data/
      datasets/r2r/val_unseen/val_unseen.json.gz
      datasets/rxr/val_unseen/val_unseen_guide.json.gz, val_unseen_guide_gt.json.gz
      scene_datasets/mp3d/<scene>/<scene>.glb, <scene>.navmesh   (the 11 val_unseen scenes)
    checkpoints/Qwen3.5-4B/   processor and configuration files of the base model

The data layout is the one of JanusVLN (https://github.com/MIV-XJTU/JanusVLN); see its data
preparation instructions. Runs with any Python >= 3.9 and only the standard library.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKSUMS = json.loads((ROOT / 'configs/eval/checksums.json').read_text())


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(16 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def verify(path, expected):
    if not path.is_file():
        return f'missing: {path}'
    actual = sha256(path)
    return None if actual == expected else f'checksum mismatch: {path} ({actual})'


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--data-root', default=str(ROOT / 'data'))
    p.add_argument('--base-model', default=str(ROOT / 'checkpoints' / 'Qwen3.5-4B'))
    p.add_argument('--skip-rxr', action='store_true', help='Check the R2R-CE files only')
    p.add_argument('--skip-base-model', action='store_true', help='Check the data only')
    args = p.parse_args()
    data_root = Path(args.data_root).resolve()
    base_model = Path(args.base_model).resolve()

    expected = {data_root / rel: sha for rel, sha in CHECKSUMS['scenes'].items()}
    for rel, sha in CHECKSUMS['annotations'].items():
        if not (args.skip_rxr and rel.startswith('datasets/rxr/')):
            expected[data_root / rel] = sha
    if not args.skip_base_model:
        expected.update({base_model / name: sha for name, sha in CHECKSUMS['base_model']['files'].items()})

    problems = []
    for path, sha in sorted(expected.items()):
        problem = verify(path, sha)
        if problem:
            problems.append(problem)
    for problem in problems:
        print('ERROR', problem)
    if problems:
        sys.exit(f'{len(problems)} problem(s); the inputs must match the files used for the reported results')
    print(f'verified {len(expected)} files')


if __name__ == '__main__':
    main()
