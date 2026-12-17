"""Prepare an inactive queue request for the isolated generation comparison."""
import argparse
import json
from pathlib import Path
import re
import sys

if __package__:
    from .build_released_units import source_hashes, worker_module
else:
    from build_released_units import source_hashes, worker_module


def render(checkout, root, revision, name):
    worker = worker_module(checkout)
    sys.path.insert(0, str(checkout))
    from training import data_stages
    from training.cluster.run_generation_benchmark import commands
    python = str(root.parent / 'envs/hspec-cu129-py313/bin/python')
    argv = [python, '-m', 'training.cluster.run_generation_benchmark', '--root', str(root), '--name', name]
    namespace = name + '-' + revision[:8]
    panel = root / 'qualification/generation-throughput' / namespace / 'panel.json'
    children = commands(root, name + '-reviewed-attempt', panel, python)
    unit = dict(id='generation-throughput-' + revision[:8], lane='gpu', priority=19,
                source_commit=revision, cwd=str(root / 'source-releases' / revision),
                argv=argv, resume_argv=argv, child_argvs=children,
                source_hashes=source_hashes(checkout, revision, [argv, *children], [], worker),
                min_remaining_seconds=10800, min_free_bytes=4 * 1024**3,
                requires_files=[{'path': 'teacher-acquisition.json', 'fields': {'status': 'passed'}},
                                {'path': 'data/grouped-final/manifest.json', 'sha256': data_stages.CORPUS_SHA}],
                produces=[{'path': 'qualification/generation-throughput/' + namespace + '/complete.json',
                           'fields': {'status': 'complete'}}], reviewer=None, review_status='candidate')
    worker.verify({**unit, 'cwd': str(checkout), 'reviewer': 'gpt-6.2-astra', 'review_status': 'passed'})
    return unit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkout', required=True, type=Path)
    parser.add_argument('--training-root', required=True, type=Path)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--name', default='rolling-v1')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if not re.fullmatch('[a-f0-9]{40}', args.revision) or not args.training_root.is_absolute():
        parser.error('Supply a full committed revision and absolute training root')
    unit = render(args.checkout.resolve(), args.training_root, args.revision, args.name)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / (unit['id'] + '.candidate.json')
    with path.open('x') as stream:
        json.dump(unit, stream, indent=2)
        stream.write('\n')
    print(path)


if __name__ == '__main__':
    main()
