"""Measure three generation schedules sequentially on one allocated GPU."""
import argparse
from collections import defaultdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import uuid

from .. import benchmark_generation as benchmark
from ..data_stages import verify_corpus, write_receipt
from ..regenerate_turns import sha_file
from .run_released_queue import pinned_environment, run_child, terminate


def select_panel(source, size=256):
    """Allocate a proportional sample across the frozen source and prompt-length cells."""
    cells = defaultdict(list)
    with source.open() as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            if row['split'] != 'train' or row['id'] != row['conversation_id']:
                raise ValueError('The throughput panel requires registered training conversations')
            cell = (row['source'], row['prompt_length_bin'])
            turns = sum(t['from'] in {'gpt', 'assistant'} for t in row['original_conversations'])
            rank = hashlib.sha256(('generation-throughput-42:' + row['id']).encode()).hexdigest()
            cells[cell].append((rank, index, row['id'], turns))
    total = sum(map(len, cells.values()))
    if total < size:
        raise ValueError('The source is smaller than the requested panel')
    quotas = {cell: size * len(rows) // total for cell, rows in cells.items()}
    remainder = sorted(cells, key=lambda c: (-(size * len(cells[c]) % total), c))
    for cell in remainder[:size - sum(quotas.values())]:
        quotas[cell] += 1
    chosen, counts = [], []
    for cell, rows in sorted(cells.items()):
        selected = sorted(rows)[:quotas[cell]]
        chosen.extend(selected)
        counts.append(dict(source=cell[0], prompt_length_bin=cell[1], population=len(rows),
                           selected=len(selected), population_multi_turn=sum(r[3] > 1 for r in rows),
                           selected_multi_turn=sum(r[3] > 1 for r in selected)))
    panel = [[r[1], r[2]] for r in sorted(chosen, key=lambda r: r[1])]
    return panel, dict(method='proportional-source-length-sha256-42', population=total,
                       selected=len(panel), cells=counts, input_sha256=sha_file(source))


def commands(root, trial, panel, python):
    base = [str(python), '-m', 'training.benchmark_generation', '--root', str(root), '--trial', trial]
    return [base + ['--arm', arm, '--panel', str(panel)] for arm in benchmark.ARMS] + [base + ['--compare']]


def run(args):
    source = Path(__file__).resolve().parents[2]
    env = pinned_environment(source)
    root = args.root.resolve()
    output = root / 'qualification/generation-throughput' / (args.name + '-' + source.name[:8])
    output.mkdir(parents=True, exist_ok=True)
    stop = {'signal': None, 'child': None}
    def interrupted(signum, frame):
        stop['signal'] = signum
        terminate(stop['child'])
    for sig in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
        signal.signal(sig, interrupted)
    lease = [int(env['HPML_WORK_LEASE_FD'])] if 'HPML_WORK_LEASE_FD' in env else []
    with (output / 'sequence.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lease.append(lock.fileno())
        receipt = output / 'complete.json'
        if receipt.exists():
            saved = json.loads(receipt.read_bytes())
            if (saved['source_commit'] != source.name
                    or sha_file(root / saved['comparison']) != saved['comparison_sha256']
                    or sha_file(output / 'panel.json') != saved['panel_sha256']
                    or sha_file(output / 'panel-counts.json') != saved['panel_inventory_sha256']):
                raise ValueError('The completed throughput comparison changed')
            return 0
        verify_corpus(root)
        panel, inventory = select_panel(root / 'data/grouped-final/train-10k.jsonl')
        panel_file = output / 'panel.json'
        write_receipt(panel_file, panel)
        write_receipt(output / 'panel-counts.json', inventory)
        # Each retry gets fresh timings; interrupted arms remain available for inspection.
        trial = args.name + '-' + uuid.uuid4().hex[:12]
        for command in commands(root, trial, panel_file, sys.executable):
            result = run_child(command, env, lease, stop)
            if result:
                return result
        comparison = root / 'qualification/generation-throughput' / trial / 'comparison.json'
        report = json.loads(comparison.read_bytes())
        passed = all(item['structural_checks_passed'] for item in report['comparisons_to_fixed16'].values())
        write_receipt(receipt, dict(status='complete', source_commit=source.name,
                      structural_checks_passed=passed, comparison=str(comparison.relative_to(root)),
                      comparison_sha256=sha_file(comparison), panel_sha256=sha_file(panel_file),
                      panel_inventory_sha256=sha_file(output / 'panel-counts.json')))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--name', required=True)
    args = parser.parse_args()
    if not args.name.replace('-', '').isalnum() or len(args.name) > 50:
        parser.error('Use an alphanumeric comparison name of at most 50 characters')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
