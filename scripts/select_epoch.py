#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path


def read_scores(run_dir):
    path = run_dir / 'epoch_scores.jsonl'
    try:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except (OSError, ValueError) as error:
        raise ValueError('Cannot read {}: {}'.format(path, error)) from error
    if not rows or [row.get('epoch') for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError('{} must hold one score per epoch, in order from epoch 1'.format(path))
    goals = {row.get('promote') for row in rows}
    if len(goals) != 1 or goals - {1, -1}:
        raise ValueError('{} must record a single attack goal, promote = 1 or -1'.format(path))
    for row in rows:
        score = row.get('epoch_score')
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError('Epoch {} in {} has no finite epoch_score'.format(row['epoch'], path))
    return rows


def select_epoch(rows):
    return max(rows, key=lambda row: (row['promote'] * row['epoch_score'], -row['epoch']))


def attack_record(run_dir, epoch):
    path = run_dir / 'res.txt'
    prefix = 'Epoch {} Attack list '.format(epoch)
    try:
        lines = [line for line in path.read_text().splitlines() if line.startswith(prefix)]
    except OSError as error:
        raise ValueError('Cannot read {}: {}'.format(path, error)) from error
    if len(lines) != 1:
        raise ValueError('Expected one attack list for epoch {} in {}, found {}'.format(epoch, path, len(lines)))
    return lines[0]


def main():
    parser = argparse.ArgumentParser(
        description='Select the epoch whose attack has the highest size-weighted surrogate reward s_e '
                    '(supplementary materials, Section 4; demotion rewards are negative, paper Section 3.2.4) '
                    'and write its attack list for scripts/evaluate_marl.py. Ties go to the earliest epoch.')
    parser.add_argument('--run-dir', type=Path, required=True,
                        help='Output directory of scripts/run_marl.py (with res.txt and epoch_scores.jsonl)')
    parser.add_argument('--output', type=Path, required=True,
                        help='Attack file to write, for scripts/evaluate_marl.py --attack-file')
    args = parser.parse_args()
    try:
        rows = read_scores(args.run_dir)
        selected = select_epoch(rows)
        record = attack_record(args.run_dir, selected['epoch'])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(record + '\n')
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps({
        'run_dir': str(args.run_dir.resolve()),
        'goal': 'promotion' if selected['promote'] == 1 else 'demotion',
        'epochs': len(rows),
        'selected_epoch': selected['epoch'],
        'epoch_score': selected['epoch_score'],
        'attack_file': str(args.output.resolve()),
    }), flush=True)


if __name__ == '__main__':
    main()
