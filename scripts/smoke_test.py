#!/usr/bin/env python3
import argparse
import ast
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ROOT / 'configs/simulated.json'


def run(name, arguments, work_dir):
    command = [sys.executable] + [str(argument) for argument in arguments]
    print('[{}] {}'.format(name, ' '.join(command[1:])), flush=True)
    with (work_dir / 'commands.txt').open('a') as handle:
        handle.write(' '.join(command) + '\n')
    started = time.monotonic()
    with (work_dir / (name + '.log')).open('w') as log:
        result = subprocess.run(command, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        sys.exit('{} failed; see {}'.format(name, work_dir / (name + '.log')))
    print('    done in {:.0f} s'.format(time.monotonic() - started), flush=True)


def verify_epoch_scores(marl_dir, profile, seed, attack_records):
    epochs = profile['parameters']['max_epoch']
    scores = [json.loads(line) for line in (marl_dir / 'epoch_scores.jsonl').read_text().splitlines() if line.strip()]
    if len(scores) != epochs or [row['epoch'] for row in scores] != list(range(1, epochs + 1)):
        raise ValueError('Expected exactly one epoch score per epoch, in order')
    if any(path.suffix in ('.pth', '.pt') for path in marl_dir.rglob('*') if path.is_file()):
        raise ValueError('The attacker run must not write model checkpoints')
    groups = json.loads((marl_dir / 'target_items.json').read_text())
    counts = [len(group) for group in groups]
    total = sum(counts)
    if len(groups) != profile['parameters']['agn_num'] or not all(counts):
        raise ValueError('Expected one nonempty target group per agent')
    required = {'epoch', 'seed', 'promote', 'metric_k', 'metric_scale', 'epoch_score',
                'target_count', 'agents', 'budgets', 'attack_file', 'result_file',
                'provenance_file', 'console_log'}

    def check_number(actual, expected, field):
        if (isinstance(actual, bool) or not isinstance(actual, (int, float)) or
                not math.isfinite(actual) or not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12)):
            raise ValueError('Epoch score has incorrect {}: {} != {}'.format(field, actual, expected))

    for row in scores:
        epoch = row['epoch']
        if not required <= row.keys() or row.keys() - required - {'rating_file'}:
            raise ValueError('Unexpected epoch score fields, including possible checkpoint metadata')
        if (row['seed'] != seed or row['promote'] != profile['parameters']['promote'] or
                row['metric_k'] != 50 or row['metric_scale'] != 1 or row['target_count'] != total):
            raise ValueError('Incorrect epoch score seed, goal, metric settings, or target count')
        paths = {}
        for field in ('attack_file', 'result_file', 'provenance_file', 'console_log', 'rating_file'):
            if field in row:
                path = Path(row[field])
                paths[field] = path if path.is_absolute() else marl_dir / path
                if not paths[field].is_file():
                    raise ValueError('Missing epoch artifact: {}'.format(paths[field]))
        prefix = 'Epoch {} Attack list '.format(epoch)
        generated = [line[len(prefix):] for line in attack_records if line.startswith(prefix)]
        evaluated = [line[len('Attack list '):] for line in paths['attack_file'].read_text().splitlines()
                     if line.startswith('Attack list ')]
        if len(generated) != 1 or len(evaluated) != 1 or ast.literal_eval(generated[0]) != ast.literal_eval(evaluated[0]):
            raise ValueError('Epoch {} score does not reference its generated attack'.format(epoch))
        attack = ast.literal_eval(evaluated[0])
        if len(attack) != len(groups) or row['budgets'] != [len(items) for items in attack]:
            raise ValueError('Epoch {} budgets do not match the evaluated attack'.format(epoch))
        if sum(row['budgets']) != profile['parameters']['total_time_budget']:
            raise ValueError('Epoch {} attack does not use the configured budget'.format(epoch))
        raw = ast.literal_eval(paths['result_file'].read_text().strip())
        if len(row['agents']) != len(groups):
            raise ValueError('Expected one score entry per agent')
        recomputed = 0.0
        for agent, (entry, count) in enumerate(zip(row['agents'], counts)):
            if entry['agent'] != agent or entry['target_count'] != count:
                raise ValueError('Incorrect epoch score agent identity or target count')
            hr, ndcg = raw['agn@{}hit@50'.format(agent)], raw['agn@{}ndcg@50'.format(agent)]
            if not all(isinstance(value, (int, float)) and not isinstance(value, bool) and
                       math.isfinite(value) and 0 <= value <= 1 for value in (hr, ndcg)):
                raise ValueError('Surrogate result has invalid raw metrics')
            weight, reward = count / total, hr + ndcg
            for field, expected in (('weight', weight), ('hr@50', hr), ('ndcg@50', ndcg), ('reward', reward)):
                check_number(entry[field], expected, field)
            recomputed += weight * reward
        check_number(row['epoch_score'], recomputed, 'epoch_score')
    print('    verified {} epoch scores against surrogate results and generated attacks'.format(epochs), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, default=ROOT / 'runs/smoke_test')
    parser.add_argument('--profile', default='sim_pro_cold', help='A profile in configs/simulated.json')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--pretrain-epochs', type=int, default=3)
    parser.add_argument('--target-epochs', type=int, default=2,
                        help='Training epochs of each target recommender')
    args = parser.parse_args()
    work = args.work_dir.resolve()
    if work.exists() and any(work.iterdir()):
        parser.error('--work-dir must be new or empty: {}'.format(work))
    work.mkdir(parents=True, exist_ok=True)
    profile = json.loads(PROFILES.read_text())['profiles'][args.profile]
    started = time.monotonic()

    run('1_build_source_root', ['scripts/build_source_root.py', '--dataset', 'sample_data',
                                '--click-file', 'data/simulated/sample_data/sample_data.inter',
                                '--profiles', PROFILES, '--n-targets', 20, '--output-root', work / 'source'], work)
    run('2_export_behavior_data', ['scripts/export_behavior_data.py', '--split-dataset',
                                   work / 'source/processed/sample_data-split.pkl',
                                   '--feedback', 'implicit', '--output-dir', work / 'behavior_data'], work)
    run('3_pretrain_behavior', ['pretrain_behavior.py', '--data', work / 'behavior_data',
                                '--feedback', 'implicit', '--output-dir', work / 'behavior',
                                '--epochs', args.pretrain_epochs, '--seed', args.seed, '--device', args.device], work)
    run('4_run_marl', ['scripts/run_marl.py', '--profiles', PROFILES, '--profile', args.profile,
                       '--source-root', work / 'source', '--behavior-checkpoint', work / 'behavior/policy_best.pth',
                       '--seed', args.seed, '--device', args.device, '--output-dir', work / 'marl'], work)
    epochs = profile['parameters']['max_epoch']
    records = [line for line in (work / 'marl/res.txt').read_text().splitlines() if 'Attack list' in line]
    if len(records) != epochs:
        sys.exit('Expected one attack record per epoch, {} in all, in {}'.format(epochs, work / 'marl/res.txt'))
    try:
        verify_epoch_scores(work / 'marl', profile, args.seed, records)
    except (ValueError, OSError, KeyError, TypeError, SyntaxError) as error:
        sys.exit('Epoch artifact verification failed: {}'.format(error))
    run('5_select_epoch', ['scripts/select_epoch.py', '--run-dir', work / 'marl',
                           '--output', work / 'attack_list.txt'], work)
    selected = int((work / 'attack_list.txt').read_text().split()[1])
    run('6_evaluate_marl', ['scripts/evaluate_marl.py', '--profiles', PROFILES, '--profile', args.profile,
                            '--source-root', work / 'source', '--attack-file', work / 'attack_list.txt',
                            '--seed', args.seed, '--target-epochs', args.target_epochs,
                            '--output-dir', work / 'evaluation'], work)

    rows = list(csv.DictReader((work / 'evaluation/per_seed_rows.csv').open()))
    if len(rows) != 5:
        sys.exit('Expected 5 evaluation rows')
    for row in rows:
        if not all(math.isfinite(float(row[key])) for key in ('hit@100', 'ndcg@100')):
            sys.exit('Non-finite target metric for {}'.format(row['model']))
    print('\nTarget recommenders under the epoch-{} attack ({}, x100):'.format(selected, args.profile))
    for row in rows:
        print('  {:9s} HR@100 {:8.3f}  NDCG@100 {:8.3f}'.format(
            row['model'], 100 * float(row['hit@100']), 100 * float(row['ndcg@100'])))
    print('PASS in {:.1f} min; outputs in {}'.format((time.monotonic() - started) / 60, work))


if __name__ == '__main__':
    main()
