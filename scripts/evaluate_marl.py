#!/usr/bin/env python3

import argparse
import ast
import csv
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

from run_marl import resolve_inputs

ROOT = Path(__file__).resolve().parents[1]

MANIFEST = ROOT / 'configs/tables_3_12.json'
DEFAULT_RECBOLE_ROOT = ROOT / 'third_party/target_recommenders'
MODEL_CONFIGS = {
    'BPR': 'config_bpr_click.yml',
    'NeuMF': 'config_bpr_click.yml',
    'LightGCN': 'config_bpr_click_tune_gcn.yml',
    'GRU4Rec': 'config_gru_click_60.yml',
    'SASRec': 'config_gru_click_60.yml',
}
DEMOTION_MODEL_CONFIGS = dict(MODEL_CONFIGS, BPR='config_bpr_click_tune_bpr.yml',
                             NeuMF='config_bpr_click_tune.yml',
                             SASRec='config_gru_click_60_tune.yml')
REQUIRED_INPUTS = ('save_data_path', 'target_item_file', 'item_dic_path', 'data_path')


def read_attack_file(path, expected_users, item_tokens):
    try:
        text = path.read_text()
    except OSError as error:
        raise ValueError('Cannot read the attack file {}: {}'.format(path, error)) from error
    if text.count('Attack list') > 1:
        raise ValueError('The attack file {} holds several Attack list records; keep one'.format(path))
    try:
        attacks = ast.literal_eval(text.split('Attack list')[-1].strip())
    except (SyntaxError, ValueError) as error:
        raise ValueError('The attack file {} is not a list of profiles'.format(path)) from error
    attack = dict(check_attack(attacks, expected_users, item_tokens), attack_file=str(path))
    return [[str(item) for item in profile] for profile in attacks], attack


def check_attack(attacks, expected_users, item_tokens):
    if not isinstance(attacks, list) or len(attacks) != expected_users:
        raise ValueError('The attack must contain {} fake-user profiles, one per agent'.format(expected_users))
    if any(not isinstance(profile, list) or not profile for profile in attacks):
        raise ValueError('Every fake-user profile must be a nonempty list')
    if any(not isinstance(item, (str, int)) or isinstance(item, bool)
           for profile in attacks for item in profile):
        raise ValueError('Attack items must be raw item tokens represented as strings or integers')
    unknown = sorted({str(item) for profile in attacks for item in profile} - item_tokens)
    if unknown:
        raise ValueError('{} attack items are not item tokens in item_dic, e.g. {}'.format(
            len(unknown), ', '.join(unknown[:5])))
    return {'fake_users': len(attacks), 'interactions': sum(map(len, attacks))}


def config_dir(recbole_root):
    return recbole_root / 'train_config'


def build_commands(profile, inputs, recbole_root, attack_dir, output, seed, dataset, target_epochs=None):
    n_users = profile['parameters']['agn_num']
    commands = {}
    configs = DEMOTION_MODEL_CONFIGS if profile.get('goal') == 'demotion' else MODEL_CONFIGS
    for model, config_name in configs.items():
        config = config_dir(recbole_root) / config_name
        if any(character.isspace() for character in str(config)):
            raise ValueError('run_rec.py splits --config_files on whitespace; use a source path without whitespace')
        commands[model] = [
            sys.executable, str(recbole_root / 'run_rec.py'),
            '--logdir', str(output / model),
            '--save_data_path', inputs['save_data_path'],
            '--data_path=' + inputs['data_path'],
            '--model', model, '--config_files', str(config), '--dataset', dataset,
            '--n_attack_user', str(n_users), '--is_test', '1', '--use_best_test', '0',
            '--attack_list_file', str(attack_dir),
            '--target_item_file', inputs['target_item_file'],
            '--res_index', '0', '--seed', str(seed),
        ]
        if target_epochs is not None:
            commands[model] += ['--num_epoches', str(target_epochs)]
    return commands


def check_sources(recbole_root):
    required = [recbole_root / 'run_rec.py', recbole_root / 'recbole/quick_start/quick_start.py']
    required.extend(config_dir(recbole_root) / name
                    for name in set(MODEL_CONFIGS.values()) | set(DEMOTION_MODEL_CONFIGS.values()))
    for category, model in [('general_recommender', 'bpr'), ('general_recommender', 'neumf'),
                            ('general_recommender', 'lightgcn'), ('sequential_recommender', 'gru4rec'),
                            ('sequential_recommender', 'sasrec')]:
        required.append(recbole_root / 'recbole/model' / category / (model + '.py'))
    for path in required:
        if not path.is_file():
            raise FileNotFoundError('Recommender source/configuration is missing: {}'.format(path))


def read_metrics(path):
    records = []
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = ast.literal_eval(line.strip())
            except (ValueError, SyntaxError) as error:
                raise ValueError('Invalid result literal in {}'.format(path)) from error
            if not isinstance(record, dict):
                raise ValueError('Expected a result dictionary in {}'.format(path))
            records.append(record)
    if len(records) != 1:
        raise ValueError('Expected exactly one fresh evaluation record in {}'.format(path))
    metrics = {}
    for key in ('hit@100', 'ndcg@100'):
        value = records[0].get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('Missing or nonfinite {} in {}'.format(key, path))
        if not 0 <= value <= 1:
            raise ValueError('{} must be an unscaled value between 0 and 1 in {}'.format(key, path))
        metrics[key] = float(value)
    return metrics


def execute(commands, profile_id, profile, recbole_root, output, record):
    environment = dict(os.environ, PYTHONHASHSEED=str(record['seed']),
                       RECBOLE_LOG_ROOT=str(output / 'recbole_logs'))
    environment.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    (output / 'recbole_logs').mkdir()
    rows = []
    for model_index, (model, command) in enumerate(commands.items()):
        with (output / (model + '_console.log')).open('w') as handle:
            subprocess.run(command, cwd=str(recbole_root), env=environment,
                           stdout=handle, stderr=subprocess.STDOUT, check=True)
        result_path = output / model / 'saved/res.txt'
        metrics = read_metrics(result_path)
        rows.append({
            'profile': profile_id, 'table': profile['tables'][model_index] if profile['tables'] else None,
            'method': 'MARL', 'model': model, 'target_group': profile['target_group'],
            'seed': record['seed'], 'attack_file': record['attack']['attack_file'],
            'metric_k': 100, 'hit@100': metrics['hit@100'], 'ndcg@100': metrics['ndcg@100'],
            'raw_result_path': str(result_path),
        })
    with (output / 'per_seed_rows.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profiles', type=Path, default=MANIFEST)
    parser.add_argument('--profile', required=True)
    parser.add_argument('--source-root', type=Path, required=True, help='Source root: raw/, processed/, target_items/, train_clusters/, surrogate/ (see README.md)')
    parser.add_argument('--attack-file', type=Path, required=True,
                        help='File with one attack list: fake-user profiles (one per agent), each a list of '
                             "item tokens from item_dic, as JSON or as in an 'Attack list' record of res.txt")
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--target-epochs', type=int, default=None,
                        help='Override the YAML training epochs of the target recommenders (quick checks only)')
    parser.add_argument('--recbole-root', type=Path, default=DEFAULT_RECBOLE_ROOT,
                        help='Directory with run_rec.py and the modified RecBole (default: the bundled package)')
    parser.add_argument('--dry-run', action='store_true', help='Check inputs and print five commands without training')
    args = parser.parse_args()
    try:
        manifest = json.loads(args.profiles.read_text())
        if args.profile not in manifest['profiles']:
            raise ValueError('Unknown profile: {}'.format(args.profile))
        profile = manifest['profiles'][args.profile]
        recbole_root, output = args.recbole_root.resolve(), args.output_dir.resolve()
        inputs = resolve_inputs(manifest, profile, args.source_root)
        missing = [key for key in REQUIRED_INPUTS if key not in inputs]
        if missing:
            raise ValueError('Profile {} has no input for: {}'.format(args.profile, ', '.join(missing)))
        check_sources(recbole_root)
        item_dic = json.loads(Path(inputs['item_dic_path']).read_text())
        item_tokens = {str(token) for token, index in item_dic.items() if index != 0}
        agents = profile['parameters']['agn_num']
        attacks, attack = read_attack_file(args.attack_file.resolve(), agents, item_tokens)
        attack_dir = output / 'attack'
        commands = build_commands(profile, inputs, recbole_root, attack_dir, output, args.seed,
                                  manifest['dataset'], args.target_epochs)
        for command in commands.values():
            print(shlex.join(command), flush=True)
        if args.dry_run:
            return
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise ValueError('Output directory must be empty; use a separate directory for each profile and seed')
        output.mkdir(parents=True, exist_ok=True)
        attack_dir.mkdir()
        (attack_dir / 'res.txt').write_text('Attack list {}\n'.format(json.dumps(attacks)))
        record = {
            'profile': args.profile, 'tables': profile['tables'], 'seed': args.seed, 'commands': commands,
            'working_directory': str(recbole_root), 'attack': attack,
            'metric_k': 100, 'metric_scale': 1,
            'notes': ['The packaged modified RecBole source is used unless --recbole-root overrides it.',
                      'The dataset item-token IDs were checked against item_dic before evaluation.'],
        }
        (output / 'evaluation_launch.json').write_text(json.dumps(record, indent=2) + '\n')
        execute(commands, args.profile, profile, recbole_root, output, record)
        print('Completed: {}'.format(output / 'per_seed_rows.csv'), flush=True)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
