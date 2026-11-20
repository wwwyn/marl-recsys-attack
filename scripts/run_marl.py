#!/usr/bin/env python3
import argparse
import importlib
import json
import os
from pathlib import Path
import pickle
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MANIFEST = ROOT / 'configs/tables_3_12.json'
DATASET_PATH = 'processed/{}-dataset.pth'
INPUT_KEYS = ('item_dic_path', 'behavior_model_path', 'target_item_file',
              'train_cluster_file', 'surrogate_data_path')


def item_mapping(mapping):
    return {str(token): int(index) for token, index in mapping.items()}


def dataset_item_mapping(dataset_path):
    bundle = ROOT / 'third_party/target_recommenders'
    sys.path.insert(0, str(bundle))
    try:
        recbole = importlib.import_module('recbole')
        if bundle not in Path(recbole.__file__).resolve().parents:
            raise ValueError('A different RecBole is already installed or imported; use the bundled one')
        with Path(dataset_path).open('rb') as handle:
            dataset = pickle.load(handle)
    except Exception as error:
        raise ValueError('Cannot read the dataset pickle {}: {}. Install requirements.txt '
                         'and use the bundled RecBole.'.format(dataset_path, error)) from error
    finally:
        sys.path.remove(str(bundle))
    return item_mapping(dataset.field2token_id[dataset.iid_field])


def resolve_inputs(manifest, profile, source_root):
    if 'dataset' not in manifest:
        raise ValueError('The profiles file must name its RecBole dataset in "dataset"')
    dataset = manifest['dataset']
    inputs = {'save_data_path': (source_root / DATASET_PATH.format(dataset)).resolve()}
    for key, record in profile['source_inputs'].items():
        path = (source_root / record['path']).resolve()
        for relative in record.get('files') or ['']:
            actual = path / relative if relative else path
            if not actual.is_file():
                raise ValueError('Input is missing: {}'.format(actual))
        inputs[key] = path
    if item_mapping(json.loads(inputs['item_dic_path'].read_text())) != dataset_item_mapping(inputs['save_data_path']):
        raise ValueError('Dataset item-token IDs differ from {}; use the dataset and item_dic '
                         'of the same split'.format(inputs['item_dic_path']))
    return {key: str(value) for key, value in inputs.items()}


def build_command(profile, inputs, output, seed, device='cuda'):
    parameters = dict(profile['parameters'], **{key: inputs[key] for key in INPUT_KEYS})
    parameters.update(log_name=str(output), seed=seed, device=device, shell_name='implicit_wmf')
    entry = ROOT / 'multi_main.py'
    if not entry.is_file():
        raise FileNotFoundError(entry)
    command = [sys.executable, str(entry)]
    for key, value in parameters.items():
        if value is not None:
            command.extend(['--' + key, str(value)])
    from multi_utils import parse_args
    parse_args(command[2:])
    return command, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profiles', type=Path, default=MANIFEST)
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--profile')
    parser.add_argument('--source-root', type=Path, help='Source root: raw/, processed/, target_items/, train_clusters/, surrogate/ (see README.md)')
    parser.add_argument('--behavior-checkpoint', type=Path, help='policy_best.pth written by pretrain_behavior.py')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--dry-run', action='store_true', help='Check inputs and print the full command without training')
    args = parser.parse_args()
    manifest = json.loads(args.profiles.read_text())
    if args.list:
        for name, profile in manifest['profiles'].items():
            print('{}: {} {}, Tables {}'.format(name, profile['goal'], profile['target_group'], profile['tables']))
        return
    for key in ('profile', 'source_root', 'behavior_checkpoint', 'seed', 'output_dir'):
        if getattr(args, key) is None:
            parser.error('--{} is required'.format(key.replace('_', '-')))
    try:
        if args.profile not in manifest['profiles']:
            raise ValueError('Unknown profile; use --list')
        profile = manifest['profiles'][args.profile]
        if not args.behavior_checkpoint.is_file():
            raise ValueError('--behavior-checkpoint must be an existing trained model')
        inputs = resolve_inputs(manifest, profile, args.source_root)
        inputs['behavior_model_path'] = str(args.behavior_checkpoint.resolve())
        output = args.output_dir.resolve()
        command, cwd = build_command(profile, inputs, output, args.seed, args.device)
        print(shlex.join(command), flush=True)
        if args.dry_run:
            return
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise ValueError('Output directory must be empty; use a separate directory for each seed')
        output.mkdir(parents=True, exist_ok=True)
        record = {'profile': args.profile, 'tables': profile['tables'], 'seed': args.seed, 'command': command}
        (output / 'launch.json').write_text(json.dumps(record, indent=2) + '\n')
        environment = dict(os.environ, PYTHONHASHSEED=str(args.seed))
        environment.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        with (output / 'console.log').open('w') as handle:
            subprocess.run(command, cwd=str(cwd), env=environment, stdout=handle,
                           stderr=subprocess.STDOUT, check=True)
        print('Completed: {} (per-epoch attack profiles: {})'.format(output, output / 'res.txt'), flush=True)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
