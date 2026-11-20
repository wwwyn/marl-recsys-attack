import argparse
import ast
import copy
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from surrogate_rec.data.data_loader import DataLoader
from surrogate_rec.trainers import WMFTrainer
from surrogate_rec.utils.utils import set_seed, stack_csrdata, tensor2sparse


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logdir', required=True, help='Directory for saved/res.txt')
    parser.add_argument('--config_file', default='surrogate_rec.evaluate_attack_args')
    parser.add_argument('--target_item_file', required=True)
    parser.add_argument('--attack_list_file', required=True, help='Directory with res.txt and optional rating.txt')
    parser.add_argument('--item_dic', required=True, help='JSON raw-token to one-based target-item ID mapping')
    parser.add_argument('--data_path', required=True, help='Directory containing train.csv and item2id.txt/user2id.txt')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--wmf_h', type=int, default=128)
    parser.add_argument('--batch_size', type=int, default=2048)
    parser.add_argument('--use_rating', type=int, choices=(0, 1), default=0)
    parser.add_argument('--metric_k', type=int, default=50)
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda, or a CUDA device such as cuda:0')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--user_dic', default=None)
    parser.add_argument('--n_fake', type=int, default=None)
    parser.add_argument('--output_dir', default=None)
    return parser


def read_profiles(path):
    entries = []
    with Path(path).open() as handle:
        for line in handle:
            if line.startswith('Attack list '):
                entries.append(ast.literal_eval(line[len('Attack list '):].strip()))
    if not entries:
        raise ValueError('{} contains no Attack list record'.format(path))
    profiles = entries[-1]
    if not isinstance(profiles, list) or not profiles or any(not isinstance(x, list) for x in profiles):
        raise ValueError('Attack list must be a nonempty list of profile lists')
    return profiles


def matrix_columns(item_dictionary, item2id):
    n_items = len(item_dictionary) - 1
    if len(item2id) != n_items:
        raise ValueError('item2id.txt lists {} items, but item_dic has {} non-padding items'
                         .format(len(item2id), n_items))
    lists_indices = all(item2id.get(str(j)) == j for j in range(n_items))
    if not lists_indices and any(item_dictionary.get(token) != column + 1 for token, column in item2id.items()):
        raise ValueError('item2id.txt must list 0..n-1 or the item tokens in item_dic order')
    return {token: idx - 1 for token, idx in item_dictionary.items() if isinstance(idx, int) and idx > 0}


def load_targets(path, item_dictionary, matrix_items):
    ids = list(item_dictionary.values())
    if any(type(idx) is not int or idx < 0 for idx in ids) or len(set(ids)) != len(ids):
        raise ValueError('item_dic must contain unique nonnegative integer IDs (0 is padding)')
    inverse = {idx: token for token, idx in item_dictionary.items() if idx > 0}
    groups = json.loads(Path(path).read_text())
    if not isinstance(groups, list) or not groups:
        raise ValueError('target_item_file must contain a nonempty list of groups')
    mapped = []
    for group in groups:
        if not isinstance(group, list) or not group:
            raise ValueError('Every target group must be a nonempty list')
        if any(type(idx) is not int or idx not in inverse for idx in group):
            raise ValueError('Target groups must use positive item_dic IDs')
        tokens = [inverse[idx] for idx in group]
        missing = set(tokens) - set(matrix_items)
        if missing:
            raise ValueError('Target tokens absent from surrogate item2id.txt: {}'.format(sorted(missing)))
        if len(set(tokens)) != len(tokens):
            raise ValueError('Target groups must not contain duplicate items')
        mapped.append([matrix_items[token] for token in tokens])
    return mapped


def main(config):
    output = Path(config.logdir) / 'saved'
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / 'res.txt'
    if result_path.exists():
        result_path.unlink()
    provenance_path = output / 'run.json'
    if provenance_path.exists():
        provenance_path.unlink()

    for key in ('epochs', 'wmf_h', 'batch_size', 'metric_k'):
        if getattr(config, key) <= 0:
            raise ValueError('{} must be positive'.format(key))
    torch.set_num_threads(1)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if config.device == 'auto' else config.device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('The released surrogate supports cpu and cuda devices')
    use_cuda = device.type == 'cuda'
    if use_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA was requested but is unavailable; use --device cpu')
        torch.cuda.set_device(device.index if device.index is not None else 0)
    set_seed(config.seed, use_cuda)

    item_dictionary = json.loads(Path(config.item_dic).read_text())
    if not isinstance(item_dictionary, dict):
        raise ValueError('item_dic must be a JSON object')
    data_loader = DataLoader(config.data_path)
    genuine_data = data_loader.load_train_data(use_rating=config.use_rating)
    item_columns = matrix_columns(item_dictionary, data_loader.item2id)
    targets = load_targets(config.target_item_file, item_dictionary, item_columns)
    profiles = read_profiles(Path(config.attack_list_file) / 'res.txt')
    if config.n_fake is not None and config.n_fake != len(profiles):
        raise ValueError('--n_fake does not match the number of supplied profiles')
    if len(targets) not in (1, len(profiles)):
        raise ValueError('Supply one shared target group or one group per fake profile')
    ratings = read_profiles(Path(config.attack_list_file) / 'rating.txt') if config.use_rating else None
    if ratings is not None and (len(ratings) != len(profiles) or any(len(r) != len(p) for r, p in zip(ratings, profiles))):
        raise ValueError('rating.txt must match the number and lengths of injected profiles')
    matrix = torch.zeros((len(profiles), data_loader.n_items), dtype=torch.float32)
    for i, profile in enumerate(profiles):
        for j, raw_token in enumerate(profile):
            token = str(raw_token)
            if token not in item_columns:
                raise ValueError('Injected item token {!r} is absent from item_dic'.format(token))
            value = float(ratings[i][j]) if ratings is not None else 1.0
            if not np.isfinite(value) or not 1 <= value <= 5:
                raise ValueError('Explicit ratings must be finite values in [1, 5]')
            matrix[i, item_columns[token]] = value
    train_data = stack_csrdata(genuine_data, tensor2sparse(matrix))

    settings = importlib.import_module(config.config_file)
    victim_settings = settings.attack_eval_args['victims']
    if len(victim_settings) != 1:
        raise ValueError('The reward runner expects exactly one WMF surrogate configuration')
    resolved = copy.deepcopy(victim_settings[0])
    if resolved['model']['trainer_class'] is not WMFTrainer:
        raise ValueError('This reward runner supports the bundled WMFTrainer')
    resolved.update(use_cuda=use_cuda, device=str(device), seed=config.seed, epochs=config.epochs,
                    batch_size=config.batch_size, output_dir=str(output.parent))
    resolved['model']['hidden_dims'] = [config.wmf_h]
    trainer = WMFTrainer(n_users=train_data.shape[0], n_items=data_loader.n_items,
                         args=SimpleNamespace(**resolved))
    trainer.fit(train_data, genuine_data)
    results = trainer.validate_retrain(train_data, genuine_data, targets, len(profiles), config.metric_k)
    if not results or not all(np.isfinite(value) for value in results.values()):
        raise RuntimeError('Surrogate produced empty or nonfinite reward metrics')
    metadata_settings = {key: value for key, value in resolved.items() if key not in ('metrics', 'model')}
    metadata_settings['model'] = {key: value for key, value in resolved['model'].items() if key != 'trainer_class'}
    metadata = {'arguments': vars(config), 'resolved_settings': metadata_settings,
                'n_genuine_users': genuine_data.shape[0], 'n_items': data_loader.n_items,
                'n_fake_users': len(profiles), 'metric_k': config.metric_k,
                'device': str(device), 'torch_version': torch.__version__,
                'results': results}
    provenance_path.write_text(json.dumps(metadata, indent=2) + '\n')
    temporary = result_path.with_suffix('.tmp')
    temporary.write_text(repr(results) + '\n')
    os.replace(str(temporary), str(result_path))
    return results


if __name__ == '__main__':
    main(build_parser().parse_args())
