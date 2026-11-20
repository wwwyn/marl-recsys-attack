#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from behavior_data import SPLITS, export_behavior_files, load_behavior_data

TARGETS = ROOT / 'third_party/target_recommenders'
MF_CONFIG = TARGETS / 'train_config/config_mf_implicit.yml'
BUNDLED = ROOT / 'data/simulated'
SIMULATED = ('sample_data', BUNDLED / 'sample_data/sample_data.inter', ROOT / 'configs/simulated.json')
LIST_DIRS = ('target_items', 'train_clusters')
SPLIT_FILES = ['manifest.json', 'item_mapping.json'] + [name + '.npz' for name in SPLITS]
GROUP_ORDER = ('cold', 'med', 'pop')
FREQUENT = 15
KMEANS_SEED = 47


def build_dataset(data_root, output_root, dataset):
    sys.path.insert(0, str(TARGETS))
    argv, sys.argv = sys.argv, sys.argv[:1]
    try:
        from recbole.config import Config
        from recbole.data import create_dataset
        from recbole.utils import init_seed
        processed = output_root / 'processed'
        processed.mkdir(parents=True)
        config = Config(model='GRU4Rec', dataset=dataset,
                        config_file_list=[str(TARGETS / 'train_config/config_gru_click_60.yml')],
                        config_dict={'data_path': str(data_root), 'checkpoint_dir': str(processed),
                                     'MAX_ITEM_LIST_LENGTH': 20, 'use_gpu': False})
    finally:
        sys.argv = argv
    init_seed(config['seed'], config['reproducibility'])
    data = create_dataset(config)
    data.save()
    item_ids = np.asarray(data.inter_feat['item_id'])
    split = data.build()
    with (output_root / split_pickle(dataset)).open('wb') as handle:
        pickle.dump(split, handle)
    train = split[0].inter_feat
    examples = np.asarray(train['user_id']), np.asarray(train['item_id'])
    token2id = {str(token): int(index) for token, index in data.field2token_id['item_id'].items()}
    (processed / 'item_dic.json').write_text(json.dumps(token2id))
    return item_ids, examples, len(token2id) - 1, data.user_num - 1


def split_pickle(dataset):
    return 'processed/{}-split.pkl'.format(dataset)


def train_item_embeddings(output_root, dataset):
    logdir = output_root / 'mf'
    logdir.mkdir()
    if any(character.isspace() for character in str(MF_CONFIG)):
        raise ValueError('run_rec.py splits --config_files on spaces; use a checkout path without whitespace')
    command = [sys.executable, str(TARGETS / 'run_rec.py'), '--logdir', str(logdir),
               '--save_data_path', str(output_root / 'processed/{}-dataset.pth'.format(dataset)),
               '--data_path=' + str((output_root / 'raw').resolve()),
               '--model', 'MFImplicit', '--config_files', str(MF_CONFIG), '--dataset', dataset,
               '--n_attack_user', '0', '--is_test', '0', '--only_train', '1']
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    with (logdir / 'console.log').open('w') as log:
        result = subprocess.run(command, cwd=str(logdir), env=environment, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError('MF training failed; see {}'.format(logdir / 'console.log'))
    return np.asarray(json.loads((logdir / 'saved/item_embed').read_text()), dtype=float)


def kmeans_groups(items, n_groups, embeddings):
    from sklearn.cluster import KMeans
    items = [int(item) for item in items]
    if len(items) < n_groups:
        raise ValueError('Cannot split {} items into {} groups'.format(len(items), n_groups))
    labels = KMeans(n_clusters=n_groups, random_state=KMEANS_SEED, n_init=10).fit(embeddings[items]).labels_
    groups = [[] for _ in range(n_groups)]
    for item, label in zip(items, labels):
        groups[label].append(item)
    if not all(groups):
        raise ValueError('K-means left a group empty: the embeddings of {} items have fewer than {} distinct '
                         'points'.format(len(items), n_groups))
    return groups


def same_split(first, second):
    for name in SPLITS:
        a, b = first[name].arrays, second[name].arrays
        if a.keys() != b.keys() or any(a[k].dtype != b[k].dtype or not np.array_equal(a[k], b[k]) for k in a):
            return False
    return True


def check_bundled(source_root):
    stale, regrouped = [], []
    for folder in LIST_DIRS:
        generated, bundled = source_root / folder, BUNDLED / folder
        names = sorted(path.name for path in generated.glob('*.json'))
        if sorted(path.name for path in bundled.glob('*.json')) != names:
            stale.append('{} (expected exactly {})'.format(bundled, ', '.join(names)))
            continue
        for name in names:
            new, old = (json.loads((directory / name).read_text()) for directory in (generated, bundled))
            if new == old:
                continue
            same_items = len(new) == len(old) and sorted(i for g in new for i in g) == sorted(i for g in old for i in g)
            (regrouped if same_items else stale).append(str(bundled / name))
    with tempfile.TemporaryDirectory() as scratch:
        export_behavior_files(source_root / split_pickle(SIMULATED[0]), None, Path(scratch) / 'split', explicit=False)
        generated, generated_mapping, _ = load_behavior_data(Path(scratch) / 'split', explicit=False)
    try:
        bundled, bundled_mapping, _ = load_behavior_data(BUNDLED / 'split', explicit=False)
    except (OSError, ValueError) as error:
        return stale + ['{} ({})'.format(BUNDLED / 'split', error)], regrouped
    if bundled_mapping != generated_mapping or not same_split(generated, bundled):
        stale.append(str(BUNDLED / 'split'))
    return stale, regrouped


def write_bundled(source_root):
    for folder in LIST_DIRS:
        bundled = BUNDLED / folder
        bundled.mkdir(parents=True, exist_ok=True)
        for path in bundled.glob('implicit_*.json'):
            path.unlink()
        for path in sorted((source_root / folder).glob('*.json')):
            shutil.copyfile(path, bundled / path.name)
    split = BUNDLED / 'split'
    for name in SPLIT_FILES:
        if (split / name).exists():
            (split / name).unlink()
    if split.exists():
        split.rmdir()
    export_behavior_files(source_root / split_pickle(SIMULATED[0]), None, split, explicit=False)
    manifest_path = split / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['source_metadata']['source_files']['split_dataset'] = {
        'path': split_pickle(SIMULATED[0]), 'relative_to': 'source root built by scripts/build_source_root.py',
        'format': 'pickle'}
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', required=True, help='Dataset name, as in the profiles file (e.g. ecommerce)')
    parser.add_argument('--click-file', type=Path, required=True, help='Click file in the format of sample_data.inter')
    parser.add_argument('--profiles', type=Path, required=True,
                        help='Profiles file, e.g. configs/tables_3_12.json or configs/simulated.json')
    parser.add_argument('--output-root', type=Path, required=True, help='A new or empty directory')
    parser.add_argument('--n-targets', type=int, default=100, help='Target items per click-count group')
    parser.add_argument('--item-embeddings', type=Path,
                        help='JSON item embeddings (one row per item ID, row 0 padding) instead of training the MF model')
    parser.add_argument('--seed', type=int, default=2017, help='Seed of the target draw')
    parser.add_argument('--bundled', choices=('check', 'write', 'skip'),
                        help='For the simulated dataset only: check (default) or replace the copies in data/simulated/')
    args = parser.parse_args()
    args.output_root = args.output_root.resolve()
    if args.output_root.exists() and any(args.output_root.iterdir()):
        parser.error('--output-root must be new or empty')
    if not args.click_file.is_file():
        parser.error('--click-file not found: {}'.format(args.click_file))
    config = json.loads(args.profiles.read_text())
    if config.get('dataset') != args.dataset:
        parser.error('{} names the dataset {!r}, not {!r}'.format(args.profiles, config.get('dataset'), args.dataset))
    simulated = (args.dataset, args.click_file.resolve(), args.profiles.resolve()) == SIMULATED
    bundled = args.bundled or ('check' if simulated else 'skip')
    if bundled != 'skip' and not simulated:
        parser.error('--bundled check/write applies only to the simulated dataset ({}, {}, {})'.format(*SIMULATED))
    profiles = config['profiles']
    for name, profile in profiles.items():
        if profile['target_group'] not in GROUP_ORDER or profile['goal'] not in ('promotion', 'demotion'):
            parser.error('Profile {}: goal must be promotion or demotion and target_group one of {}'.format(
                name, ', '.join(GROUP_ORDER)))
        if not 1 <= profile['parameters']['agn_num'] <= args.n_targets:
            parser.error('Profile {}: --n-targets must be at least its agn_num'.format(name))
    stems = {name: '{}_{}'.format(p['goal'][:3], p['target_group']) for name, p in profiles.items()}
    if len(set(stems.values())) != len(stems):
        parser.error('Each goal and target group may appear in only one profile')
    for name, profile in profiles.items():
        expected = {'target_item_file': 'target_items/implicit_target_items_{}.json'.format(stems[name]),
                    'train_cluster_file': 'train_clusters/implicit_train_items_{}.json'.format(stems[name])}
        for key, path in expected.items():
            if profile['source_inputs'][key]['path'] != path:
                parser.error('Profile {}: {} must be {}, the file this builder writes'.format(name, key, path))

    raw = args.output_root / 'raw'
    (raw / args.dataset).mkdir(parents=True)
    shutil.copyfile(args.click_file, raw / args.dataset / (args.dataset + '.inter'))
    item_ids, examples, n_items, n_users = build_dataset(raw.resolve(), args.output_root, args.dataset)
    if any(profile['parameters']['n_vocab'] != n_items for profile in profiles.values()):
        parser.error('Built vocabulary ({} items) differs from n_vocab in {}'.format(n_items, args.profiles))

    surrogate = args.output_root / 'surrogate'
    surrogate.mkdir(parents=True)
    rows = ['uid,sid'] + ['{},{}'.format(u - 1, i - 1) for u, i in zip(*examples)]
    (surrogate / 'train.csv').write_text('\n'.join(rows) + '\n')
    (surrogate / 'item2id.txt').write_text(''.join('{}\n'.format(i) for i in range(n_items)))
    (surrogate / 'user2id.txt').write_text(''.join('{}\n'.format(u) for u in range(n_users)))

    if args.item_embeddings:
        embeddings = np.asarray(json.loads(args.item_embeddings.read_text()), dtype=float)
    else:
        try:
            embeddings = train_item_embeddings(args.output_root, args.dataset)
        except (RuntimeError, ValueError) as error:
            sys.exit(str(error))
    if embeddings.ndim != 2 or len(embeddings) != n_items + 1:
        parser.error('Item embeddings need one row per item ID and a padding row: {} rows'.format(n_items + 1))

    clicks = np.bincount(item_ids, minlength=n_items + 1)[1:]
    ids = np.arange(1, n_items + 1)
    bands = {'cold': ids[clicks <= 5], 'med': ids[(clicks > 5) & (clicks <= FREQUENT)], 'pop': ids[clicks > FREQUENT]}
    used = [group for group in GROUP_ORDER if any(p['target_group'] == group for p in profiles.values())]
    small = {group: len(bands[group]) for group in used if len(bands[group]) < args.n_targets}
    if small:
        parser.error('Too few items to draw {} targets from: {}'.format(args.n_targets, small))
    rng = np.random.RandomState(args.seed)
    draws = {group: [int(i) for i in rng.choice(bands[group], args.n_targets, replace=False)] for group in used}
    target_dir = args.output_root / 'target_items'
    cluster_dir = args.output_root / 'train_clusters'
    target_dir.mkdir(parents=True)
    cluster_dir.mkdir(parents=True)
    for name, profile in sorted(profiles.items()):
        draw = draws[profile['target_group']]
        chosen = set(draw)
        others = [int(i) for i in ids if i not in chosen]
        try:
            groups = kmeans_groups(draw, profile['parameters']['agn_num'], embeddings)
            if profile['goal'] == 'promotion':
                clusters = [others]
            else:
                clusters = kmeans_groups([i for i in others if clicks[i - 1] > FREQUENT], 2, embeddings)
        except ValueError as error:
            sys.exit('Profile {}: {}'.format(name, error))
        (target_dir / 'implicit_target_items_{}.json'.format(stems[name])).write_text(json.dumps(groups))
        (cluster_dir / 'implicit_train_items_{}.json'.format(stems[name])).write_text(json.dumps(clusters))
    print('Source root: {} ({} users, {} items, {} surrogate training rows, {} targets per group)'.format(
        args.output_root, n_users, n_items, len(rows) - 1, args.n_targets))

    if bundled == 'write':
        write_bundled(args.output_root)
        print('Replaced the split and item lists in {}'.format(BUNDLED))
    elif bundled == 'check':
        stale, regrouped = check_bundled(args.output_root)
        if stale:
            sys.exit('Generated inputs differ from the copies in data/simulated/:\n  {}\nAfter an intended '
                     'change to configs/simulated.json or --seed, rerun with --bundled write to replace '
                     'the copies, or with --bundled skip.'.format('\n  '.join(stale)))
        if regrouped:
            print('The split and the items of every list match the copies in {}, but K-means grouped them '
                  'differently (MF training can differ slightly across machines):\n  {}'.format(
                      BUNDLED, '\n  '.join(regrouped)))
        else:
            print('Split and item lists match the copies in {}'.format(BUNDLED))


if __name__ == '__main__':
    main()
