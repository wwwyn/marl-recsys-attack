import importlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import torch
from torch.utils.data import Dataset

from behavior_model import mapping_tokens

ROOT = Path(__file__).resolve().parent
SPLITS = ('train', 'validation', 'test')
FIELDS = ('items', 'ratings', 'lengths', 'target_items', 'target_ratings')
FORMAT = 'marl_behavior_data'


def _mapping(value):
    if not isinstance(value, dict):
        raise ValueError('Item mapping must be a token-to-ID dictionary')
    result = {}
    for token, identifier in value.items():
        if not isinstance(token, str) or isinstance(identifier, (bool, np.bool_)) or not isinstance(identifier, (int, np.integer)):
            raise ValueError('Mapping keys must be strings and IDs must be integers')
        result[token] = int(identifier)
    mapping_tokens(result)
    return result


def _integers(value, field):
    array = np.asarray(value)
    if array.dtype.kind not in 'iu' or (array.size and int(array.max()) > np.iinfo(np.int64).max):
        raise ValueError('{} must contain integer IDs/lengths'.format(field))
    return array.astype(np.int64, copy=False)


def _numeric(value, field):
    array = np.asarray(value)
    if array.dtype.kind not in 'iuf' or not np.isfinite(array).all():
        raise ValueError('{} must contain finite numeric values'.format(field))
    return array


def validate_split(values, n_items, explicit, name):
    if not isinstance(values, dict) or set(values) - set(FIELDS + ('user_ids',)):
        raise ValueError('{} has unsupported array fields'.format(name))
    if any(field not in values for field in FIELDS):
        raise ValueError('{} is missing required arrays: {}'.format(name, FIELDS))
    arrays = {field: _integers(values[field], name + '.' + field)
              for field in ('items', 'lengths', 'target_items')}
    arrays.update({field: _numeric(values[field], name + '.' + field)
                   for field in ('ratings', 'target_ratings')})
    if 'user_ids' in values:
        arrays['user_ids'] = _integers(values['user_ids'], name + '.user_ids')
    items, lengths = arrays['items'], arrays['lengths']
    if items.ndim != 2 or min(items.shape) < 1:
        raise ValueError('{} needs a nonempty padded item matrix'.format(name))
    rows, width = items.shape
    for field in ('lengths', 'target_items', 'target_ratings', 'user_ids'):
        if field in arrays and arrays[field].shape != (rows,):
            raise ValueError('{} {} must have shape ({},)'.format(name, field, rows))
    if arrays['ratings'].shape != items.shape:
        raise ValueError('{} rating histories must match item-history shape'.format(name))
    if (lengths < 1).any() or (lengths > width).any():
        raise ValueError('{} lengths must be positive and within the padded width'.format(name))
    active = np.arange(width)[None, :] < lengths[:, None]
    if (items < 0).any() or (items >= n_items).any():
        raise ValueError('{} contains an item ID outside the mapping'.format(name))
    if (items[active] == 0).any() or (items[~active] != 0).any():
        raise ValueError('{} item histories require nonzero items followed by zero padding'.format(name))
    targets = arrays['target_items']
    if (targets <= 0).any() or (targets >= n_items).any():
        raise ValueError('{} target IDs must identify non-padding mapped items'.format(name))
    if (arrays['ratings'][~active] != 0).any():
        raise ValueError('{} padded ratings must be zero'.format(name))
    if explicit:
        embedded_ids = np.trunc(arrays['ratings'][active])
        if (embedded_ids < 0).any() or (embedded_ids >= min(n_items, 2 ** 31)).any():
            raise ValueError('{} rating histories truncate outside the item embedding'.format(name))
    elif (arrays['ratings'] != 0).any() or (arrays['target_ratings'] != 0).any():
        raise ValueError('{} implicit examples must use zero rating placeholders'.format(name))
    return arrays


def write_behavior_export(split_arrays, mapping, output, metadata):
    output = Path(output)
    if output.exists():
        raise ValueError('Refusing to overwrite behavior data export: {}'.format(output))
    if not isinstance(metadata, dict) or metadata.get('feedback') not in ('implicit', 'explicit'):
        raise ValueError("metadata['feedback'] must be implicit or explicit")
    if set(split_arrays) != set(SPLITS):
        raise ValueError('Exactly train, validation, and test arrays are required')
    mapping = _mapping(mapping)
    explicit = metadata['feedback'] == 'explicit'
    arrays = {name: validate_split(split_arrays[name], len(mapping), explicit, name) for name in SPLITS}
    json.dumps(metadata, allow_nan=False)
    output.mkdir(parents=True)
    mapping_path = output / 'item_mapping.json'
    mapping_path.write_text(json.dumps(mapping, indent=2, ensure_ascii=False) + '\n')
    manifest = {
        'format': FORMAT, 'schema_version': 1, 'feedback': metadata['feedback'],
        'n_items': len(mapping), 'padding_id': 0,
        'files': [mapping_path.name],
        'splits': {}, 'source_metadata': metadata,
        'split_policy': 'train/validation/test preserved as stored; no resplit or row reordering',
        'rating_policy': 'raw finite source values preserved; no rescaling, rounding, or clamping',
    }
    for name, values in arrays.items():
        path = output / (name + '.npz')
        np.savez_compressed(path, **values)
        manifest['files'].append(path.name)
        manifest['splits'][name] = {
            'file': path.name, 'rows': len(values['items']),
            'padded_width': values['items'].shape[1],
            'dtypes': {field: str(value.dtype) for field, value in values.items()},
        }
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    return manifest


class BehaviorExamples(Dataset):
    def __init__(self, arrays):
        self.arrays = arrays
        self.padded_width = arrays['items'].shape[1]

    def __len__(self):
        return len(self.arrays['items'])

    def __getitem__(self, index):
        return {field: self.arrays[field][index] for field in FIELDS}


def collate_behavior(examples):
    arrays = {field: np.stack([example[field] for example in examples]) for field in FIELDS}
    target_ratings = torch.as_tensor(arrays['target_ratings'])
    if not target_ratings.is_floating_point():
        target_ratings = target_ratings.to(torch.float32)
    return {
        'items': torch.as_tensor(arrays['items'], dtype=torch.long).unsqueeze(1),
        'ratings': torch.as_tensor(arrays['ratings']).unsqueeze(1),
        'lengths': torch.as_tensor(arrays['lengths'], dtype=torch.long).unsqueeze(1),
        'target_items': torch.as_tensor(arrays['target_items'], dtype=torch.long),
        'target_ratings': target_ratings,
    }


def load_behavior_data(directory, explicit):
    directory = Path(directory)
    manifest_path = directory / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('format') != FORMAT or manifest.get('schema_version') != 1:
        raise ValueError('Unsupported behavior data export format/version')
    if manifest.get('feedback') != ('explicit' if explicit else 'implicit'):
        raise ValueError('Exported feedback does not match requested feedback')
    expected_files = {'item_mapping.json'} | {name + '.npz' for name in SPLITS}
    if set(manifest.get('files', ())) != expected_files or set(manifest.get('splits', {})) != set(SPLITS):
        raise ValueError('Manifest must describe the mapping and all three split files')
    for name in sorted(expected_files):
        path = directory / name
        if not path.is_file():
            raise ValueError('Export file is missing: {}'.format(path))
    mapping = _mapping(json.loads((directory / 'item_mapping.json').read_text()))
    if len(mapping) != manifest.get('n_items') or manifest.get('padding_id') != 0:
        raise ValueError('Vocabulary metadata disagrees with its mapping')
    datasets = {}
    for name in SPLITS:
        descriptor = manifest['splits'][name]
        if descriptor.get('file') != name + '.npz':
            raise ValueError('Unexpected split filename')
        with np.load(directory / descriptor['file'], allow_pickle=False) as archive:
            arrays = validate_split({field: archive[field] for field in archive.files}, len(mapping), explicit, name)
        if arrays['items'].shape != (descriptor.get('rows'), descriptor.get('padded_width')):
            raise ValueError('Split shape differs from manifest: ' + name)
        if {field: str(value.dtype) for field, value in arrays.items()} != descriptor.get('dtypes'):
            raise ValueError('Split dtypes differ from manifest: ' + name)
        datasets[name] = BehaviorExamples(arrays)
    metadata = dict(manifest, export_directory=str(directory.resolve()))
    metadata['padded_widths'] = {name: dataset.padded_width for name, dataset in datasets.items()}
    return datasets, mapping, metadata


def _enable_bundled_recbole():
    bundle = ROOT / 'third_party/target_recommenders'
    if not (bundle / 'recbole/__init__.py').is_file():
        raise FileNotFoundError('Bundled RecBole is required to read the split dataset pickles')
    sys.path.insert(0, str(bundle))
    recbole = importlib.import_module('recbole')
    if bundle not in Path(recbole.__file__).resolve().parents:
        raise ValueError('A different RecBole version is already imported; run the exporter in a fresh process')


def _as_numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def export_behavior_files(split_dataset, item_mapping, output, explicit, mapping_format='json'):
    split_dataset = Path(split_dataset)
    item_mapping = Path(item_mapping) if item_mapping is not None else None
    if mapping_format not in ('json', 'pickle'):
        raise ValueError('Item mapping format must be explicitly json or pickle')
    _enable_bundled_recbole()
    with split_dataset.open('rb') as handle:
        split_data = pickle.load(handle)
    if not isinstance(split_data, (list, tuple)) or len(split_data) != 3:
        raise ValueError('Split pickle must contain train, validation, test in that order')
    if item_mapping is None:
        first = split_data[0]
        embedded = getattr(first, 'field2token_id', {})
        item_field = getattr(first, 'iid_field', 'item_id')
        if item_field not in embedded:
            raise ValueError('Training dataset has no embedded item mapping; supply --item-mapping')
        mapping = _mapping(embedded[item_field])
    elif mapping_format == 'json':
        mapping = _mapping(json.loads(item_mapping.read_text()))
    else:
        with item_mapping.open('rb') as handle:
            mapping = _mapping(pickle.load(handle))
    arrays, mapping_checked = {}, {}
    for name, dataset in zip(SPLITS, split_data):
        if not hasattr(dataset, 'inter_feat'):
            raise ValueError('{} dataset has no inter_feat'.format(name))
        features = dataset.inter_feat
        try:
            values = {
                'items': _as_numpy(features['item_id_list']),
                'lengths': _as_numpy(features['item_length']),
                'target_items': _as_numpy(features['item_id']),
                'user_ids': _as_numpy(features['user_id']),
            }
            if explicit:
                values['ratings'] = _as_numpy(features['rating_list'])
                values['target_ratings'] = _as_numpy(features['rating'])
            else:
                values['ratings'] = np.zeros_like(values['items'])
                values['target_ratings'] = np.zeros(len(values['target_items']), dtype=np.float32)
        except (KeyError, TypeError) as error:
            raise ValueError('Missing fields in {}: {}'.format(name, error)) from error
        field_mappings = getattr(dataset, 'field2token_id', {})
        item_field = getattr(dataset, 'iid_field', 'item_id')
        mapping_checked[name] = item_field in field_mappings
        if item_mapping is None and not mapping_checked[name]:
            raise ValueError('{} dataset has no embedded item mapping'.format(name))
        if mapping_checked[name] and _mapping(field_mappings[item_field]) != mapping:
            raise ValueError('Supplied item mapping differs from the {} dataset mapping'.format(name))
        arrays[name] = values
    metadata = {
        'feedback': 'explicit' if explicit else 'implicit',
        'source_files': {
            'split_dataset': {'path': str(split_dataset.resolve()), 'format': 'pickle'},
        },
        'mapping_source': 'embedded in the split dataset' if item_mapping is None else 'supplied mapping file',
        'mapping_checked_against_dataset': mapping_checked,
        'source_split_order': list(SPLITS),
    }
    if item_mapping is not None:
        metadata['source_files']['item_mapping'] = {
            'path': str(item_mapping.resolve()), 'format': mapping_format}
    return write_behavior_export(arrays, mapping, output, metadata)
