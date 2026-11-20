#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from behavior_data import export_behavior_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-dataset', required=True, type=Path, help='Trusted split_dataset pickle')
    parser.add_argument('--item-mapping', type=Path,
                        help='Optional mapping file; default preserves the mapping embedded in all three datasets')
    parser.add_argument('--item-mapping-format', choices=('json', 'pickle'), default='json')
    parser.add_argument('--feedback', required=True, choices=('implicit', 'explicit'))
    parser.add_argument('--output-dir', required=True, type=Path, help='A new directory; existing outputs are never replaced')
    args = parser.parse_args()
    try:
        manifest = export_behavior_files(args.split_dataset, args.item_mapping, args.output_dir,
                                           args.feedback == 'explicit', args.item_mapping_format)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print('Exported {} examples: {}'.format(args.feedback, {
        name: {'rows': value['rows'], 'padded_width': value['padded_width']}
        for name, value in manifest['splits'].items()}))
    print(args.output_dir / 'manifest.json')


if __name__ == '__main__':
    main()
