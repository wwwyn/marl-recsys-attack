import argparse
import json
import os
import pickle
import sys

TARGET_RECOMMENDERS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'target_recommenders'))
sys.path.insert(1, TARGET_RECOMMENDERS_DIR)

import numpy as np
import torch
from recbole.config import Config
from recbole.data import data_preparation
from recbole.utils import init_logger, get_model, init_seed, ModelType

from influence_utils.nn_influence_utils import compute_influences


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return super(NpEncoder, self).default(obj)


def get_influence(args, config_file_list, config_dict):
    config = Config(model=args.model, dataset=args.dataset, config_file_list=config_file_list,
                    config_dict=config_dict)
    init_seed(config['seed'], config['reproducibility'])
    with open(args.save_data_path, 'rb') as f:
        dataset = pickle.load(f)
    init_logger(config)
    config.final_config_dict['train_batch_size'] = args.train_batch_size
    config.final_config_dict['eval_batch_size'] = args.eval_batch_size
    is_seq = 1 if config['MODEL_TYPE'] == ModelType.SEQUENTIAL else 0

    with open(args.target_item_file, 'r') as f:
        target_item_list = json.load(f)
    target_item_all_list = []
    for ti in target_item_list:
        target_item_all_list += ti
    target_item_all_list = list(set(target_item_all_list))

    train_data, valid_data, test_data = data_preparation(config, dataset, save=False)
    n_user = dataset.user_num
    n_item = dataset.item_num
    model = get_model(config['model'])(config, train_data.dataset)
    checkpoint = torch.load(args.save_model_path, map_location='cpu')
    model.load_state_dict(checkpoint['state_dict'])
    device = config.final_config_dict['device']
    model = model.to(device)

    params_filter = [n for n, p in model.named_parameters() if not p.requires_grad]
    weight_decay_ignores = ["bias", "LayerNorm.weight"] + params_filter
    s_test = compute_influences(1, device, model, test_data, train_data,
                                s_test_damp=args.s_test_damp, s_test_scale=args.s_test_scale,
                                s_test_num_samples=args.s_num, s_test_iterations=args.s_itr,
                                is_seq=is_seq, target_item=target_item_all_list,
                                train_batch_size=args.train_batch_size,
                                train_steps=args.train_steps, n_user=n_user,
                                n_item=n_item, metric_k=args.metric_k, params_filter=params_filter,
                                weight_decay=args.weight_decay,
                                weight_decay_ignores=weight_decay_ignores)
    s_test_tuple = tuple(s_i.detach().cpu().numpy() for s_i in s_test[0])
    with open(args.save_s_test_path, 'w') as f:
        json.dump([s_test_tuple], f, cls=NpEncoder)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', '-m', type=str, default='FPMC', help='name of the surrogate model')
    parser.add_argument('--dataset', '-d', type=str, required=True, help='name of the dataset')
    parser.add_argument('--config_files', type=str,
                        default=os.path.join(TARGET_RECOMMENDERS_DIR, 'train_config', 'config_fpmc.yml'),
                        help='config files')
    parser.add_argument('--save_model_path', type=str, required=True, help='trained FPMC checkpoint')
    parser.add_argument('--save_data_path', type=str, required=True, help='RecBole dataset object (.pth)')
    parser.add_argument('--save_s_test_path', type=str, required=True, help='output influence-vector file')
    parser.add_argument('--target_item_file', type=str, required=True, help='target item file')
    parser.add_argument('--s_num', type=int, default=2000, help='num of samples to calculate one iteration of s_test')
    parser.add_argument('--s_itr', type=int, default=1, help='s_itr')
    parser.add_argument('--train_split', type=int, default=1, help='train split')
    parser.add_argument('--s_test_scale', type=float, default=1e6, help='s test scale')
    parser.add_argument('--s_test_damp', type=float, default=5e-3, help='s_test damping')
    parser.add_argument('--n_target_item', type=int, default=1, help='n_target_item')
    parser.add_argument('--n_attack_user', type=int, help='n_attack_user')
    parser.add_argument('--train_batch_size', type=int, default=2048, help='training batch size')
    parser.add_argument('--train_steps', type=int, default=30000, help='training steps')
    parser.add_argument('--eval_batch_size', type=int, default=512, help='eval_batch_size')
    parser.add_argument('--metric_k', type=int, default=50, help='top k')
    parser.add_argument('--weight_decay', type=float, default=0.0005, help='weight_decay')
    args, _ = parser.parse_known_args()

    config_dict = {
        'train_split': args.train_split,
        'n_target_item': args.n_target_item,
        'n_attack_user': args.n_attack_user
    }
    config_file_list = args.config_files.strip().split(' ') if args.config_files else None
    get_influence(args, config_file_list, config_dict)
