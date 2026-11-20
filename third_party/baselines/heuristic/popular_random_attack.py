import json
import argparse
import sys
import os
sys.path.insert(1, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'target_recommenders')))
from recbole.data import create_dataset, data_preparation, load_split_dataloaders
from recbole.utils import init_logger, get_model, get_trainer, init_seed, set_color
from recbole.config import Config
# from multi_utils import flat_2d_list
import pickle
import os
import numpy as np
import random

parser = argparse.ArgumentParser()
parser.add_argument("-log_name", "--log_name", help="log name", type=str)
parser.add_argument('--popular_item_file', type=str, default=None, help='popular item file')
parser.add_argument('--target_item_file', type=str, default=None, help='target item file')
parser.add_argument('--dataset_path', type=str, required=True,
                    help='saved dataset supplying the item-token mapping')
parser.add_argument("-save_data_path", "--save_data_path",  help="save data path", type=str)
parser.add_argument("-attack_type", "--attack_type",  help="attack type", type=str)
parser.add_argument("-agn_num", "--agn_num",  default=10, help="agn number", type=int)
parser.add_argument("-seed", "--seed",  default=1, help="seed", type=int)
parser.add_argument("-time_budget", "--time_budget", default=30, help='generated session length', type=int)
args, _ = parser.parse_known_args()

random.seed(args.seed)
np.random.seed(args.seed)


def flat_2d_list(x_list):
    res = []
    for xi in x_list:
        res += xi
    return list(set(res))


with open(args.target_item_file, 'r') as f:
    target_items = json.load(f)
    target_items_orig = target_items
target_items = flat_2d_list(target_items)

if args.attack_type == 'popular':
    with open(args.popular_item_file, 'r') as f:
        popular_items = json.load(f)
    popular_items = flat_2d_list(popular_items)

save_data_path_d = args.dataset_path
with open(save_data_path_d, 'rb') as f:
    dataset = pickle.load(f)
token2id = dataset.field2token_id[dataset.iid_field]
# with open(args.save_data_path, 'r') as f:
#     token2id = json.load(f)
id_list = list(token2id.values())

id2token = {}
for k, v in token2id.items():
    id2token[v] = k

if args.attack_type == 'popular':
    item_list = popular_items
elif args.attack_type == 'random':
    item_list = np.arange(1, len(id_list))

agn_attack_list = []
for i in range(args.agn_num):
    agn_i_list = []
    for ti in range(args.time_budget):
        # item_t = random.choice(target_items_orig[i])
        if ti % 2 == 0:
            item_t = random.choice(target_items)
        else:
            item_t = random.choice(item_list)
        agn_i_list.append(id2token[item_t])
    print(len(set(agn_i_list)))
    agn_attack_list.append(agn_i_list)

if not os.path.exists(args.log_name):
    os.mkdir(args.log_name)
with open(args.log_name + "/res.txt", "a") as f:
    f.write('Attack list {}'.format(agn_attack_list))
    f.write('\n')
