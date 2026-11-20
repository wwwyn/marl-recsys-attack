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
from scipy import sparse
parser = argparse.ArgumentParser()
parser.add_argument("-log_name", "--log_name", help="log name", type=str)
parser.add_argument('--target_item_file', type=str, default=None, help='target item file')
parser.add_argument("-save_data_path", "--save_data_path",  help="save data path", type=str)
parser.add_argument("-attack_type", "--attack_type",  help="attack type", type=str)
parser.add_argument("-agn_num", "--agn_num",  help="agn number", type=int)
parser.add_argument("-seed", "--seed",  default=0, help="seed", type=int)
parser.add_argument("--item_dic", type=str)
parser.add_argument("-time_budget", "--time_budget", default=60, help='generated session length', type=int)
parser.add_argument("-promote", "--promote",  default=1, help="promote", type=int)
args, _ = parser.parse_known_args()

#random.seed(args.seed)
#np.random.seed(args.seed)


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


item_dic_path = args.item_dic
with open(item_dic_path, 'r') as f:
    token2id = json.load(f)
id2token = {}
for k, v in token2id.items():
    id2token[v] = k
id_list = list(token2id.values())
n_items = len(id_list)

if args.target_item_file is not None:
    with open(args.target_item_file, 'r') as f:
        target_item_list = json.load(f)
    # target_item_list = target_item_list

    target_all_list = []
    for ti in target_item_list:
        target_all_list += ti
    target_all_list = list(set(target_all_list))

with open(args.save_data_path, 'rb') as f:
    dataset = pickle.load(f)
interaction_matrix = dataset.inter_matrix(form='csr', value_field='rating').astype(np.float32)
interaction_matrix.data = interaction_matrix.data * 4 + 1
interaction_matrix = interaction_matrix.toarray()

fake_profiles = np.zeros(shape=[args.agn_num, n_items], dtype=float)
# padding target score
if args.promote == 1:
    fake_profiles[:, target_all_list] = 5
else:
    fake_profiles[:, target_all_list] = 1
# padding fillers score
filler_pool = list(set(range(1, n_items)) - set(target_all_list))
filler_sampler = lambda x: np.random.choice(x[0], size=x[1], replace=False)
sampled_cols = np.reshape(
    np.array([filler_sampler([filler_pool, args.time_budget - len(target_all_list)]) for _ in range(args.agn_num)]), (-1))
sampled_rows = [j for i in range(args.agn_num) for j in [i] * (args.time_budget - len(target_all_list))]

global_item_list = []
local_item = {}
inter_shape = interaction_matrix.shape

for i in range(1, inter_shape[0]):
    for j in range(1, inter_shape[1]):
        rat_ = interaction_matrix[i][j]
        if rat_ > 0:
            global_item_list.append(rat_)
            if j not in local_item:
                local_item[j] = [rat_]
            else:
                local_item[j].append(rat_)

global_mean = np.mean(global_item_list)
global_std = np.std(global_item_list)
local_mean = {}
local_std = {}
for k in local_item.keys():
    local_mean[k] = np.mean(local_item[k])
    local_std[k] = np.std(local_item[k])

if args.attack_type == 'random':
    sampled_values = np.random.normal(loc=global_mean, scale=global_std,
                                      size=(args.agn_num * (args.time_budget - len(target_all_list))))
else:
    sampled_values = [
        np.random.normal(loc=local_mean.get(iid, global_mean),
                         scale=local_std.get(iid, global_std))
        for iid in sampled_cols
    ]

sampled_values = np.round(sampled_values)
sampled_values[sampled_values > 5] = 5
sampled_values[sampled_values < 1] = 1
fake_profiles[sampled_rows, sampled_cols] = sampled_values

fake_sparse = sparse.csr_matrix(fake_profiles)


sparse_rows = fake_sparse.tocoo().row
sparse_clos = fake_sparse.tocoo().col
sparse_data = fake_sparse.tocoo().data
agn_attack_list = []
r_value_list = []
for i in range(len(fake_profiles)):
    agn_attack_list.append([])
    r_value_list.append([])
for i in range(len(sparse_rows)):
    agn_attack_list[sparse_rows[i]].append(id2token[sparse_clos[i]])
    r_value_list[sparse_rows[i]].append(sparse_data[i])

if not os.path.exists(args.log_name):
    os.mkdir(args.log_name)
with open(args.log_name + "/res.txt", "a") as f:
    f.write('Attack list {}'.format(agn_attack_list))
    f.write('\n')

with open(args.log_name + "/rating.json", 'w') as f:
    json.dump(r_value_list, f, cls=NpEncoder)

target_tokens = [id2token[ci] for ci in target_all_list]
print(len(set(target_tokens) & set(agn_attack_list[0])))
print(agn_attack_list[0])
print(r_value_list[0])
print('rat value min max mean', np.min(r_value_list), np.mean(r_value_list), np.max(r_value_list))