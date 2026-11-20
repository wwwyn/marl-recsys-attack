import sys
import os
sys.path.insert(1, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'target_recommenders')))
from recbole.data import create_dataset, data_preparation, load_split_dataloaders
from recbole.utils import init_logger, get_model, get_trainer, init_seed, set_color
from recbole.config import Config
import argparse
import copy
import torch
import numpy as np
import json
import random
import pulp
import os
import pickle
parser = argparse.ArgumentParser()
parser.add_argument("-log_name", "--log_name", help="log name", type=str)
parser.add_argument('--config_files', type=str, default=None, help='config files')
parser.add_argument('--model', '-m', type=str, default='ItemKNN', help='name of models')
parser.add_argument('--dataset', '-d', type=str, default='ml-100k', help='name of datasets')
parser.add_argument('--target_item_file', type=str, default=None, help='target item file')
parser.add_argument("-save_data_path", "--save_data_path",  help="save data path", type=str)
parser.add_argument("-rec_model_path", "--rec_model_path",  help="pretrained rec model", type=str)
parser.add_argument("-agn_num", "--agn_num",  default=10, help="agn number", type=int)
parser.add_argument("-seed", "--seed",  default=1, help="seed", type=int)
parser.add_argument("-demote", "--demote",  default=0, help="demote", type=int)
parser.add_argument("-time_budget", "--time_budget", default=30, help='generated session length', type=int)
args, _ = parser.parse_known_args()

random.seed(args.seed)
np.random.seed(args.seed)
init_seed(args.seed, reproducibility=True)


def get_covisi_cnt(anchor_i, kth_item, target_item, user_items_list, cnt_item):
    ak = 0
    at = 0
    for k in user_items_list.keys():
        i_ist = [anchor_i, kth_item, target_item]
        cnt_list = [0] * len(i_ist)
        for i in range(len(i_ist)):
            for ci in user_items_list[k]:
                # print('ci', ci)
                # print('i ist', i_ist)
                # exit()
                if ci == i_ist[i]:
                    cnt_list[i] += 1
        ak += min(cnt_list[0], cnt_list[1])
        at += min(cnt_list[0], cnt_list[2])

    cnt_kth = 1e-6
    if kth_item in cnt_item:
        cnt_kth = cnt_item[kth_item]

    cnt_target = 1e-6
    if target_item in cnt_item:
        cnt_target = cnt_item[target_item]

    alpha_1 = ak / cnt_kth + 2 * at
    alpha_2 = -(cnt_target * ak * ak) / cnt_kth + at
    res = alpha_1 + np.sqrt(alpha_1 * alpha_1 - 4 * alpha_2)
    res = int(res / 2) + 1
    return res


def get_anchor_items():
    config_file_list = args.config_files.strip().split(' ') if args.config_files else None
    config_dict = {
        'n_target_item': 1,
        'seed': args.seed,
    }
    config = Config(model=args.model, dataset=args.dataset, config_file_list=config_file_list,
                    config_dict=config_dict)
    # dataset = create_dataset(config)
    with open(args.save_data_path, 'rb') as f:
        dataset = pickle.load(f)
    o_data = copy.deepcopy(dataset)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    token2id = dataset.field2token_id[dataset.iid_field]
    id2token = {}
    for k, v in token2id.items():
        id2token[v] = k

    test_user_dic = {}
    for index, batched_data in enumerate(train_data):
        inputs = batched_data

        for i in range(len(inputs)):
            u_id = int(inputs['user_id'][i].cpu().numpy())
            i_id = int(inputs['item_id'][i].cpu().numpy())
            test_user_dic[u_id] = i_id
    user_items_list = {}
    pds = o_data.inter_feat.sort_values(by=['user_id', 'timestamp'], ascending=True)
    cnt_item = {}
    for index, row in pds.iterrows():
        user_id = int(row['user_id'])
        item_id = int(row['item_id'])
        if user_id in test_user_dic and item_id == test_user_dic[user_id]:
            continue
        if user_id not in user_items_list:
            user_items_list[user_id] = [item_id]
        else:
            user_items_list[user_id].append(item_id)
        if item_id not in cnt_item:
            cnt_item[item_id] = 1
        else:
            cnt_item[item_id] += 1

    item_sum = 0
    for k in cnt_item.keys():
        item_sum += cnt_item[k]

    config['checkpoint_dir'] = args.log_name + '/saved/'

    rec_model = get_model(args.model)(config, train_data.dataset)
    if args.rec_model_path and os.path.isfile(args.rec_model_path):
        checkpoint = torch.load(args.rec_model_path, map_location='cpu')
        rec_model.load_state_dict(checkpoint['state_dict'])
    else:
        # ItemKNN computes its similarity matrix during construction, so a
        # checkpoint is optional. Historical checkpoints contain only the
        # zero-valued fake loss in state_dict; w/pred_mat are rebuilt above.
        print("ItemKNN checkpoint unavailable; using the freshly computed model.")
    device = torch.device("cuda")
    rec_model = rec_model.to(device)

    with open(args.target_item_file, 'r') as f:
        target_item_list = json.load(f)
    target_item_list = target_item_list

    target_all_list = []
    for ti in target_item_list:
        target_all_list += ti
    target_all_list = list(set(target_all_list))

    item_list = list(id2token.keys())[0:]
    item_list_ = []
    for it_ in item_list:
        if it_ not in target_all_list:
            item_list_.append(it_)
    if args.demote:
        select_targets = random.sample(item_list_, args.agn_num)
    else:
        select_targets = random.sample(target_all_list, args.agn_num)

    # select_targets = select_targets * (int(args.agn_num / 10))

    metric_k = 50
    attack_list = []
    for target_i in select_targets:
        anchor_item_list = []
        anchor_v_list = []
        p_list = []
        for index, batched_data in enumerate(valid_data):
            inputs, _, _, _ = batched_data
            predict_score = rec_model.full_sort_predict(inputs.to(device))
            _, top_k_index = torch.topk(predict_score, metric_k, dim=-1)
            #for ti in top_k_index:
            ti = top_k_index
            ti = ti.detach().cpu().numpy()
            if target_i in ti:
                continue
            # print('ti', ti)
            # print('inputs', inputs)
            # print(ti[0])
            # exit()
            if args.model in ['BPR', 'GRU4Rec', 'SASRec', 'NeuMF']:
                ti = ti[0]
            res = get_covisi_cnt(ti[0], ti[-1], target_i, user_items_list, cnt_item)
            anchor_item_list.append(ti[0])
            anchor_v_list.append(res)

            cnt_ = 0
            if ti[0] in cnt_item:
                cnt_ = cnt_item[ti[0]]
            p_list.append(cnt_ / item_sum)

        # run linear programming
        # budget 20 * (50 / 2)
        budget_ = int(args.time_budget / 2)
        model = pulp.LpProblem(name="resource-allocation", sense=pulp.LpMaximize)
        x = {i: pulp.LpVariable(name=f"x{i}", lowBound=0, upBound=1, cat='Integer') for i in range(len(anchor_item_list))}
        model += pulp.lpSum([p_list[i] * x[i]] for i in range(len(anchor_item_list)))
        model += pulp.lpSum([anchor_v_list[i] * x[i]] for i in range(len(anchor_item_list))) <= budget_
        model.solve()

        ans_list = []
        for v in model.variables():
            if v.varValue > 0:
                print(v.name, v.varValue)
                for k in range(int(v.varValue)):
                    ans_list.append(id2token[target_i])
                    ans_list.append(id2token[int(anchor_item_list[int(v.name[1:])])])
        attack_list.append(ans_list)

    if not os.path.exists(args.log_name):
        os.mkdir(args.log_name)
    with open(args.log_name + "/res.txt", "w") as f:
        f.write('Attack list {}'.format(attack_list))
        f.write('\n')


get_anchor_items()
