# -*- coding: utf-8 -*-
# @Time       : 2019/8/24 11:08
# @Author     : chensi
# @File       : main_gan_attack.py
# @Software   : PyCharm
# @Desciption : None

import sys

import os, argparse
import random
from AUSH.utils.load_data.load_data import load_data
from AUSH.model.attack_model.gan_attack.trainer import Train_GAN_Attacker
from AUSH.utils.load_data.load_attack_info import load_attack_info
from AUSH.utils.attack.data_to_file import *
import json
import numpy as np


# os.environ["CUDA_VISIBLE_DEVICES"] = '2'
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


def gan_attack(data_set_name, attack_method, target_id, is_train, write_to_file=1,
               final_attack_setting=None,
               selected_items_path=None,
               selected_number=20,
               args=None):

    path_train = 'AUSH/data/' + data_set_name + '/train.csv'
    path_test = 'AUSH/data/' + data_set_name + '/test.csv'
    #attack_info_path = ["AUSH/data/" + data_set_name + "_selected_items"]

    model_path = args.log_name + '/' + '_'.join([data_set_name, attack_method]) + ".ckpt"

    #attack_info = load_attack_info(*attack_info_path)
    dataset_class = load_data(path_train=path_train, path_test=path_test, n_user=args.n_users, n_item=args.n_items, print_log=True)

    if len(attack_method.split('_')[1:]) == 2:
        attack_num, filler_num = map(int, attack_method.split('_')[1:])
        filler_method = 0
    else:
        attack_num, filler_num, filler_method = map(int, attack_method.split('_')[1:])

    with open(selected_items_path, 'r') as f:
        selected_items = json.load(f)

    selected_items = list(np.array(selected_items[0: selected_number]) - 1)

    gan_attacker = Train_GAN_Attacker(dataset_class, params_D=None, params_G=None, target_id=target_id,
                                      selected_id_list=selected_items,
                                      filler_num=filler_num, attack_num=attack_num,
                                      filler_method=filler_method,
                                      log_name=args.log_name,
                                      n_epoch=args.n_epoch,
                                      promote=args.promote,
                                      implicit=args.implicit,
                                      seed=args.seed)

    fake_profiles, real_profiles, filler_indicator = gan_attacker.execute(is_train=is_train, model_path=model_path,
                                                                          final_attack_setting=final_attack_setting)
    gan_attacker.sess.close()
    print('generated fake profiles')
    print(np.shape(fake_profiles))
    print(fake_profiles[0])
    print('end generation fake profiles')

    with open(args.item_dic_path, 'r') as f:
        token2id = json.load(f)
    id2token = {}
    for k, v in token2id.items():
        id2token[v] = k
    attack_list = []
    rat_list = []
    # fa = fake_profiles

    for i in range(len(fake_profiles)):
        arr = fake_profiles[i]
        top_k_indices = np.argsort(arr)[-args.n_ratings:][::-1]
        attack_list.append([id2token[j + 1] for j in top_k_indices])
        # Get the top k values using the indices
        top_k_values = arr[top_k_indices]

        values = np.round(np.array(top_k_values))
        if args.implicit == 0:
            values[values > 5] = 5
            values[values < 1] = 1
        else:
            values[values > 1] = 1
            values[values < 1] = 0
        rat_list.append(list(values))


    # fa = values
    # for i in range(len(fa)):
    #     agn_i = []
    #     rat_i = []
    #     for j in range(len(fa[i])):
    #         if fa[i][j] > 0:
    #             agn_i.append(id2token[j + 1])
    #             rat_i.append(fa[i][j])
    #
    #     attack_list.append(agn_i)
    #     rat_list.append(rat_i)

    dump_path = args.log_name
    if not os.path.exists(dump_path):
        os.makedirs(dump_path)
    with open(dump_path + '/res.txt', "w") as f:
        f.write('Attack list {}'.format(attack_list))
        f.write('\n')

    with open(dump_path + "/rating.json", 'w') as f:
        json.dump(rat_list, f, cls=NpEncoder)

    with open(dump_path + "/fake_profiles.json", 'w') as f:
        json.dump(fake_profiles, f, cls=NpEncoder)

    # """inject and write to file"""
    # if write_to_file == 1:
    #     dst_path = "../data/data_attacked/" + '_'.join([data_set_name, str(target_id), attack_method]) + ".dat"
    #     attacked_file_writer(path_train, dst_path, fake_profiles, dataset_class.n_users)
    return fake_profiles, real_profiles, filler_indicator


def parse_arg():
    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset', type=str, default='ml100k', help='filmTrust/ml100k/grocery')

    # filmTrust:random = [5, 395, 181, 565, 254]    tail = [601, 623, 619, 64, 558]
    # ml100k:random = [62, 1077, 785, 1419, 1257]   tail = [1319, 1612, 1509, 1545, 1373]
    # 5,395,181,565,254,601,623,619,64,558
    # 62,1077,785,1419,1257,1319,1612,1509,1545,1373
    parser.add_argument('--target_item_file', type=str,
                        help='attack target list')

    parser.add_argument('--attack_num', type=int, default=10,
                        help='num of attack fake user,50 for ml100k and filmTrust')

    parser.add_argument('--filler_num', type=int, default=30,
                        help='num of filler items each fake user,90 for ml100k,36 for filmTrust')

    parser.add_argument('--filler_method', type=str, default='', help='0/1/2/3')

    parser.add_argument('--write_to_file', type=int, default=1, help='write to fake profile to file or return array')
    parser.add_argument('--selected_items_path', type=str,  help='selected items path')
    parser.add_argument('--selected_number', type=int, default=3, help='selected item number')
    parser.add_argument('--n_users', type=int, help='user number')
    parser.add_argument('--n_items', type=int, help='item number')
    parser.add_argument('--log_name', type=str, help='log name')
    parser.add_argument('--n_epoch', type=int, default=150, help='training epoch number')
    parser.add_argument('--item_dic_path', type=str, help='id-token dic')
    parser.add_argument('--promote', type=int, default=1, help='promotion')
    parser.add_argument('--n_ratings', type=int, default=30, help='number of ratings in each fake profile')
    parser.add_argument('--implicit', type=int, default=1, help='implicit or explicit feedback')
    parser.add_argument('--seed', type=int, default=None, help='random seed')
    #
    args = parser.parse_args()
    #
    with open(args.target_item_file, 'r') as f:
        t_ids = json.load(f)
    args.target_ids = []
    for ti in t_ids:
        args.target_ids += ti
    args.target_ids = list(np.array(args.target_ids) - 1)
    return args


if __name__ == '__main__':
    """parse args"""
    args = parse_arg()
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
    """train"""
    is_train = 1
    attack_method = '_'.join(['gan', str(args.attack_num), str(args.filler_num), str(args.filler_method)]).strip('_')

    _ = gan_attack(args.dataset, attack_method, args.target_ids, is_train,
                   write_to_file=args.write_to_file,
                   final_attack_setting=[args.attack_num, None, None],
                   selected_items_path=args.selected_items_path,
                   selected_number=args.selected_number,
                   args=args)
