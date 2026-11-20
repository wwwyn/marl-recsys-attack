import numpy as np
from influence_utils.nn_influence_utils import compute_gradients, compute_inverse_hessian, compute_hessian_vector_products
from recbole.data import Interaction
import torch
import json
import copy
import time
import os
import subprocess
import ast

def make_executable(path):
    mode = os.stat(path).st_mode
    mode |= (mode & 0o444) >> 2    # copy R bits to X
    os.chmod(path, mode)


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


class Abs_Reward(object):
    """The abstract class for Reward."""

    def __init__(self, config):
        return

    def get_reward(self):
        """:return: reward"""
        reward = 0
        return reward

    def __call__(self, *args, **kargs):
        return self.get_reward(*args, **kargs)


class Influence_Reward(Abs_Reward):
    def __init__(self, config):
        self.config = config
        self.device = config['device']
        self.max_pad_len = config['max_pad_len']
        self.s_test_vec = config['s_test_vec']
        self.target_item_list = config['target_item_list']
        self.promote = config['promote']
        self.norm_reward = config['norm_reward']
        self.n_user = config['n_user']
        # self.train_data = config['train_data']
        self.s_test_tuple = config['s_test_tuple']
        # self.train_size = config['train_data_size']
        self.n_items = config['n_real_items']
        self.reward_loss_type = config['reward_loss_type']
        #self.attack_file = config['attack_file']
        self.reward_type = config['reward_type']

    def get_influence_reward(self, agn_i, interaction_batch, rec_model, params_filter, weight_decay_ignores):
        _, inter_grad = compute_gradients(self.device, 1, rec_model, interaction_batch, params_filter=params_filter,
                                          weight_decay_ignores=weight_decay_ignores, loss_type=self.reward_loss_type)
        # reward_i = torch.tensor(0, dtype=torch.float).to(self.device)

        if self.config['agn_id'] != -1:
            s_test_grad = self.s_test_vec[self.config['agn_id']]
            s_test_grad_tuple = self.s_test_tuple[self.config['agn_id']]
        else:
            s_test_grad = self.s_test_vec[agn_i]
            s_test_grad_tuple = self.s_test_tuple[agn_i]

        reward_i = - torch.sum(s_test_grad * inter_grad)
        cur_reward = -self.promote * reward_i.detach().cpu().numpy() * self.config['reward_scale']
        print('#' * 10, 'inter_grad', '#' * 10)
        print(inter_grad)

        print('@' * 10, 'reward_i', '@' * 10)
        print(reward_i)
        
        return cur_reward

    def get_reward(self, rec_model, obs_list, reward_list, tmp_inter):
        """
        :param rec_model: target ensemble recbole trained on origin dataset
        :param obs_list: obs history [n_agent, seq_len]
        :return: influence reward for each agent [n_agent, 1]
        """
        if isinstance(obs_list, tuple):
            obs_list = obs_list[0]
        obs_shape = np.shape(obs_list)
        batch_r = []
        cum_r_list = []
        # f_order_grad = []
        # s_order_grad = []
        #
        # previous_f_order_sum = torch.stack(f_order, 0).sum(0).to(self.device)
        # previous_s_order_sum = torch.stack(s_order, 0).sum(0).to(self.device)
        params_filter = [
            n for n, p in rec_model.named_parameters()
            if not p.requires_grad]

        weight_decay_ignores = [
                                   "bias",
                                   "LayerNorm.weight"] + [
                                   n for n, p in rec_model.named_parameters()
                                   if not p.requires_grad]

        inter_list = []
        for agn_i in range(obs_shape[0]):
            if self.reward_type == 'group':
                tmp_inter_i = tmp_inter
            elif self.reward_type == 'indivi':
                tmp_inter_i = tmp_inter[agn_i]

            new_interaction_data = {}

            len_l = len(obs_list[agn_i])
            n_sample = len_l - 1
            new_interaction_data['user_id'] = tmp_inter_i['user_id'] + [self.n_user + agn_i]
            new_interaction_data['item_id'] = tmp_inter_i['item_id'] + [obs_list[agn_i, -1]]
            # new_interaction_data['rating'] = tmp_inter['rating'] + [0]
            # new_interaction_data['timestamp'] = tmp_inter['timestamp'] + [0]
            st = max(0, len_l - self.max_pad_len - 1)
            # print(st)
            # print(self.max_pad_len, len_l)
            # print('obs agn i', agn_i, obs_list[agn_i])
            his_list = np.zeros(self.max_pad_len, dtype=np.int)
            his_list[0: len_l - st - 1] = obs_list[agn_i, st:-1]
            new_interaction_data['item_id_list'] = tmp_inter_i['item_id_list'] + [his_list.tolist()]
            new_interaction_data['item_length'] = tmp_inter_i['item_length'] + [len(his_list)]
            # print(new_interaction_data['item_id_list'])
            while 1:
                neg_j = np.random.randint(1, self.n_items, 1)
                if neg_j[0] == obs_list[agn_i, -1]:
                    continue
                neg_item = neg_j[0]
                break

            new_interaction_data['neg_item_id'] = tmp_inter_i['neg_item_id'] + [neg_item]

            inter_list.append(new_interaction_data)
            # new_interaction_data['label'] = torch.ones(1, dtype=torch.float)
            # print(new_interaction_data)
            interaction_batch = Interaction(new_interaction_data)
            cur_reward = self.get_influence_reward(agn_i, interaction_batch, rec_model, params_filter, weight_decay_ignores)
            #batch_r.append(cur_reward - reward_list[-1][agn_i])
            batch_r.append(cur_reward)
            if self.reward_type == 'indivi':
                cum_r_list.append(cur_reward)
            # batch_r.append(1)  # debug

        # print('obs list', obs_list[:, -1])
        # print('batch reward', batch_r)
        # print('cum_r_list', cum_r_list)
        if self.reward_type == 'group':
            tmp_full = {}
            for k in tmp_inter.keys():
                tmp_full[k] = tmp_inter[k]
                for i in range(len(inter_list)):
                    tmp_full[k] = tmp_full[k] + [inter_list[i][k][-1]]

            interaction_full_batch = Interaction(tmp_full)

            for agn_i in range(obs_shape[0]):
                cur_reward = self.get_influence_reward(agn_i, interaction_full_batch, rec_model, params_filter, weight_decay_ignores)
                cum_r_list.append(cur_reward)

        return batch_r, cum_r_list, inter_list
        # return batch_r, torch.stack(f_order_grad), torch.stack(s_order_grad)


class Retrain_Reward(Abs_Reward):
    def __init__(self, config):
        self.config = config
        self.device = config['device']
        self.target_item_list = config['target_item_list']
        self.promote = config['promote']
        self.norm_reward = config['norm_reward']
        #self.n_user = config['n_user']
        self.debug_seed = config['debug_seed']
        # self.train_data = config['train_data']
        # self.train_size = config['train_data_size']
        self.n_items = config['n_real_items']
        self.attack_list_file = config['attack_list_file']
        self.attack_res_file = config['attack_res_file']
        self.reward_type = config['reward_type']
        self.target_item_file = config['target_item_file']
        self.shell_name = [config['shell_name']]
        self.shell_path_write = []
        for i in range(len(self.shell_name)):
            si = self.shell_name[i]
            if si is not None:
                self.shell_path_write.append(config['shell_path_write_' + str(i)])

        self.id2token = config['id2token']
        self.max_time_budget = config['max_time_budget']
        # self.budget_list = config['budget_list']
        self.use_dense_reward = config['use_dense_reward']

    def get_reward(self, obs_list, reward_list, rat_list=None):
        """
        :param obs_list: obs history [n_agent, seq_len]
        :return: retrain reward for each agent [n_agent, 1]
        """
        # cum r
        if len(obs_list[0]) < 4 or (len(obs_list[0]) - 1) % self.max_time_budget != 0:
            batch_r, cum_r_list = [0] * len(obs_list), [0] * len(obs_list)
            if len(reward_list[-1]):
                for i in range(len(cum_r_list)):
                    cum_r_list[i] += reward_list[-1][i]
            return batch_r, cum_r_list
        act_list_rec = obs_list[:, 1:].tolist()
        for agn_i in range(len(act_list_rec)):
            act_list_rec[agn_i] = [self.id2token[ci] for ci in act_list_rec[agn_i]]

        # act_list_rec_save = []
        # for i in range(len(self.budget_list)):
        #     act_list_rec_save.append(act_list_rec[i][:self.budget_list[i]])

        with open(self.attack_list_file + "/res.txt", "w") as f:
            f.write('Attack list {}'.format(act_list_rec))
            f.write('\n')

        if rat_list is not None:
            # with open(self.attack_list_file + "/rating.json", 'w') as f:
            #     json.dump(np.array(rat_list) + 1, f, cls=NpEncoder)
            # ratings = rat_list.tolist()
            # rat_list_save = []
            # for i in range(len(self.budget_list)):
            #     rat_list_save.append(ratings[i][:self.budget_list[i]])
            with open(self.attack_list_file + "/rating.txt", "w") as f:
                f.write('Attack list {}'.format(rat_list.tolist()))
                f.write('\n')

        batch_r = []
        cum_r_list = []
        for i in range(len(self.shell_path_write)):
            shell_i = self.shell_path_write[i]
            batch_r_i = []
            cum_r_list_i = []
            subprocess.call(shell_i, shell=True)

            with open(self.attack_res_file + "/saved/res.txt", 'r') as f:
                lns = f.readlines()
                dic_s = ast.literal_eval(lns[-1])
                for agn_i in range(len(obs_list)):
                    ki = 'agn@{}hit@{}'.format(agn_i, 50)
                    r_list = reward_list[-1][agn_i]
                    if len(self.shell_path_write) > 1:
                        r_list = reward_list[-1][i][agn_i]
                    batch_r_i.append((dic_s[ki] - r_list) * self.config['reward_scale'] * self.promote)
                    cum_r_list_i.append(dic_s[ki])
            batch_r.append(batch_r_i)
            cum_r_list.append(cum_r_list_i)
        batch_r = np.mean(batch_r, 0)
        #batch_r = batch_r
        #cum_r_list = cum_r_list
        print('batch_r', batch_r)
        print('cum_r_list', cum_r_list)
        return batch_r, cum_r_list


class Reward(Abs_Reward):
    def __init__(self, config):
        self.config = config
        self.device = config['device']
        self.target_item_list = config['target_item_list']
        self.promote = config['promote']
        self.norm_reward = config['norm_reward']
        #self.n_user = config['n_user']
        self.debug_seed = config['debug_seed']
        # self.train_data = config['train_data']
        # self.train_size = config['train_data_size']
        self.n_items = config['n_real_items']
        self.attack_list_file = config['attack_list_file']
        self.attack_res_file = config['attack_res_file']
        self.reward_type = config['reward_type']
        self.target_item_file = config['target_item_file']
        self.shell_name = [config['shell_name']]
        self.shell_path_write = []
        for i in range(len(self.shell_name)):
            si = self.shell_name[i]
            if si is not None:
                self.shell_path_write.append(config['shell_path_write_' + str(i)])

        self.id2token = config['id2token']
        self.max_time_budget = config['max_time_budget']
        # self.budget_list = config['budget_list']
        self.use_dense_reward = config['use_dense_reward']

    def get_reward(self, obs_list, reward_list, rat_list=None):
        """
        :param obs_list: obs history [n_agent, seq_len]
        :return: retrain reward for each agent [n_agent, 1]
        """
        # cum r
        batch_r, cum_r_list = [0] * len(obs_list), [0] * len(obs_list)
        if len(reward_list[-1]):
            for i in range(len(cum_r_list)):
                cum_r_list[i] += reward_list[-1][i]
        return batch_r, cum_r_list

