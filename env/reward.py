import numpy as np
import json
import os
import subprocess
import ast

def make_executable(path):
    mode = os.stat(path).st_mode
    mode |= (mode & 0o444) >> 2 
    os.chmod(path, mode)


class Abs_Reward(object):


    def __init__(self, config):
        return

    def get_reward(self):

        reward = 0
        return reward

    def __call__(self, *args, **kargs):
        return self.get_reward(*args, **kargs)


class Reward(Abs_Reward):
    def __init__(self, config):
        self.config = config
        self.device = config['device']
        self.target_item_list = config['target_item_list']
        self.promote = config['promote']
        self.n_items = config['n_real_items']
        self.attack_list_file = config['attack_list_file']
        self.attack_res_file = config['attack_res_file']
        self.target_item_file = config['target_item_file']
        self.shell_name = [config['shell_name']]
        self.shell_path_write = []
        for i in range(len(self.shell_name)):
            si = self.shell_name[i]
            if si is not None:
                self.shell_path_write.append(config['shell_path_write_' + str(i)])

        self.id2token = config['id2token']
        self.max_time_budget = config['max_time_budget']

    def get_reward(self, obs_list, reward_list, rat_list=None):
        # reward is accurally calculated in the train_round() in multi_trainer.py
        batch_r, cum_r_list = [0] * len(obs_list), [0] * len(obs_list)
        if len(reward_list[-1]):
            for i in range(len(cum_r_list)):
                cum_r_list[i] += reward_list[-1][i]
        return batch_r, cum_r_list
