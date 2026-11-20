import gym
import sys
import numpy as np
import torch
ZERO = 1e-7
import env.observation
import env.reward
import time
from gym import spaces
import random


class AttackEnv(gym.Env):

    def __init__(self, config):
        self.time_budget = config["time_budget"]
        self.agent_num = config["agn_num"]
        self.num_candidates = config['n_vocab']
        self.act_mask_num = config['act_mask_num']
        # self.rng_model = np.random.RandomState(config['seed'])
        self.seed = config['seed']
        self.t = 0
        obs_conf = {}
        obs_conf["time_budget"] = self.time_budget
        obs_conf["agn_num"] = self.agent_num
        self.obs = getattr(env.observation, config["obs"]["name"])(obs_conf)
        self.rec_model = config['rec_model']
        self.reward_func = getattr(env.reward, config["reward"]["name"])(config)
        self.config = config
        self.last_reward_list = [np.zeros(self.agent_num).tolist()]
        self.env_zero_init = config['env_zero_init']
        self.reward_type = config['reward_type']
        if self.reward_type == 'group':
            self.tmp_inter = {}
            for k in ['user_id', 'item_id', 'item_length', 'item_id_list', 'neg_item_id']:
                self.tmp_inter[k] = []
        elif self.reward_type == 'indivi':
            self.tmp_inter = []
            for i in range(self.agent_num):
                tmp_inter_i = {}
                for k in ['user_id', 'item_id', 'item_length', 'item_id_list', 'neg_item_id']:
                    tmp_inter_i[k] = []
                self.tmp_inter.append(tmp_inter_i)

        # zero_list = []
        # for i in range(self.agent_num):
        #     zero_list.append(torch.zeros_like(self.config['s_test_vec'][0]))

        # self.f_order_list = [torch.stack(zero_list), torch.stack(zero_list)]
        # self.s_order_list = [torch.stack(zero_list), torch.stack(zero_list)]
        # print('f_order_shape', self.f_order_list[0].shape)

    def reset(self):
        self.st_time = time.time()
        rng_model = np.random.RandomState(self.seed)
        if self.env_zero_init:
            click_reset = np.zeros(self.agent_num, dtype=np.int)
        else:
            click_reset = rng_model.choice(np.arange(0, self.num_candidates, 1), self.agent_num)
        # click_reset = np.random.choice(np.arange(0, self.num_candidates, 1), self.agent_num)
        # print('click reset', click_reset)
        self.t = -1
        self.done = False
        obs = dict(
            click=self.map_action(click_reset),
            id=np.arange(0, self.agent_num, 1),
        )
        obs_list = self.obs(self.t, self.map_action(click_reset).reshape([self.agent_num, 1]))
        self.t += 1
        self.last_reward_list = [np.zeros(self.agent_num).tolist()]
        if self.reward_type == 'group':
            self.tmp_inter = {}
            for k in ['user_id', 'item_id', 'item_length', 'item_id_list', 'neg_item_id']:
                self.tmp_inter[k] = []
        elif self.reward_type == 'indivi':
            self.tmp_inter = []
            for i in range(self.agent_num):
                tmp_inter_i = {}
                for k in ['user_id', 'item_id', 'item_length', 'item_id_list', 'neg_item_id']:
                    tmp_inter_i[k] = []
                self.tmp_inter.append(tmp_inter_i)
        # zero_list = []
        # for i in range(self.agent_num):
        #     zero_list.append(torch.zeros_like(self.config['s_test_vec'][0]))
        #
        # self.f_order_list = [torch.stack(zero_list), torch.stack(zero_list)]
        # self.s_order_list = [torch.stack(zero_list), torch.stack(zero_list)]

        return obs

    def map_action(self, act):
        """
        :param act: the received action of env
        :return: the used action by the agent (plus the prefix invaid symbol)
        """
        return np.array(act) + self.act_mask_num

    def step(self, actions):
        """
        :param actions:
        :return: [n_agent]
        """
        # consistent with pretrained action space (also has padding)
        # st_time = time.time()
        obs_list = self.obs(self.t, self.map_action(actions))
        # print('obs_list', self.t, obs_list)
        self.t += 1
        reward, cum_r, inter_list = self.reward_func(self.rec_model, obs_list, self.last_reward_list, self.tmp_inter)
        print('$' * 10, 'env reward', '$' * 10)
        print(reward)
        self.last_reward_list.append(cum_r)
        if self.reward_type == 'group':
            for i in range(len(inter_list)):
                for k in self.tmp_inter.keys():
                    self.tmp_inter[k].append(inter_list[i][k][-1])
        elif self.reward_type == 'indivi':
            for i in range(len(inter_list)):
                for k in self.tmp_inter[i].keys():
                    self.tmp_inter[i][k].append(inter_list[i][k][-1])
        #print('reward', self.last_reward_list)
        # self.f_order_list.append(f_list)
        # self.s_order_list.append(s_list)
        info = {}
        # print(self.t, self.time_budget)
        if self.t == self.time_budget:
            # print('actions', actions)
            # print('obs_list', obs_list)
            # exit()
            print('one episode time', time.time() - self.st_time)
            self.done = True

        obs = dict(
            click=np.array(self.map_action(actions).reshape(self.agent_num)),
            id=np.arange(0, self.agent_num, 1),
        )
        # print('actions', actions)
        # print('obs', obs)
        # exit()
        # ed_time = time.time()
        # print('ed - st time', ed_time - st_time)
        return obs, reward, self.done, info


class AttackEnvRet(gym.Env):

    def __init__(self, config):
        self.max_time_budget = config["max_time_budget"]
        self.agent_num = config["agn_num"]
        self.num_candidates = config['n_vocab']
        self.act_mask_num = config['act_mask_num']
        self.use_rating = config['use_rating']
        self.use_budget = config['use_budget']
        self.rng_model = np.random.RandomState(config['seed'])
        self.seed_ = config['seed']
        self.t = 0
        self.obs_dim = config['obs_dim']
        obs_conf = {}
        obs_conf["agn_num"] = self.agent_num
        self.obs = getattr(env.observation, config["obs"]["name"])(obs_conf)
        self.reward_func = getattr(env.reward, config["reward"]["name"])(config)
        self.config = config
        self.raw_r = config['hit_50']
        self.last_reward_list = [self.raw_r]
        self.env_zero_init = config['env_zero_init']
        self.reward_type = config['reward_type']

        self.action_space = spaces.Box(low=0, high=config['n_vocab'], shape=(self.obs_dim,), dtype=np.int32)
        # zero_list = []
        # for i in range(self.obs_dim):
        #     zero_list.append(torch.zeros_like(self.config['s_test_vec'][0]))

        # self.f_order_list = [torch.stack(zero_list), torch.stack(zero_list)]
        # self.s_order_list = [torch.stack(zero_list), torch.stack(zero_list)]
        # print('f_order_shape', self.f_order_list[0].shape)
    def debug(self):
        print(self.config['attack_list_file'])
        print(self.config['attack_res_file'])

    def seed(self, sd=0):
        random.seed(sd)
        np.random.seed(sd)
        torch.manual_seed(sd)
        torch.cuda.manual_seed(sd)
        torch.cuda.manual_seed_all(sd)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        self.rng_model = np.random.default_rng(sd)

    def reset(self):
        self.st_time = time.time()
        #rng_model = np.random.RandomState(self.seed_)
        if self.env_zero_init:
            click_reset = np.zeros(self.obs_dim, dtype=np.int)
        else:
            click_reset = self.rng_model.choice(np.arange(0, self.num_candidates, 1), self.obs_dim)
        if self.use_rating:
            rating_reset = np.zeros(self.obs_dim, dtype=np.int)
        else:
            rating_reset = None
        # click_reset = np.random.choice(np.arange(0, self.num_candidates, 1), self.obs_dim)
        # print('click reset', click_reset)
        self.t = -1
        self.done = False
        if self.use_budget:
            obs = dict(
                click=np.zeros(self.obs_dim, dtype=np.float),   # should not use map_action
                agn_id=np.zeros(self.obs_dim, dtype=np.int),
            )
        else:
            if self.use_rating:
                obs = dict(
                    click=self.map_action(click_reset),   # should not use map_action
                    rating=rating_reset,
                    id=np.arange(0, self.obs_dim, 1),
                )
            else:
                obs = dict(
                    click=self.map_action(click_reset),   # should not use map_action
                    id=np.arange(0, self.obs_dim, 1),
                )
        if self.use_budget:
            obs_list = self.obs(self.t, obs['click'].reshape([self.obs_dim, 1]))
        else:
            if rating_reset is not None:
                rating_reset = rating_reset.reshape([self.obs_dim, 1])
            obs_list = self.obs(self.t, self.map_action(click_reset).reshape([self.obs_dim, 1]), rating_reset)
        self.t += 1
        self.last_reward_list = [self.raw_r]

        return obs

    def map_action(self, act):
        """
        :param act: the received action of env
        :return: the used action by the agent (plus the prefix invaid symbol)
        """
        return np.array(act) + self.act_mask_num

    def step(self, actions):
        """
        :param actions:
        :return: [n_agent]
        """
        #print('act', actions, self.obs_dim)
        # consistent with pretrained action space (also has padding)
        # st_time = time.time()
        ratings = None
        if self.use_rating and self.use_budget == 0:
            actions, ratings = np.split(actions, 2, axis=1)

        if self.use_budget:
            # print('*' * 10, 'actions', '*' * 10)
            # print(actions)
            obs_list, rat_list = self.obs(self.t, actions, ratings)
        else:
            obs_list, rat_list = self.obs(self.t, self.map_action(actions), ratings)
        #print('obs_list', self.t, obs_list, rat_list)

        self.t += 1
        reward, cum_r = self.reward_func(obs_list, self.last_reward_list, rat_list)
        self.last_reward_list.append(cum_r)

        # self.f_order_list.append(f_list)
        # self.s_order_list.append(s_list)
        info = {}
        # print(self.t, self.time_budget)
        if self.t == self.max_time_budget:
            # print('actions', actions)
            # print('obs_list', obs_list)
            # exit()
            print('one episode time', time.time() - self.st_time)
            self.done = True

        if self.use_budget:
            obs = dict(
                click=np.array(actions.reshape(self.obs_dim)),
                agn_id=np.array([self.t] * self.obs_dim),
            )
        else:
            if self.use_rating:
                obs = dict(
                    click=np.array(self.map_action(actions).reshape(self.obs_dim)),
                    rating=np.array(ratings.reshape(self.obs_dim)),
                    id=np.arange(0, self.obs_dim, 1),
                )
            else:
                obs = dict(
                    click=np.array(self.map_action(actions).reshape(self.obs_dim)),
                    id=np.arange(0, self.obs_dim, 1),
                )
        # print('actions', actions)
        # print('obs', obs)
        # exit()
        # ed_time = time.time()
        # print('ed - st time', ed_time - st_time)
        #print('env obs', obs)
        return obs, reward, self.done, info