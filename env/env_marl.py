import gym
import numpy as np
import torch
import env.observation
import env.reward
import time
from gym import spaces
import random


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
        self.last_reward_list = [[]]

        self.action_space = spaces.Box(low=0, high=config['n_vocab'], shape=(self.obs_dim,), dtype=np.int32)

    def reset(self):
        self.st_time = time.time()
        click_reset = self.rng_model.choice(np.arange(0, self.num_candidates, 1), self.obs_dim)
        if self.use_rating:
            rating_reset = np.zeros(self.obs_dim, dtype=np.int)
        else:
            rating_reset = None
        self.t = -1
        self.done = False
        if self.use_budget:
            obs = dict(
                click=np.zeros(self.obs_dim, dtype=np.float),
                agn_id=np.zeros(self.obs_dim, dtype=np.int),
            )
        else:
            if self.use_rating:
                obs = dict(
                    click=self.map_action(click_reset),
                    rating=rating_reset,
                    id=np.arange(0, self.obs_dim, 1),
                )
            else:
                obs = dict(
                    click=self.map_action(click_reset),
                    id=np.arange(0, self.obs_dim, 1),
                )
        if self.use_budget:
            obs_list = self.obs(self.t, obs['click'].reshape([self.obs_dim, 1]))
        else:
            if rating_reset is not None:
                rating_reset = rating_reset.reshape([self.obs_dim, 1])
            obs_list = self.obs(self.t, self.map_action(click_reset).reshape([self.obs_dim, 1]), rating_reset)
        self.t += 1
        self.last_reward_list = [[]]

        return obs

    def map_action(self, act):

        return np.array(act) + self.act_mask_num

    def step(self, actions):

        ratings = None
        if self.use_rating and self.use_budget == 0:
            actions, ratings = np.split(actions, 2, axis=1)

        if self.use_budget:
            obs_list, rat_list = self.obs(self.t, actions, ratings)
        else:
            obs_list, rat_list = self.obs(self.t, self.map_action(actions), ratings)

        self.t += 1
        reward, cum_r = self.reward_func(obs_list, self.last_reward_list, rat_list)
        self.last_reward_list.append(cum_r)

        info = {}
        if self.t == self.max_time_budget:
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
        return obs, reward, self.done, info
