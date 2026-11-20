import pandas as pd
import numpy as np
from gym.spaces import Discrete, Box, Tuple, MultiDiscrete
import math
import json


class BaseObs(object):

    def __init__(self, config):
        self._observation_space = None

    def get_space(self):
        """ """
        return self._observation_space

    def get_obs(self, t):
        pass


class MultiObs(BaseObs):

    def __init__(self, config):
        self.agent_num = config["agn_num"]

    def __call__(self, *args, **kargs):
        return self.get_obs(*args, **kargs)

    def get_obs(
        self, t, actions, ratings=None, *args, **kargs,
    ):
        if t == -1:
            self.obs_list = []
            self.rating_list = []
        self.obs_list.append(actions)
        if ratings is not None:
            self.rating_list.append(ratings)
        rat_state = None
        if len(self.obs_list) > 1:
            obs_state = np.concatenate(self.obs_list, axis=1)
            if ratings is not None:
                rat_state = np.concatenate(self.rating_list, axis=1)
        else:
            obs_state = np.array(self.obs_list)
            if ratings is not None:
                rat_state = np.array(self.rating_list)

        return obs_state, rat_state

    def _padding(self, array, length):
        if len(array.shape) > 1:
            return np.concatenate((array, np.tile(np.zeros_like(array[0]), [length - len(array), 1])), axis=0,)
        else:
            return np.concatenate([array, np.repeat(0, length - len(array))])