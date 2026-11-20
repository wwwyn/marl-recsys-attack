import copy
from typing import Any, Dict, Type, Union, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta, Normal

from tianshou.policy import BasePolicy
from tianshou.data import Batch, ReplayBuffer, to_torch, to_torch_as, to_numpy


class PGMarlPolicy(BasePolicy):

    def __init__(
        self,
        model: torch.nn.Module,
        optim: torch.optim.Optimizer,
        dist_fn: Type[torch.distributions.Distribution],
        max_grad_norm: Optional[float] = None,
        reward_normalization: bool = False,
        action_scaling: bool = True,
        action_bound_method: str = "clip",
        lr_scheduler: Optional[torch.optim.lr_scheduler.LambdaLR] = None,
        is_meta: bool = False,
        is_rating: bool = False,
        is_budget: bool = False,
        device=torch.device("cpu"),
        use_hier: bool = False,
        split_trunk: int = 10,
        **kwargs: Any,
    ) -> None:
        super().__init__(action_scaling=action_scaling,
                         action_bound_method=action_bound_method, **kwargs)
        self.actor = model
        self.optim = optim
        self.lr_scheduler = lr_scheduler
        self.dist_fn = dist_fn
        self._eps = 1e-8
        self.action_num = kwargs["action_num"]
        self.act_mask_num = kwargs["act_mask_num"]
        self._grad_norm = max_grad_norm
        self.is_meta = is_meta
        self.is_rating = is_rating
        self.is_budget = is_budget
        self.device = device
        self.use_hier = use_hier
        self.split_trunk = split_trunk
        self.agent_num = kwargs["agn_num"]
        self.split_time = kwargs["split_time"]
        self.meta_act_num = kwargs["meta_act_num"]
        self.attack_list_file = kwargs['attack_list_file']
        self.attack_res_file = kwargs['attack_res_file']
        self.shell_path_write = kwargs['shell_path_write']
        self.id2token = kwargs['id2token']
        self.clust_num_list = kwargs['clust_num_list']
        self.min_ratio = kwargs['min_ratio']
        self.max_ratio = kwargs['max_ratio']
        self.budget_dist_name = kwargs['budget_dist_name']
        self.test_repeat = kwargs['test_repeat']

    def forward(
            self,
            batch: Batch,
            state: Optional[Union[dict, Batch, np.ndarray]] = None,
            group_select=None,
            item_act=None,
            sample_num=None,
            his_act_list=None,
            his_group_act_list=None,
            **kwargs: Any,
    ) -> Batch:

        inp_lens = None
        if 'ep_lens' in batch.keys():
            inp_lens = batch['ep_lens']
        if self.is_budget:
            if his_act_list is not None:

                if len(his_act_list[0]):
                    his_act = np.array(his_act_list)
                    sum_his_act = his_act.sum(axis=1, keepdims=True)
                    his_act_shape = np.shape(his_act_list)
                    rest_t = self.agent_num - his_act_shape[1] - 1
                    rest_t_min = np.ones((his_act_shape[0], rest_t, his_act_shape[2]), dtype=np.float) * self.min_ratio
                    sum_rest_t_min = rest_t_min.sum(axis=1, keepdims=True)

                    sum_budget = np.concatenate((sum_his_act, sum_rest_t_min), axis=1).sum(axis=1, keepdims=True)
                else:
                    rest_t = self.agent_num - 1
                    rest_t_min = np.ones((np.shape(batch.obs.agn_id)[0], rest_t, 1), dtype=np.float) * self.min_ratio
                    sum_budget = rest_t_min.sum(axis=1, keepdims=True)
                sum_budget_minus = 1 - sum_budget
                if len(his_act_list[0]):
                    remain_budget = 1 - np.array(his_act_list).sum(axis=1)
                else:
                    remain_budget = np.ones(np.shape(batch.obs.click), dtype=np.float)
            else:
                remain_budget = batch.remain_budget

            dist_a, dist_b = self.actor(batch.obs, remain_budget)

            recale_mean = None
            act = None
            if his_act_list is not None:
                if rest_t:
                    upper_budget_limit = np.minimum(self.max_ratio, sum_budget_minus)
                    lower_budget_limit = np.ones(np.shape(upper_budget_limit)) * self.min_ratio
                else:
                    recale_mean = sum_budget_minus
                    act = sum_budget_minus
            else:
                sum_budget_minus = batch.sum_budget_minus
                upper_budget_limit = batch.upper_budget_limit
                lower_budget_limit = batch.lower_budget_limit

            if act is None:
                upper_budget_limit = torch.tensor(upper_budget_limit, dtype=torch.float32).to(self.device)
                lower_budget_limit = torch.tensor(lower_budget_limit, dtype=torch.float32).to(self.device)

                if self.budget_dist_name == 'gaussian':
                    recale_mean = lower_budget_limit + (dist_a + 1) * (upper_budget_limit - lower_budget_limit) / 2
                    mean = recale_mean

                    dist = Normal(recale_mean, dist_b)
                elif self.budget_dist_name == 'beta':
                    mean = dist_a / (dist_a + dist_b)
                    dist = Beta(dist_a, dist_b)

                if self.training:
                    act = dist.sample()
                else:
                    act = dist.mode
                act_wo_trans = act

                if self.budget_dist_name == 'gaussian':
                    act = torch.clamp(act, lower_budget_limit, upper_budget_limit)
                elif self.budget_dist_name == 'beta':
                    act = lower_budget_limit + (upper_budget_limit - lower_budget_limit) * act
            else:
                mean = torch.tensor(recale_mean, dtype=torch.float32).to(self.device)
                act_wo_trans = torch.ones_like(mean, dtype=torch.float32).to(self.device) * self._eps
                upper_budget_limit = mean
                lower_budget_limit = mean
                if self.budget_dist_name == 'gaussian':
                    dist = Normal(mean, dist_b)
                elif self.budget_dist_name == 'beta':
                    mean = dist_a / (dist_a + dist_b)
                    dist = Beta(dist_a, dist_b)
            logits = mean
            h = None
            return Batch(logits=logits, act=act, act_wo_trans=act_wo_trans, state=h, dist=dist, remain_budget=remain_budget,
                         lower_budget_limit=lower_budget_limit, upper_budget_limit=upper_budget_limit,
                         sum_budget_minus=sum_budget_minus)
        else:
            if self.is_rating:
                logits, h = self.actor(batch.obs, inp_len=inp_lens, state=state, group_act=group_select, item_act=item_act)
            else:
                logits, h = self.actor(batch.obs, inp_len=inp_lens, state=state, group_act=group_select)
            logit_shape = logits.shape
            min_value = -9999999
            if group_select is not None:
                if self.use_hier:
                    group_act = to_torch(group_select, dtype=torch.int64, device=logits.device)
                    group_act_mask = F.one_hot(group_act, self.meta_act_num).to(dtype=torch.float32)
                    group_act_mask = group_act_mask.reshape(to_numpy(logit_shape).tolist()[:-1] + [-1])

                    if len(group_act_mask.shape) < 4:
                        masked_group_act = torch.einsum('ija,jva->ijv', group_act_mask, self.actor.policy_mask)
                    else:
                        masked_group_act = torch.einsum('ijka,jva->ijkv', group_act_mask, self.actor.policy_mask)

                    masked_group_act = masked_group_act.detach()

                else:
                    masked_group_act = np.ones(logits.shape, dtype=bool)

                masked_group_act[..., 0:self.act_mask_num] = 0
                logits = logits + to_torch_as(1 - masked_group_act, logits) * min_value

            if not self.test_repeat and not self.is_meta and not self.training and his_act_list is not None:
                if len(his_act_list[0]):
                    mask_repeat = torch.ones(logits.shape, dtype=torch.float)
                    mask_repeat.scatter_(2, torch.tensor(his_act_list).permute(0, 2, 1), 0)
                    mask_repeat[..., 0:self.act_mask_num] = 0
                    logits = logits + to_torch_as(1 - mask_repeat, logits) * min_value

            if not self.test_repeat and self.is_meta and not self.training and his_group_act_list is not None:
                if len(his_group_act_list[0]):
                    g_act = torch.tensor(his_group_act_list).permute(0, 2, 1)

                    mask_repeat = torch.zeros(logits.shape, dtype=torch.int)
                    for i in range(len(self.clust_num_list)):
                        t_num = torch.tensor(self.clust_num_list[i])
                        mask_g_repeat_i = (g_act == i).sum(-1) >= t_num
                        mask_repeat[..., i] = mask_g_repeat_i

                    logits = logits + to_torch_as(mask_repeat, logits) * min_value


            logits = logits.reshape(np.prod(logit_shape[:len(logit_shape) - 1]), -1)


            if isinstance(logits, tuple):
                dist = self.dist_fn(logits=logits.reshape(logit_shape))
            else:
                dist = self.dist_fn(logits=logits.reshape(logit_shape))
            current_probs = dist.probs
            if sample_num is None:
                sample_num = self.action_num

            if self.training:
                act = dist.sample()

            else:
                act_v, act = torch.topk(logits, sample_num)

            act = act.reshape(to_numpy(logit_shape).tolist()[:-1] + [-1])
        return Batch(logits=logits, act=act, state=h, dist=dist)

    def update(
        self, sample_size: int,
            buffer: Optional[ReplayBuffer],
            result: Dict[str, Any],
            batch = None,
            indice = None,
            **kwargs: Any
    ) -> Dict[str, Any]:
        if batch is None:
            print('error batch should not be none')
            exit()
        self.updating = True

        batch = self.process_fn(batch, buffer, indice)

        if not self.is_budget and self.split_trunk:
            trunk_time = self.split_time
            train_batch = Batch()
            train_batch.act = copy.deepcopy(batch.act.squeeze(-1).cpu())
            train_batch.group_act = copy.deepcopy(batch.group_act.squeeze(-1))
            train_batch.original_act = copy.deepcopy(batch.original_act.squeeze(-1))
            if self.is_rating:
                train_batch.rating_act = copy.deepcopy(batch.rating_act.squeeze(-1))

            train_batch.mask = copy.deepcopy(batch.mask)
            train_batch.obs = copy.deepcopy(batch.obs)
            train_batch.obs_next = copy.deepcopy(batch.obs_next)
            train_batch.rew = copy.deepcopy(batch.rew)
            train_batch.adv = batch.adv.cpu()
            train_batch.logp_old = batch.logp_old.cpu()
            t_ = train_batch.shape[2]
            batch_list = []

            for ti in range(0, t_, trunk_time):
                batch_list.append(train_batch[:, :, ti: ti + trunk_time])

            if self.is_meta:
                for i in range(len(batch_list)):
                    b_c = {}
                    for k in batch.policy.keys():
                        p_shape = batch.policy[k].shape
                        b_c[k] = torch.zeros([p_shape[0]] + list(p_shape[2:]))
                    batch_list[i]['policy'] = Batch(b_c)

                for k in batch.policy.keys():

                    p_shape = batch.policy[k].shape

                    batch_list[0].policy[k] = torch.zeros([p_shape[0]] + list(p_shape[2:]))

                    cnt_i = 1
                    for time_index in range(trunk_time, p_shape[1], trunk_time):

                        batch_list[cnt_i].policy[k] = batch.policy[k][:, time_index - 1, ...]
                        cnt_i += 1

            train_batch = Batch.cat(batch_list)

            if self.is_meta:
                for k in batch.policy.keys():
                    batch.policy[k] = train_batch.policy[k]
            else:
                train_batch.policy = batch.policy
            train_batch.ep_lens = np.ones_like(batch.ep_lens) * trunk_time


        else:
            train_batch = batch

        result = self.learn(train_batch, **kwargs)
        self.post_process_fn(batch, buffer, indice)
        batch.rew = copy.deepcopy(batch.original_rew)
        batch.act = copy.deepcopy(batch.original_act)
        self.updating = False

        return result
