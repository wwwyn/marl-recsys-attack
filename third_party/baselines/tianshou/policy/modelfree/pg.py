import torch
import numpy as np
from typing import Any, Dict, List, Type, Union, Optional

from tianshou.policy import BasePolicy
from tianshou.data import Batch, ReplayBuffer, to_torch_as, to_numpy
from tianshou.utils import RunningMeanStd
from tianshou.data import to_torch
from torch import nn
from network.util import gumbel_softmax
import torch.nn.functional as F


class PGPolicy(BasePolicy):
    """Implementation of REINFORCE algorithm.

    :param torch.nn.Module model: a model following the rules in
        :class:`~tianshou.policy.BasePolicy`. (s -> logits)
    :param torch.optim.Optimizer optim: a torch.optim for optimizing the model.
    :param dist_fn: distribution class for computing the action.
    :type dist_fn: Type[torch.distributions.Distribution]
    :param float discount_factor: in [0, 1]. Default to 0.99.
    :param bool action_scaling: whether to map actions from range [-1, 1] to range
        [action_spaces.low, action_spaces.high]. Default to True.
    :param str action_bound_method: method to bound action to range [-1, 1], can be
        either "clip" (for simply clipping the action), "tanh" (for applying tanh
        squashing) for now, or empty string for no bounding. Default to "clip".
    :param Optional[gym.Space] action_space: env's action space, mandatory if you want
        to use option "action_scaling" or "action_bound_method". Default to None.
    :param lr_scheduler: a learning rate scheduler that adjusts the learning rate in
        optimizer in each policy.update(). Default to None (no lr_scheduler).

    .. seealso::

        Please refer to :class:`~tianshou.policy.BasePolicy` for more detailed
        explanation.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optim: torch.optim.Optimizer,
        dist_fn: Type[torch.distributions.Distribution],
        discount_factor: float = 0.99,
        max_grad_norm: Optional[float] = None,
        reward_normalization: bool = False,
        action_scaling: bool = True,
        action_bound_method: str = "clip",
        lr_scheduler: Optional[torch.optim.lr_scheduler.LambdaLR] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(action_scaling=action_scaling,
                         action_bound_method=action_bound_method, **kwargs)
        self.actor = model
        self.optim = optim
        self.lr_scheduler = lr_scheduler
        self.dist_fn = dist_fn
        assert 0.0 <= discount_factor <= 1.0, "discount factor should be in [0, 1]"
        self._gamma = discount_factor
        self._rew_norm = reward_normalization
        self.ret_rms = RunningMeanStd()
        self._eps = 1e-8
        self.action_num = kwargs["action_num"]
        self.act_mask_num = kwargs["act_mask_num"]
        self._grad_norm = max_grad_norm

    def process_fn(
        self, batch: Batch, buffer: ReplayBuffer, indice: np.ndarray
    ) -> Batch:
        r"""Compute the discounted returns for each transition.

        .. math::
            G_t = \sum_{i=t}^T \gamma^{i-t}r_i

        where :math:`T` is the terminal time step, :math:`\gamma` is the
        discount factor, :math:`\gamma \in [0, 1]`.
        """
        # for k in batch.keys():
        #     print(k, batch[k].shape)
        # exit()
        rew = batch.rew.flatten()
        v_s_ = np.full(rew.shape, self.ret_rms.mean)
        # v_s_ = np.zeros_like(rew)
        # print("v_s_shape", v_s_.shape)
        unnormalized_returns, _ = self.compute_episodic_return(
            batch, buffer, indice, v_s_=v_s_, gamma=self._gamma, gae_lambda=1.0)

        # print("unnormalized_returns", unnormalized_returns)
        # print(self.ret_rms.mean)
        # print(self.ret_rms.var)
        if self._rew_norm:
            batch.returns = (unnormalized_returns - self.ret_rms.mean) / \
                np.sqrt(self.ret_rms.var + self._eps)
            self.ret_rms.update(unnormalized_returns)
            # print('norm', batch.returns[0: 2])
        else:
            batch.returns = unnormalized_returns
        # print("normalize returns", batch.returns)
        rew_shape = batch.rew.shape
        batch.returns = batch.returns.reshape(rew_shape)
        # print('return shape', batch.returns.shape)
        # exit()
        return batch

    def forward(
        self,
        batch: Batch,
        state: Optional[Union[dict, Batch, np.ndarray]] = None,
        **kwargs: Any,
    ) -> Batch:
        """Compute action over the given batch data.

        :return: A :class:`~tianshou.data.Batch` which has 4 keys:

            * ``act`` the action.
            * ``logits`` the network's raw output.
            * ``dist`` the action distribution.
            * ``state`` the hidden state.

        .. seealso::

            Please refer to :meth:`~tianshou.policy.BasePolicy.forward` for
            more detailed explanation.
        """
        inp_lens = None
        if 'ep_lens' in batch.keys():
            inp_lens = batch['ep_lens']
        logits, h = self.actor(batch.obs, inp_len=inp_lens, state=state)
        logit_shape = logits.shape
        # [b, n, T, 1] * [n, voc]
        # [train_env_num, n_user, out] or [n_user * n_episode, T, out]
        # logit_shape = logits.shape
        # print('logits_shape', logit_shape)
        # print(torch.max(logits))
        if torch.isnan(torch.max(logits)):
            print('obs', batch.obs)
            print('logits', logits)
        # if isinstance(logits, tuple):
        #     dist = self.dist_fn(logits=logits)
        # else:
        #     dist = self.dist_fn(logits=logits)
        # print('forward obs', batch.obs.click[0: 2])
        # print("forward logits", logits[0][0: 2])
        # print("forward probs", dist.probs[0][0: 2])
        # print("state", state)
        # for action mask
        # act = dist.sample()
        logits = logits.reshape(np.prod(logit_shape[:len(logit_shape) - 1]), -1)
        action_mask = np.ones(logits.shape, dtype=bool)
        action_mask[..., 0:self.act_mask_num] = False
        # min_value = logits.min() - logits.max() - 1.0
        min_value = -9999999
        # print('before logits', logits[..., 0: 5])
        logits = logits + to_torch_as(1 - action_mask, logits) * min_value
        # print('after logits', logits[..., 0: 5])
        if isinstance(logits, tuple):
            dist = self.dist_fn(logits=logits.reshape(logit_shape))
        else:
            dist = self.dist_fn(logits=logits.reshape(logit_shape))
        current_probs = dist.probs
        # print(current_probs[..., 0: 5])
        # print('logits', logits - logits.min())
        # attention the action index need to transform to ignore the pading index
        if self.training:
            # TODO check mask logit
            sample_logits = logits[..., self.act_mask_num:]
            act = torch.multinomial(sample_logits - sample_logits.min(), self.action_num) + self.act_mask_num
            # act = torch.multinomial(logits, self.action_num)
        else:
            act_v, act = torch.topk(logits, self.action_num)
            # act_v, act = torch.topk(logits, self.action_num)
            # print('topk_0', act_v[0], act[0])
            # print('topk_1', act_v[1], act[1])
        act = act.reshape(to_numpy(logit_shape).tolist()[:-1]+[-1])
        # print('act', self.training, act)
        return Batch(logits=logits, act=act, state=h, dist=dist)

    def learn(  # type: ignore
        self, batch: Batch, batch_size: int, repeat: int, **kwargs: Any
    ) -> Dict[str, List[float]]:
        """
        :param batch:
        obs_next [n_episode, T, n_user]
        obs [n_episode, T, n_user]
        done [n_episode, T]
        rew [n_episode, T, n_user]
        act [n_episode, T, n_user, action_num]
        info [n_episode, T]

        ep_lens [n_episode]
        ep_idxs [n_episode]
        returns [n_episode, T, n_user]
        :param batch_size:
        :param repeat:
        :param kwargs:
        :return:
        """
        losses, before_norm, after_norm, ret_, prob_, ret_mean = [], [], [], [], [], []

        # for k in batch.keys():
        #     print(k, batch[k].shape)
        # exit()

        # convert batch shape [n_episode, T, n_user] into [n_user * n_episode, T, 1]
        # rew_shape = batch.rew.shape
        # lens_list = np.tile([[x] for x in batch['ep_lens']], rew_shape[-1]).transpose().reshape(-1)
        # batch.ep_lens = lens_list
        # for k in batch.keys():
        #     if 'obs' in k:
        #         continue
        #     if len(batch[k].shape) > 2:
        #         batch_indx = np.arange(len(batch[k].shape))
        #         if isinstance(batch[k], np.ndarray):
        #             # print(k, batch[k].shape)
        #             # batch_indx = np.arange(len(batch[k].shape))
        #             batch[k] = batch[k].transpose([2, 0, 1] + list(batch_indx[3:]))
        #             # print([np.prod(batch[k].shape[0:2])])
        #             # print(batch[k].shape[2:])
        #             # print([np.prod(batch[k].shape[0:2])] + list(batch[k].shape[2:]))
        #             batch[k] = np.expand_dims(batch[k].reshape(
        #                 [np.prod(batch[k].shape[0:2])] + list(batch[k].shape[2:])), 2)
        #         elif isinstance(batch[k], torch.Tensor):
        #             # print(batch[k].shape)
        #             batch[k] = batch[k].permute([2, 0, 1] + list(batch_indx[3:]))
        #             batch[k] = batch[k].reshape(
        #                 [np.prod(batch[k].shape[0:2])] + list(batch[k].shape[2:])).unsqueeze(2)
        #
        # for k in batch.obs.keys():
        #     batch.obs[k] = batch.obs[k].transpose([2, 0, 1])
        #     batch.obs[k] = np.expand_dims(batch.obs[k].reshape(
        #         [np.prod(batch.obs[k].shape[0:2])] + list(batch.obs[k].shape[2:])), 2)
        #
        # for k in batch.obs_next.keys():
        #     batch.obs_next[k] = batch.obs_next[k].transpose([2, 0, 1])
        #     batch.obs_next[k] = np.expand_dims(batch.obs_next[k].reshape(
        #         [np.prod(batch.obs_next[k].shape[0:2])] + list(batch.obs_next[k].shape[2:])), 2)

        # rew_shape = batch.rew.shape
        #
        # for k in batch.info.keys():
        #     batch.info[k] = batch.info[k].reshape(rew_shape[0] * rew_shape[-1])
        #
        # for k in batch.policy.keys():
        #     batch.policy[k] = batch.policy[k].permute([3, 0, 1, 2, 4])
        #     batch.policy[k] = batch.policy[k].reshape(
        #         [np.prod(batch.policy[k].shape[0:2])] + list(batch.policy[k].shape[2:])).unsqueeze(2)

        # n_user = batch.rew.shape[-1]
        # batch_dons = batch.done.copy()  # [n_episode, T]
        # batch_dons = np.expand_dims(batch_dons, -1)
        # tile_dones = np.tile(batch_dons, [1, 1, n_user]).reshape(rew_shape)  # [n_episode, T, n_user]
        # # print(tile_dones[0, :, 0])
        # # exit()
        # batch.done = tile_dones
        #
        # for k in ['ep_lens', 'ep_idxs']:
        #     lens_list = np.tile([[x] for x in batch[k]], rew_shape[-1]).transpose().reshape(-1)
        #     batch[k] = lens_list
        #
        # for k in batch.keys():
        #     if 'obs' in k:
        #         continue
        #     if len(batch[k].shape) > 2:
        #         batch_indx = np.arange(len(batch[k].shape))
        #         if isinstance(batch[k], np.ndarray):
        #             # print(k, batch[k].shape)
        #             # batch_indx = np.arange(len(batch[k].shape))
        #             batch[k] = batch[k].transpose([2, 0, 1] + list(batch_indx[3:]))
        #             # print([np.prod(batch[k].shape[0:2])])
        #             # print(batch[k].shape[2:])
        #             # print([np.prod(batch[k].shape[0:2])] + list(batch[k].shape[2:]))
        #             batch[k] = np.expand_dims(batch[k].reshape(
        #                 [np.prod(batch[k].shape[0:2])] + list(batch[k].shape[2:])), 2)
        #         elif isinstance(batch[k], torch.Tensor):
        #             # print(batch[k].shape)
        #             batch[k] = batch[k].permute([2, 0, 1] + list(batch_indx[3:]))
        #             batch[k] = batch[k].reshape(
        #                 [np.prod(batch[k].shape[0:2])] + list(batch[k].shape[2:])).unsqueeze(2)
        #
        # for k in batch.obs.keys():
        #     batch.obs[k] = batch.obs[k].transpose([2, 0, 1])
        #     batch.obs[k] = np.expand_dims(batch.obs[k].reshape(
        #         [np.prod(batch.obs[k].shape[0:2])] + list(batch.obs[k].shape[2:])), 2)
        #
        # for k in batch.obs_next.keys():
        #     batch.obs_next[k] = batch.obs_next[k].transpose([2, 0, 1])
        #     batch.obs_next[k] = np.expand_dims(batch.obs_next[k].reshape(
        #         [np.prod(batch.obs_next[k].shape[0:2])] + list(batch.obs_next[k].shape[2:])), 2)

        # print(batch_size, len(batch))
        # for k in batch.keys():
        #     print(k, batch[k].shape)
        # # print(batch.info.shape)
        # # exit()
        # print(batch.obs.click[0: 10])
        # exit()
        for _ in range(repeat):
            cnt = 0
            for b in batch.split(batch_size, shuffle=True, merge_last=True):
                cnt += 1
                print('obs', cnt, np.squeeze(b.obs.click, -1))
                print('obs_next', cnt, np.squeeze(b.obs_next.click, -1))
                # print(b.act.shape)
                print('act', np.squeeze(b.act))
                # if cnt == 10:
                #     break
                # if (_ == 0 or _ == 1) and cnt == 1:
                #     print(_, cnt, b.obs)
                # if _ == 1:
                #     exit()
                self.optim.zero_grad()
                result = self(b)
                dist = result.dist
                a = to_torch_as(b.obs_next.click, result.act)
                ret = to_torch(b.returns, dtype=torch.float, device=result.act.device)

                logits_max = result.logits.max(dim=-1)
                print('#' * 10)
                print('raw logits', result.logits[0: 100])
                print('iter', _)
                # print(a[0:100])
                print('dist', dist.probs.shape, dist.probs[:, :, 0: 55])
                print('logits', logits_max[1][0:100])
                print('ret', torch.squeeze(ret, -1))
                print('rms mean', self.ret_rms.mean)
                print('#' * 10)

                # print(dist.log_prob(a).shape)
                # exit()
                # log_prob = dist.log_prob(a).reshape(len(ret), -1).transpose(0, 1)
                # print(a.shape, result.logits.shape, result.dist)
                # print('probs matrix', result.dist.probs)
                log_prob = dist.log_prob(a.squeeze(-1))
                # print('act', a)
                print('result probs', log_prob.exp())
                # print('log_prob_shape', log_prob.shape, ret.shape)
                l_k = self.action_num * (1 - torch.exp(log_prob)) ** (self.action_num - 1)
                # if ret.min() < 0:
                #     print(ret.min())
                #     print(b.rew)
                #     print('ret bellow zero', ret)
                #     exit()
                ent_loss = dist.entropy().mean()
                loss = -(log_prob * ret.squeeze(dim=-1)).mean() - ent_loss
                loss.backward()

                before_clip_total_norm = 0
                for p in self.actor.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        before_clip_total_norm += param_norm.item() ** 2
                before_clip_total_norm = before_clip_total_norm ** (1. / 2)

                if self._grad_norm:  # clip large gradient
                    nn.utils.clip_grad_norm_(
                        list(self.actor.parameters()),
                        max_norm=self._grad_norm)

                after_clip_total_norm = 0
                for p in self.actor.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        after_clip_total_norm += param_norm.item() ** 2
                after_clip_total_norm = after_clip_total_norm ** (1. / 2)

                self.optim.step()
                losses.append(loss.item())
                before_norm.append(before_clip_total_norm)
                after_norm.append(after_clip_total_norm)
                ret_.append(ret.mean().item())
                prob_.append(log_prob.mean().item())
                ret_mean.append(self.ret_rms.mean)
        # update learning rate if lr_scheduler is given
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()

        return {"loss": losses, "before_clip_norm": before_norm, "after_clip_norm": after_norm, "ret": ret_,
                "prob": prob_, "ret_mean": ret_mean}
