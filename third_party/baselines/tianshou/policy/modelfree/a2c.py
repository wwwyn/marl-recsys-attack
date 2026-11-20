import torch
import numpy as np
from torch import nn
import torch.nn.functional as F
from typing import Any, Dict, List, Type, Optional

from tianshou.policy import PGPolicy
from tianshou.data import Batch, ReplayBuffer, to_torch_as, to_numpy


class A2CPolicy(PGPolicy):
    """Implementation of Synchronous Advantage Actor-Critic. arXiv:1602.01783.

    :param torch.nn.Module actor: the actor network following the rules in
        :class:`~tianshou.policy.BasePolicy`. (s -> logits)
    :param torch.nn.Module critic: the critic network. (s -> V(s))
    :param torch.optim.Optimizer optim: the optimizer for actor and critic network.
    :param dist_fn: distribution class for computing the action.
    :type dist_fn: Type[torch.distributions.Distribution]
    :param float discount_factor: in [0, 1]. Default to 0.99.
    :param float vf_coef: weight for value loss. Default to 0.5.
    :param float ent_coef: weight for entropy loss. Default to 0.01.
    :param float max_grad_norm: clipping gradients in back propagation. Default to
        None.
    :param float gae_lambda: in [0, 1], param for Generalized Advantage Estimation.
        Default to 0.95.
    :param bool reward_normalization: normalize estimated values to have std close to
        1. Default to False.
    :param int max_batchsize: the maximum size of the batch when computing GAE,
        depends on the size of available memory and the memory cost of the
        model; should be as large as possible within the memory constraint.
        Default to 256.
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
        actor: torch.nn.Module,
        critic: torch.nn.Module,
        optim: torch.optim.Optimizer,
        dist_fn: Type[torch.distributions.Distribution],
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
        max_grad_norm: Optional[float] = None,
        gae_lambda: float = 0.95,
        max_batchsize: int = 8,  # n_episode [xTxn_user]
        **kwargs: Any
    ) -> None:
        super().__init__(actor, optim, dist_fn, **kwargs)
        self.critic = critic
        assert 0.0 <= gae_lambda <= 1.0, "GAE lambda should be in [0, 1]."
        self._lambda = gae_lambda
        self._weight_vf = vf_coef
        self._weight_ent = ent_coef
        self._grad_norm = max_grad_norm
        self._batch = max_batchsize

    def process_fn(
        self, batch: Batch, buffer: ReplayBuffer, indice: np.ndarray
    ) -> Batch:
        batch = self._compute_returns(batch, buffer, indice)
        batch.act = to_torch_as(batch.act, batch.v_s)
        return batch

    def _compute_returns(
        self, batch: Batch, buffer: ReplayBuffer, indice: np.ndarray
    ) -> Batch:
        v_s, v_s_ = [], []
        with torch.no_grad():
            # print('*' * 10)
            # for k in batch.keys():
            #     print(k, batch[k].shape)
            # print('*' * 10)
            for b in batch.split(self._batch, shuffle=False, merge_last=True):
                v_ = self.critic(b.obs_full, b.ep_full_lens)
                for k in b.keys():
                    print(k, b[k].shape)
                # print('v_shape', v_.shape, self._batch)
                # print('b lens', b.ep_lens)
                v_s_list = []
                v_s_next_list = []
                x_sum = 0
                for x, y in zip(b.ep_lens, b.ep_full_lens):
                    v_s_list.append(v_[x_sum: x_sum + x])
                    v_s_next_list.append(v_[x_sum + 1: x_sum + x + 1])
                    x_sum += y
                v_s.append(torch.stack(v_s_list, 0))
                v_s_.append(torch.stack(v_s_next_list, 0))
                # print('v_s', v_s[-1])
                # print('v_s_', v_s_[-1])
                # exit()
                # v_s.append(self.critic(b.obs, b.ep_lens))
                # v_s_.append(self.critic(b.obs_next, b.ep_lens))
        batch.v_s = torch.cat(v_s, dim=0).flatten()  # old value
        v_s = batch.v_s.cpu().numpy()
        v_s_ = torch.cat(v_s_, dim=0).flatten().cpu().numpy()
        # print('obs_shape', batch.obs.shape) #[n_episode, T, n_user]
        # print('v_s_shape', batch.v_s.shape) #[n_user * n_episode * T]
        # exit()
        # when normalizing values, we do not minus self.ret_rms.mean to be numerically
        # consistent with OPENAI baselines' value normalization pipeline. Emperical
        # study also shows that "minus mean" will harm performances a tiny little bit
        # due to unknown reasons (on Mujoco envs, not confident, though).
        # print('v_s', v_s[0: 20])
        # print('v_s_', v_s_[0: 20])
        # print('#' * 10)
        if self._rew_norm:  # unnormalize v_s & v_s_
            v_s = v_s * np.sqrt(self.ret_rms.var + self._eps)
            v_s_ = v_s_ * np.sqrt(self.ret_rms.var + self._eps)
        unnormalized_returns, advantages = self.compute_episodic_return(
            batch, buffer, indice, v_s_, v_s,
            gamma=self._gamma, gae_lambda=self._lambda)  # base.py
        # print('rms.var', self.ret_rms.var)
        # print('v_s', v_s[0: 20])
        # print('v_s_', v_s_[0: 20])
        # print('@' * 10)
        if self._rew_norm:
            batch.returns = unnormalized_returns / \
                np.sqrt(self.ret_rms.var + self._eps)
            self.ret_rms.update(unnormalized_returns)
        else:
            batch.returns = unnormalized_returns

        rew_shape = batch.rew.shape
        batch.v_s = batch.v_s.reshape(rew_shape)
        batch.v_s_ = v_s_.reshape(rew_shape)
        returns_ = batch.returns.reshape(rew_shape)
        advantages_ = advantages.reshape(rew_shape)
        batch.returns = to_torch_as(returns_, batch.v_s)
        batch.adv = to_torch_as(advantages_, batch.v_s)
        # print('v_s', type(batch.v_s[0].squeeze(-1)))
        # print('v_s_', type(batch.v_s_[0].squeeze(-1)))
        # if np.abs(to_numpy(batch.v_s_[0][0]) - to_numpy(batch.v_s[0][1])) > 1e-4:
        #     print('a2c')
        #     print('v_s', batch.v_s[0].squeeze(-1))
        #     print('v_s_', batch.v_s_[0].squeeze(-1))
        #     exit()
        # exit()
        return batch

    def learn(  # type: ignore
        self, batch: Batch, batch_size: int, repeat: int, **kwargs: Any
    ) -> Dict[str, List[float]]:
        losses, actor_losses, vf_losses, ent_losses = [], [], [], []
        before_norm, after_norm, ratio_, prob_, ret_mean, v_, ret_ = [], [], [], [], [], [], []
        for _ in range(repeat):
            for b in batch.split(batch_size, merge_last=True):
                # calculate loss for actor
                # dist = self(b).dist
                result = self(b)
                dist = result.dist
                a = to_torch_as(b.obs_next.click, result.act)
                log_prob = dist.log_prob(a.squeeze(-1))

                logits_max = result.logits.max(dim=-1)
                # print('#' * 10)
                # print('raw logits', result.logits[0: 100])
                # print('iter', _)
                # # print(a[0:100])
                # print('dist', dist.probs.shape, dist.probs[:, :, 0: 55])
                print('logits', logits_max[1][0:100])
                # print('rms mean', self.ret_rms.mean)
                # print('#' * 10)

                # print('before norm adv', b.adv.squeeze(-1))

                mean, std = b.adv.mean(), b.adv.std()
                b.adv = (b.adv - mean) / std  # per-batch norm
                # print('adv', b.adv.squeeze(-1))

                # log_prob = dist.log_prob(b.act).reshape(len(b.adv), -1).transpose(0, 1)
                actor_loss = -(log_prob * b.adv.squeeze(dim=-1)).mean()
                # calculate loss for critic
                # value = self.critic(b.obs).flatten()
                value = self.critic(b.obs, b.ep_lens)
                value = value.reshape(b.returns.shape)
                vf_loss = F.mse_loss(b.returns, value)
                # calculate regularization and overall loss
                ent_loss = dist.entropy().mean()
                loss = actor_loss + self._weight_vf * vf_loss \
                    - self._weight_ent * ent_loss
                self.optim.zero_grad()
                loss.backward()

                before_clip_total_norm = 0
                for p in list(self.actor.parameters()) + list(self.critic.parameters()):
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        before_clip_total_norm += param_norm.item() ** 2
                before_clip_total_norm = before_clip_total_norm ** (1. / 2)

                if self._grad_norm:  # clip large gradient
                    nn.utils.clip_grad_norm_(
                        list(self.actor.parameters()) + list(self.critic.parameters()),
                        max_norm=self._grad_norm)

                after_clip_total_norm = 0
                for p in list(self.actor.parameters()) + list(self.critic.parameters()):
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        after_clip_total_norm += param_norm.item() ** 2
                after_clip_total_norm = after_clip_total_norm ** (1. / 2)

                self.optim.step()
                actor_losses.append(actor_loss.item())
                vf_losses.append(vf_loss.item())
                ent_losses.append(ent_loss.item())
                losses.append(loss.item())

                before_norm.append(before_clip_total_norm)
                after_norm.append(after_clip_total_norm)
                prob_.append(log_prob.exp().mean().item())
                ret_mean.append(self.ret_rms.mean)
                v_.append(value.mean().item())
                ret_.append(b.returns.mean().item())
        # update learning rate if lr_scheduler is given
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()

        return {
            "loss": losses,
            "loss/actor": actor_losses,
            "loss/vf": vf_losses,
            "loss/ent": ent_losses,
            "before_clip_norm": before_norm,
            "after_clip_norm": after_norm,
            "prob": prob_,
            "ret_mean": ret_mean,
            "value": v_,
            "return": ret_,
        }
