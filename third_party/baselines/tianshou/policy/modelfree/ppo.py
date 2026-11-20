import torch
import numpy as np
from torch import nn
from typing import Any, Dict, List, Type, Optional

from tianshou.policy import A2CPolicy
from tianshou.data import Batch, ReplayBuffer, to_torch_as, to_torch, to_numpy


class PPOPolicy(A2CPolicy):
    r"""Implementation of Proximal Policy Optimization. arXiv:1707.06347.

    :param torch.nn.Module actor: the actor network following the rules in
        :class:`~tianshou.policy.BasePolicy`. (s -> logits)
    :param torch.nn.Module critic: the critic network. (s -> V(s))
    :param torch.optim.Optimizer optim: the optimizer for actor and critic network.
    :param dist_fn: distribution class for computing the action.
    :type dist_fn: Type[torch.distributions.Distribution]
    :param float discount_factor: in [0, 1]. Default to 0.99.
    :param float eps_clip: :math:`\epsilon` in :math:`L_{CLIP}` in the original
        paper. Default to 0.2.
    :param float dual_clip: a parameter c mentioned in arXiv:1912.09729 Equ. 5,
        where c > 1 is a constant indicating the lower bound.
        Default to 5.0 (set None if you do not want to use it).
    :param bool value_clip: a parameter mentioned in arXiv:1811.02553 Sec. 4.1.
        Default to True.
    :param bool advantage_normalization: whether to do per mini-batch advantage
        normalization. Default to True.
    :param bool recompute_advantage: whether to recompute advantage every update
        repeat according to https://arxiv.org/pdf/2006.05990.pdf Sec. 3.5.
        Default to False.
    :param float vf_coef: weight for value loss. Default to 0.5.
    :param float ent_coef: weight for entropy loss. Default to 0.01.
    :param float max_grad_norm: clipping gradients in back propagation. Default to
        None.
    :param float gae_lambda: in [0, 1], param for Generalized Advantage Estimation.
        Default to 0.95.
    :param bool reward_normalization: normalize estimated values to have std close
        to 1, also normalize the advantage to Normal(0, 1). Default to False.
    :param int max_batchsize: the maximum size of the batch when computing GAE,
        depends on the size of available memory and the memory cost of the model;
        should be as large as possible within the memory constraint. Default to 256.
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
        eps_clip: float = 0.2,
        dual_clip: Optional[float] = None,
        value_clip: bool = False,
        advantage_normalization: bool = True,
        recompute_advantage: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(actor, critic, optim, dist_fn, **kwargs)
        self._eps_clip = eps_clip
        assert dual_clip is None or dual_clip > 1.0, \
            "Dual-clip PPO parameter should greater than 1.0."
        self._dual_clip = dual_clip
        self._value_clip = value_clip
        if not self._rew_norm:
            assert not self._value_clip, \
                "value clip is available only when `reward_normalization` is True"
        self._norm_adv = advantage_normalization
        self._recompute_adv = recompute_advantage

    def process_fn(
        self, batch: Batch, buffer: ReplayBuffer, indice: np.ndarray
    ) -> Batch:
        # for k in batch.keys():
        #     print(k, batch[k].shape)
        # exit()
        # all bach shape for training is [n_episode, T, n_user]
        if self._recompute_adv:
            # buffer input `buffer` and `indice` to be used in `learn()`.
            self._buffer, self._indice = buffer, indice
        batch = self._compute_returns(batch, buffer, indice)

        # result = self(batch)
        batch.act = to_torch(batch.act, dtype=torch.int, device=batch.v_s.device)
        batch.obs_next.click = to_torch(batch.obs_next.click, dtype=torch.int, device=batch.v_s.device)

        # target_click = to_torch_as(batch.obs_next, batch.v_s)
        # target_click = target_click.permute(2, 0, 1).flatten()
        old_log_prob = []
        with torch.no_grad():
            for b in batch.split(self._batch, shuffle=False, merge_last=True):
                # print('b_obs_next', b.obs_next)
                old_log_prob.append(self(b).dist.log_prob(b.obs_next.click.squeeze(-1)))
        batch.logp_old = torch.cat(old_log_prob, dim=0)
        return batch

    def learn(  # type: ignore
        self, batch: Batch, batch_size: int, repeat: int, **kwargs: Any
    ) -> Dict[str, List[float]]:
        # TODO mask for return
        losses, clip_losses, vf_losses, ent_losses = [], [], [], []
        before_norm, after_norm, ratio_, prob_, ret_mean, v_, ret_ = [], [], [], [], [], [], []

        for step in range(repeat):
            cnt = 0
            if self._recompute_adv and step > 0:
                batch = self._compute_returns(batch, self._buffer, self._indice)  # a2c.py
            for b in batch.split(batch_size, merge_last=True):
                cnt += 1
                # print('v_s', b.v_s.squeeze(-1))
                # print('v_s_', b.v_s_.squeeze(-1))
                # exit()

                result = self(b)
                dist = result.dist
                logits_max = result.logits.max(dim=-1)
                print('#' * 10)
                # print('iter', _)
                # print(a[0:100])
                # print('dist', cnt, dist.probs.shape, dist.probs.sort()[0])
                print('logits', cnt, logits_max[1][0:100])
                # print('ret', cnt, torch.squeeze(b.returns, -1))
                # print('v_s', cnt, b.v_s.squeeze(-1))
                # print('v_s_', cnt, b.v_s_.squeeze(-1))
                # print('rew', cnt, b.rew.squeeze(-1))
                # print('rms mean', cnt, self.ret_rms.mean)
                a = to_torch_as(b.obs_next.click, result.act)
                log_prob = dist.log_prob(a.squeeze(-1))
                # print('act', a)
                # print('result probs', cnt, log_prob.exp())
                # print('#' * 10)
                # if np.abs(to_numpy(b.v_s_[0][0]) - to_numpy(b.v_s[0][1])) > 1e-4:
                #     print('ppo')
                #     print('v_s', cnt, b.v_s[0].squeeze(-1))
                #     print('v_s_', cnt, b.v_s_[0].squeeze(-1))
                #     exit()

                # calculate loss for actor
                dist = self(b).dist
                print('before norm adv', b.adv.squeeze(-1))
                if self._norm_adv:
                    mean, std = b.adv.mean(), b.adv.std()
                    b.adv = (b.adv - mean) / std  # per-batch norm
                    print('mean', mean, std)
                print('adv', b.adv.squeeze(-1))
                # print('obs click', cnt, np.squeeze(b.obs.click, -1))
                # print('obs_next_click', cnt, np.squeeze(b.obs_next.click, -1))
                # if b.adv.min() < 0:
                #     print(b.adv.min())
                #     print('adv bellow zero', b.adv)
                #     print('adv_norm', self._norm_adv)
                #     exit()

                ratio = (dist.log_prob(b.obs_next.click.squeeze(-1)) - b.logp_old).exp().float()

                current_probs = dist.log_prob(b.obs_next.click.squeeze(-1))

                c_p = current_probs.exp().detach().cpu().numpy()
                o_p = b.logp_old.exp().detach().cpu().numpy()
                # o_p = result.dist.log_prob(b.act.squeeze(-1)).exp().detach().cpu().numpy()
                # if cnt == 1:
                #     for i in range(len(c_p)):
                #         # print(c_p[i], o_p[i])
                #         # print(c_p[i] == o_p[i])
                #         # print(c_p[i])
                #         # print(len(c_p[i]))
                #         for j in range(len(c_p[i])):
                #             x = c_p[i][j]
                #             y = o_p[i][j]
                #             print(x, y, j)
                #             if np.abs(x - y) > 1e-7:
                #                 print('No equal' * 10)
                #                 print('repeat', step, cnt, i)
                #                 print(c_p[i][j], o_p[i][j])
                #                 print(c_p[i], o_p[i])
                #                 exit()

                # print('cur probs', current_probs[0: 2].exp())
                # print('old probs', b.logp_old[0: 2].exp())
                # exit()
                # print('origin ratio shape', ratio.shape, b.obs_next.click.shape)
                # ratio = ratio.reshape(ratio.size(0), -1).transpose(0, 1)
                # print('ratio, adv_shape', ratio.shape, b.adv.shape)
                # print('returns', b.returns)
                # print('adv', b.adv)
                # fixed bug surr1 shape problem (.squeeze(-1))
                surr1 = ratio * b.adv.squeeze(-1)
                surr2 = ratio.clamp(1.0 - self._eps_clip, 1.0 + self._eps_clip) * b.adv.squeeze(-1)
                if self._dual_clip:
                    clip1 = torch.min(surr1, surr2)
                    clip2 = torch.max(clip1, self._dual_clip * b.adv)
                    clip_loss = -torch.where(b.adv < 0, clip2, clip1).mean()
                else:
                    clip_loss = -torch.min(surr1, surr2).mean()
                # clip_loss = -(log_prob * b.adv.squeeze(dim=-1)).mean()
                # print('ratio shape', ratio.shape, surr1.shape, surr2.shape)
                # for k in b.keys():
                #     print(k, b[k].shape)
                # exit()
                # print('ac clip', -(log_prob * b.adv.squeeze(dim=-1))[0: 2])
                # print('adv', b.adv.squeeze(-1)[0: 2])
                # print('ppo clip', (-torch.min(surr1, surr2))[0: 2])
                # calculate loss for critic
                value = self.critic(b.obs, b.ep_lens)
                # print(self._weight_ent)
                # exit()
                # for k in b.keys():
                #     print(k, b[k].shape)
                # print('v_shape', v_shape)
                # print('obs_shape', b.obs.shape)
                # print('value shape', value.shape)
                value = value.reshape(b.returns.shape)
                if self._value_clip:
                    v_clip = b.v_s + (value - b.v_s).clamp(
                        -self._eps_clip, self._eps_clip)
                    vf1 = (b.returns - value).pow(2)
                    vf2 = (b.returns - v_clip).pow(2)
                    vf_loss = torch.max(vf1, vf2).mean()
                else:
                    vf_loss = (b.returns - value).pow(2).mean()

                # print('value', value[0: 2].squeeze(-1))
                # print('return', b.returns[0: 2].squeeze(-1))
                # calculate regularization and overall loss
                ent_loss = dist.entropy().mean()
                # need loss mask
                loss = clip_loss + self._weight_vf * vf_loss \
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

                # for name, parameters in self.actor.named_parameters():
                #     print(name, ':', parameters.size())
                # for name, parameters in self.critic.named_parameters():
                #     print(name, ':', parameters.size())
                # exit()
                self.optim.step()
                clip_losses.append(clip_loss.item())
                vf_losses.append(vf_loss.item())
                ent_losses.append(ent_loss.item())
                losses.append(loss.item())

                before_norm.append(before_clip_total_norm)
                after_norm.append(after_clip_total_norm)
                prob_.append(log_prob.exp().mean().item())
                ratio_.append(ratio.mean().item())
                ret_mean.append(self.ret_rms.mean)
                v_.append(value.mean().item())
                ret_.append(b.returns.mean().item())

        # update learning rate if lr_scheduler is given
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()

        return {
            "loss": losses,
            "loss/clip": clip_losses,
            "loss/vf": vf_losses,
            "loss/ent": ent_losses,
            "before_clip_norm": before_norm,
            "after_clip_norm": after_norm,
            "ratio": ratio_,
            "prob": prob_,
            "ret_mean": ret_mean,
            "value": v_,
            "return": ret_,
        }
