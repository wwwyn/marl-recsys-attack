import copy
import pickle
from typing import Any, Dict, List, Type, Union, Optional

import numpy as np
import torch
from torch import nn

from tianshou.policy import PGMarlPolicy
from tianshou.data import Batch, ReplayBuffer, to_torch_as, to_torch


def get_masked_loss(loss, loss_mask, device):
    masked_loss = loss * loss_mask
    sum_masked_loss = masked_loss.sum()
    num_elements = loss_mask.sum()
    mean_masked_loss = sum_masked_loss / num_elements if num_elements > 0 else torch.tensor(0.0).to(device)
    return mean_masked_loss


class PPOMarlPolicyNoC(PGMarlPolicy):

    def __init__(
        self,
        actor: torch.nn.Module,
        optim: torch.optim.Optimizer,
        dist_fn: Type[torch.distributions.Distribution],
        behavior_model: torch.nn.Module = None,
        eps_clip: float = 0.2,
        max_batchsize: int = 8,
        ent_coef: float = 0.01,
        max_grad_norm: Optional[float] = None,
        advantage_normalization: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(actor, optim, dist_fn, **kwargs)
        self.behavior_model = behavior_model
        self._eps_clip = eps_clip
        self.device = torch.device(kwargs.get('device', 'cpu'))
        self._batch = max_batchsize
        self._weight_ent = ent_coef
        self._grad_norm = max_grad_norm
        self._norm_adv = advantage_normalization
        self.norm_adv_before = kwargs['norm_adv_before']
        self.behavior_w = kwargs['behavior_w']
        self.behavior_rating_w = kwargs['behavior_rating_w']
        self.log_dir = kwargs['log_dir']

    def process_fn(
        self, batch: Batch, buffer: ReplayBuffer, indice: np.ndarray
    ) -> Batch:

        batch.original_rew = copy.deepcopy(batch.rew)
        batch.original_act = copy.deepcopy(batch.act)
        if self.is_budget:
            if self.budget_dist_name == 'beta':
                batch.act = to_torch(batch.act_wo_trans, dtype=torch.float, device=self.device)
            batch.act = to_torch(batch.act, dtype=torch.float, device=self.device)
        elif self.is_meta:
            batch.act = to_torch(batch.group_act, dtype=torch.int, device=self.device)
        elif self.is_rating:
            batch.act = to_torch(batch.rating_act, dtype=torch.int, device=self.device)
        else:
            batch.act = to_torch(batch.act, dtype=torch.int, device=self.device)

        if not self.is_meta and not self.is_rating and not self.is_budget:
            behavior_log_prob = []
            with torch.no_grad():
                for b in batch.split(self._batch, shuffle=False, merge_last=True):
                    if 'rating' in b.obs:
                        behavior_log_prob.append(
                            self.behavior_model(b.obs.click, b.obs.rating, inp_len=b['ep_lens']).dist.log_prob(b.act.squeeze(-1)))
                    else:
                        behavior_log_prob.append(
                            self.behavior_model(b.obs.click, inp_len=b['ep_lens']).dist.log_prob(b.act.squeeze(-1)))
            batch.behavior_log_prob = torch.cat(behavior_log_prob, dim=0)
            behavior_log_prob_ = batch.behavior_log_prob.detach().cpu().numpy()

            weighted_r = batch.rew + self.behavior_w * behavior_log_prob_

            sum_rs = np.flip(np.flip(weighted_r, -1).cumsum(-1), -1)
        elif self.is_rating:
            behavior_rating = []
            with torch.no_grad():
                for b in batch.split(self._batch, shuffle=False, merge_last=True):
                    res = self.behavior_model(b.obs.click, b.obs.rating, inp_len=b['ep_lens'])
                    out_rating = res.dense_logits.squeeze(1)

                    rating_diff = torch.abs((out_rating.squeeze(-1) - (b.act.squeeze(-1) + 1)))
                    behavior_rating.append(rating_diff)


            batch.behavior_rating = torch.cat(behavior_rating, dim=0)
            behavior_rating_ = batch.behavior_rating.detach().cpu().numpy()

            weighted_r = batch.rew - self.behavior_rating_w * behavior_rating_

            sum_rs = np.flip(np.flip(weighted_r, -1).cumsum(-1), -1)
        else:
            sum_rs = np.flip(np.flip(batch.rew, -1).cumsum(-1), -1)

        sum_rs = to_torch(sum_rs.copy(), torch.float32, device=self.device)
        if self.norm_adv_before:
            r_mean = torch.mean(sum_rs, 0, keepdim=True)
            batch.adv = sum_rs - r_mean

            if self._norm_adv:
                std = torch.std(sum_rs, 0, keepdim=True)
                batch.adv = (sum_rs - r_mean) / (std + 1e-8)

        else:
            batch.adv = sum_rs

        old_log_prob = []
        with torch.no_grad():
            for b in batch.split(self._batch, shuffle=False, merge_last=True):

                if self.is_budget:
                    old_log_prob.append(
                        self(b).dist.log_prob(b.act).squeeze(-1))
                elif self.is_meta:
                    res_ = self(b, sample_num=1)

                    old_log_prob.append(self(b, sample_num=1).dist.log_prob(b.act.squeeze(-1)))
                elif self.is_rating:
                    old_log_prob.append(
                        self(b, item_act=b.original_act.squeeze(-1)).dist.log_prob(b.act.squeeze(-1)))
                else:
                    old_log_prob.append(
                        self(b, group_select=b.group_act).dist.log_prob(b.act.squeeze(-1)))
        batch.logp_old = torch.cat(old_log_prob, dim=0)

        return batch

    def learn( 
        self, batch: Batch, batch_size: int, repeat: int, **kwargs: Any
    ) -> Dict[str, List[float]]:
        losses, clip_losses, ent_losses = [], [], []
        before_norm, after_norm, ratio_, prob_,  adv_ = [], [], [], [], []

        for step in range(repeat):
            cnt = 0
            for b in batch.split(batch_size, shuffle=True, merge_last=True):
                cnt += 1
                if self.is_budget:
                    result = self(b)
                elif self.is_meta:
                    if self.split_trunk:
                        result = self(b, sample_num=1, state=b.policy.meta_hidden_state)
                    else:
                        result = self(b, sample_num=1)
                elif self.is_rating:
                    if self.split_trunk:
                        result = self(b, item_act=b.original_act, state=b.policy.rating_hidden_state)
                    else:
                        result = self(b, item_act=b.original_act)
                else:
                    if self.split_trunk:
                        result = self(b, group_select=b.group_act, state=b.policy.hidden_state)
                    else:
                        result = self(b, group_select=b.group_act)

                if not self.is_budget:
                    logits_max = result.logits.max(dim=-1)
                    print('logits', step, cnt, logits_max[1][0:100])
                    if step == repeat - 1:
                        print('logits', step, cnt, repeat, logits_max[1].shape, logits_max[1][0:10])
                if not self.is_budget:
                    a = to_torch_as(b.act, result.act)
                    group_a = to_torch_as(b.group_act, result.act)
                else:
                    a = torch.tensor(b.act, dtype=torch.float32).to(self.device)

                if not self.is_budget:
                    log_prob = result.dist.log_prob(a.squeeze(-1))
                    current_logp = result.dist.log_prob(b.act.squeeze(-1).to(self.device))
                    ratio = (current_logp - b.logp_old.to(self.device)).exp().float()
                else:
                    log_prob = result.dist.log_prob(a).squeeze(-1)
                    current_logp = result.dist.log_prob(a).squeeze(-1)
                    ratio = (current_logp - b.logp_old.to(self.device)).exp().float()


                adv_batch = b.adv
                if not self.norm_adv_before:
                    r_mean = torch.mean(adv_batch, 0, keepdim=True)
                    if self._norm_adv:
                        std = torch.std(adv_batch, 0, keepdim=True)
                        adv_batch = (adv_batch - r_mean) / (std + 1e-8)

                surr1 = ratio * adv_batch.to(self.device)
                surr2 = ratio.clamp(1.0 - self._eps_clip, 1.0 + self._eps_clip) * adv_batch.to(self.device)
                clip_loss = -torch.min(surr1, surr2)
                ent_loss = result.dist.entropy()
                if self.is_budget:
                    ent_loss = ent_loss.squeeze(dim=-1)

                loss = clip_loss - self._weight_ent * ent_loss
                loss_mask = torch.tensor(b.mask, dtype=torch.bool).to(self.device)
                mean_masked_loss = get_masked_loss(loss, loss_mask, self.device)
                mean_masked_clip_loss = get_masked_loss(clip_loss, loss_mask, self.device)
                mean_masked_ent_loss = get_masked_loss(ent_loss, loss_mask, self.device)

                self.optim.zero_grad()
                mean_masked_loss.backward()

                before_clip_total_norm = 0
                for p in list(self.actor.parameters()):
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        before_clip_total_norm += param_norm.item() ** 2
                before_clip_total_norm = before_clip_total_norm ** (1. / 2)

                if self._grad_norm:
                    nn.utils.clip_grad_norm_(
                        list(self.actor.parameters()),
                        max_norm=self._grad_norm)

                after_clip_total_norm = 0
                for p in list(self.actor.parameters()):
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        after_clip_total_norm += param_norm.item() ** 2
                after_clip_total_norm = after_clip_total_norm ** (1. / 2)


                self.optim.step()

                clip_losses.append(mean_masked_clip_loss.item())
                ent_losses.append(mean_masked_ent_loss.item())
                losses.append(mean_masked_loss.item())

                before_norm.append(before_clip_total_norm)
                after_norm.append(after_clip_total_norm)
                prob_.append(log_prob.exp().mean().item())
                ratio_.append(ratio.mean().item())
                adv_.append(adv_batch.mean().item())

        if self.lr_scheduler is not None:
            self.lr_scheduler.step()

        res =  {
            "loss": losses,
            "loss/clip": clip_losses,
            "loss/ent": ent_losses,
            "before_clip_norm": before_norm,
            "after_clip_norm": after_norm,
            "ratio": ratio_,
            "prob": prob_,
            "adv_mean": adv_,
        }
        return res
