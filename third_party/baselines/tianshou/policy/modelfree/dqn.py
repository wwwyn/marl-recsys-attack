import torch
import numpy as np
from copy import deepcopy
from typing import Any, Dict, Union, Optional

from tianshou.policy import BasePolicy
from tianshou.data import Batch, ReplayBuffer, to_torch_as, to_numpy, to_torch
import torch.nn.functional as F


class DQNPolicy(BasePolicy):
    """Implementation of Deep Q Network. arXiv:1312.5602.

    Implementation of Double Q-Learning. arXiv:1509.06461.

    Implementation of Dueling DQN. arXiv:1511.06581 (the dueling DQN is
    implemented in the network side, not here).

    :param torch.nn.Module model: a model following the rules in
        :class:`~tianshou.policy.BasePolicy`. (s -> logits)
    :param torch.optim.Optimizer optim: a torch.optim for optimizing the model.
    :param float discount_factor: in [0, 1].
    :param int estimation_step: the number of steps to look ahead. Default to 1.
    :param int target_update_freq: the target network update frequency (0 if
        you do not use the target network). Default to 0.
    :param bool reward_normalization: normalize the reward to Normal(0, 1).
        Default to False.

    .. seealso::

        Please refer to :class:`~tianshou.policy.BasePolicy` for more detailed
        explanation.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optim: torch.optim.Optimizer,
        discount_factor: float = 0.99,
        estimation_step: int = 1,
        target_update_freq: int = 0,
        reward_normalization: bool = False,
        is_meta: bool = False,
        is_ddq: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.model = model
        self.optim = optim
        self.eps = 0.0
        assert 0.0 <= discount_factor <= 1.0, "discount factor should be in [0, 1]"
        self._gamma = discount_factor
        assert estimation_step > 0, "estimation_step should be greater than 0"
        self._n_step = estimation_step
        self._target = target_update_freq > 0
        self._freq = target_update_freq
        self._iter = 0
        if self._target:
            self.model_old = deepcopy(self.model)
            self.model_old.eval()
        self._rew_norm = reward_normalization
        self.is_meta = is_meta
        self.act_mask_num = kwargs["act_mask_num"]
        self.max_action_num = kwargs["action_num"]
        self.is_ddq = is_ddq
        self.buffer_size = kwargs['buffer_size']

    def set_eps(self, eps: float) -> None:
        """Set the eps for epsilon-greedy exploration."""
        self.eps = eps

    def train(self, mode: bool = True) -> "DQNPolicy":
        """Set the module in training mode, except for the target network."""
        self.training = mode
        self.model.train(mode)
        return self

    def sync_weight(self) -> None:
        """Synchronize the weight for the target network."""
        self.model_old.load_state_dict(self.model.state_dict())  # type: ignore

    def _target_q(self, batch: Batch) -> torch.Tensor:
        if self.is_ddq:
            # TODO align with rec setting
            result = self(batch, input="obs_next")
            if self._target:
                # target_Q = Q_old(s_, argmax(Q_new(s_, *)))
                target_q = self(batch, model="model_old", input="obs_next").logits
            else:
                target_q = result.logits
            target_q = target_q[np.arange(len(result.act)), result.act]
        else:
            g_act = batch['group_act']
            target_q = self(batch, model="model_old", input="obs_next", group_act=g_act).logits
            # tq_shape = target_q.shape
            # target_q = target_q.reshape(np.prod(tq_shape[0:-1]), -1)
            # target_q = target_q.max(-1).reshape(list(tq_shape[0: -1]))
            target_q = target_q.max(-1)[0]
            print('tq shape', target_q.shape)

        return target_q

    def process_fn(
        self, batch: Batch, buffer: ReplayBuffer, indice: np.ndarray
    ) -> Batch:
        """Compute the n-step return for Q-learning targets.

        More details can be found at
        :meth:`~tianshou.policy.BasePolicy.compute_nstep_return`.
        """
        # print(batch['obs'][0, 0, :])
        # print(batch['obs_next'][0, 0, :])
        # print(batch['done'][0, 0, :])
        with torch.no_grad():
            target_q_torch = self._target_q(batch)  # (bsz, ?)
        target_q = to_numpy(target_q_torch)
        ret = batch.rew + self._gamma * target_q * (1 - batch.done)
        # print('rew', batch.rew[0, 0, :])
        # print('ret', ret[0, 0, :])
        batch.returns = to_torch_as(ret, target_q_torch)  # [b, n, T]
        # print('ret shape', batch.returns.shape)
        # exit()
        return batch

    def compute_q_value(
        self, logits: torch.Tensor, mask: Optional[np.ndarray]
    ) -> torch.Tensor:
        """Compute the q value based on the network's raw output and action mask."""
        if mask is not None:
            # the masked q value should be smaller than logits.min()
            min_value = logits.min() - logits.max() - 1e9
            logits = logits + to_torch_as(1 - mask, logits) * min_value
        return logits

    def forward(
        self,
        batch: Batch,
        state: Optional[Union[dict, Batch, np.ndarray]] = None,
        model: str = "model",
        group_act=None,
        input: str = "obs",
        **kwargs: Any,
    ) -> Batch:
        """Compute action over the given batch data.

        If you need to mask the action, please add a "mask" into batch.obs, for
        example, if we have an environment that has "0/1/2" three actions:
        ::

            batch == Batch(
                obs=Batch(
                    obs="original obs, with batch_size=1 for demonstration",
                    mask=np.array([[False, True, False]]),
                    # action 1 is available
                    # action 0 and 2 are unavailable
                ),
                ...
            )

        :param float eps: in [0, 1], for epsilon-greedy exploration method.

        :return: A :class:`~tianshou.data.Batch` which has 3 keys:

            * ``act`` the action.
            * ``logits`` the network's raw output.
            * ``state`` the hidden state.

        .. seealso::

            Please refer to :meth:`~tianshou.policy.BasePolicy.forward` for
            more detailed explanation.
        """
        model = getattr(self, model)
        inp_lens = None
        if 'ep_lens' in batch.keys():
            inp_lens = batch['ep_lens']

        logits, h = model(batch[input], inp_len=inp_lens, state=state, group_act=group_act)
        logit_shape = logits.shape
        if not self.is_meta:
            masked_act = to_numpy(logits).astype(np.bool)
            masked_act[..., 0:self.act_mask_num] = 0
        else:
            masked_act = None
        q = self.compute_q_value(logits, masked_act)
        if self.is_meta:
            act = to_numpy(q.max(dim=-1)[1])
            act = act.reshape(to_numpy(logit_shape).tolist()[:-1] + [-1])
        else:
            # print('is_meta', self.is_meta)
            # print('masked_act', masked_act[0, 0, 0:2, 0:100])
            # print('logits', q[0, 0, 0:2, 0:100])
            dist = torch.distributions.Categorical(logits=q.reshape(logit_shape))
            act = to_numpy(dist.sample())
            act_ = F.one_hot(to_torch(act, dtype=torch.int64, device=logits.get_device()), masked_act.shape[-1])
            m_act_ = masked_act * to_numpy(act_)

            if np.min(m_act_.sum(-1)) < 1:
                print('sample zero value error')
                exit()
        #if not self.training:
            #print('act', act.shape, len(logit_shape))
        return Batch(logits=logits, act=act, state=h)

    def update(
        self, sample_size: int,
            buffer: Optional[ReplayBuffer],
            result: Dict[str, Any],
            batch = None,
            indice = None,
            **kwargs: Any
    ) -> Dict[str, Any]:
        """Update the policy network and replay buffer.

        It includes 3 function steps: process_fn, learn, and post_process_fn. In
        addition, this function will change the value of ``self.updating``: it will be
        False before this function and will be True when executing :meth:`update`.
        Please refer to :ref:`policy_state` for more detailed explanation.

        :param int sample_size: 0 means it will extract all the data from the buffer,
            otherwise it will sample a batch with given sample_size.
        :param ReplayBuffer buffer: the corresponding replay buffer.

        :return: A dict, including the data needed to be logged (e.g., loss) from
            ``policy.learn()``.
        """
        self.updating = True
        for k in batch.keys():
            print(k, batch[k].shape)

        # if len(buffer) > 600:
        #     print(batch['act'][-2:, 0, :, 0])
        #     print(self.eps)
        #     exit()
        result = self.learn(batch, **kwargs)
        self.post_process_fn(batch, buffer, indice)
        self.updating = False
        return result

    def learn(self, batch: Batch, batch_size: int, repeat: int, **kwargs: Any) -> Dict[str, float]:
        losses = []
        for step in range(repeat):
            st_idx = np.random.randint(0, len(batch) - batch_size + 1)
            batch_i = batch[st_idx: st_idx + batch_size]
            if self._target and self._iter % self._freq == 0:
                self.sync_weight()
            self.optim.zero_grad()

            g_act = np.zeros(batch_i['group_act'].shape)
            g_act[:, :, 1:, 0] = batch_i['group_act'][:, :, 0:-1, 0]

            q = self(batch_i, group_act=g_act).logits  # [b, n, T, c]
            q_shape = q.shape
            q = q.reshape([np.prod(q_shape[0:-1]), -1])
            q = q[np.arange(len(q)), batch_i.group_act.reshape(-1)]
            r = to_torch_as(batch_i.returns.flatten(), q)
            print('ret', batch_i.returns[0, 0, :])
            print('rew', batch_i.rew[0, 0, :])
            print('q', q.reshape(q_shape[0:-1])[0, 0, :])
            td = r - q
            loss = (td.pow(2)).mean()
            loss.backward()
            self.optim.step()
            self._iter += 1
            losses.append(loss.item())

        return {"loss": losses}

    def exploration_noise(
        self, act: Union[np.ndarray, Batch], batch: Batch
    ) -> Union[np.ndarray, Batch]:
        if isinstance(act, np.ndarray) and not np.isclose(self.eps, 0.0):
            bsz = np.prod(act.shape)
            act_shape = act.shape
            act = act.reshape(-1)
            rand_mask = np.random.rand(bsz) < self.eps
            q = np.random.rand(bsz, self.max_action_num)  # [0, 1]
            rand_act = q.argmax(axis=1)
            act[rand_mask] = rand_act[rand_mask]
            act = act.reshape(act_shape)
        return act
