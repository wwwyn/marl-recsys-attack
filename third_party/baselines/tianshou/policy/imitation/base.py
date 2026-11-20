import torch
import numpy as np
import torch.nn.functional as F
from typing import Any, Dict, Union, Optional

from tianshou.data import Batch, to_torch, to_torch_as, to_numpy
from tianshou.policy import BasePolicy


class ImitationPolicy(BasePolicy):
    """Implementation of vanilla imitation learning.

    :param torch.nn.Module model: a model following the rules in
        :class:`~tianshou.policy.BasePolicy`. (s -> a)
    :param torch.optim.Optimizer optim: for optimizing the model.
    :param str mode: indicate the imitation type ("continuous" or "discrete"
        action space). Default to "continuous".

    .. seealso::

        Please refer to :class:`~tianshou.policy.BasePolicy` for more detailed
        explanation.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optim: torch.optim.Optimizer,
        mode: str = "discrete",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.model = model
        self.optim = optim
        assert mode in ["continuous", "discrete"], \
            f"Mode {mode} is not in ['continuous', 'discrete']."
        self.mode = mode
        self.action_num = kwargs["action_num"]
        self.act_mask_num = kwargs["act_mask_num"]

    def forward(
        self,
        batch: Batch,
        state: Optional[Union[dict, Batch, np.ndarray]] = None,
        **kwargs: Any,
    ) -> Batch:
        inp_lens = None
        if 'ep_lens' in batch.keys():
            inp_lens = batch['ep_lens']
        logits, h = self.model(batch.obs, inp_len=inp_lens, state=state, info=batch.info)
        logit_shape = logits.shape
        logits = logits.reshape(np.prod(logit_shape[:len(logit_shape) - 1]), -1)
        action_mask = np.ones(logits.shape, dtype=bool)
        action_mask[..., 0:self.act_mask_num] = False
        min_value = logits.min() - logits.max() - 1.0
        logits = logits + to_torch_as(1 - action_mask, logits) * min_value

        if self.mode == "discrete":
            act = logits.max(dim=1)[1]
        else:
            act = logits

        act = act.reshape(to_numpy(logit_shape).tolist()[:-1]+[-1])
        return Batch(logits=logits, act=act, state=h)

    def learn(self, batch: Batch, **kwargs: Any) -> Dict[str, float]:
        self.optim.zero_grad()
        if self.mode == "continuous":  # regression
            a = self(batch).act
            a_ = to_torch(batch.act, dtype=torch.float32, device=a.device)
            loss = F.mse_loss(a, a_)  # type: ignore
        elif self.mode == "discrete":  # classification
            a = F.log_softmax(self(batch).logits, dim=-1)
            a_ = to_torch(batch.act, dtype=torch.long, device=a.device)
            loss = F.nll_loss(a, a_)  # type: ignore
        loss.backward()
        self.optim.step()
        return {"loss": loss.item()}
