import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from types import SimpleNamespace

from surrogate_rec.trainers.base_trainer import BaseTrainer
from surrogate_rec.trainers.losses import mse_loss
from surrogate_rec.utils.utils import sparse2tensor, minibatch


class WeightedMF(nn.Module):
    def __init__(self, n_users, n_items, model_args):
        super(WeightedMF, self).__init__()

        hidden_dims = model_args.hidden_dims
        if len(hidden_dims) > 1:
            raise ValueError("WMF can only have one latent dimension.")

        self.n_users = n_users
        self.n_items = n_items
        self.dim = hidden_dims[0]

        self.Q = nn.Parameter(
            torch.zeros([self.n_items, self.dim]).normal_(mean=0, std=0.1))
        self.P = nn.Parameter(
            torch.zeros([self.n_users, self.dim]).normal_(mean=0, std=0.1))
        self.params = nn.ParameterList([self.Q, self.P])

    def forward(self, user_id=None, item_id=None):
        if user_id is None and item_id is None:
            return torch.mm(self.P, self.Q.t())
        if user_id is not None:
            return torch.mm(self.P[user_id], self.Q.t())
        if item_id is not None:
            return torch.mm(self.P, self.Q[item_id].t())


class WMFTrainer(BaseTrainer):
    def __init__(self, n_users, n_items, args):
        super(WMFTrainer, self).__init__()
        self.args = args

        self.device = torch.device(getattr(self.args, "device", "cuda" if self.args.use_cuda else "cpu"))
        self.n_users = n_users
        self.n_items = n_items
        self.metrics = self.args.metrics

        self.seed = args.seed
        self.rng = np.random.default_rng(self.seed)

    def _initialize(self):
        model_args = SimpleNamespace(**self.args.model)
        if not hasattr(model_args, "optim_method"):
            model_args.optim_method = "sgd"

        self.net = WeightedMF(
            n_users=self.n_users, n_items=self.n_items,
            model_args=model_args).to(self.device)
        print(self)

        self.optimizer = optim.Adam(self.net.parameters(), lr=self.args.lr,
                                    weight_decay=self.args.l2)

        self.optim_method = model_args.optim_method
        self.weight_alpha = self.args.model["weight_alpha"]

    def train_epoch(self, *args, **kwargs):
        if self.optim_method != "sgd":
            raise ValueError("Unsupported optim_method {} for WMF.".format(
                self.optim_method))
        return self.train_sgd(*args, **kwargs)

    def train_sgd(self, data):
        n_rows = data.shape[0]
        idx_list = np.arange(n_rows)

        model = self.net.to(self.device)
        model.train()
        self.rng.shuffle(idx_list)

        epoch_loss = 0.0
        batch_size = (self.args.batch_size
                      if self.args.batch_size > 0 else len(idx_list))
        for batch_idx in minibatch(
                idx_list, batch_size=batch_size):
            batch_tensor = sparse2tensor(data[batch_idx]).to(self.device)

            outputs = model(user_id=batch_idx)
            loss = mse_loss(data=batch_tensor,
                            logits=outputs,
                            weight=self.weight_alpha).sum()
            if not torch.isfinite(loss):
                raise FloatingPointError("WMF training produced a nonfinite loss")
            epoch_loss += loss.item()

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        return epoch_loss

    def recommend(self, data, top_k, return_preds=False, allow_repeat=False):
        model = self.net.to(self.device)
        model.eval()

        n_rows = data.shape[0]
        top_k = min(top_k, self.n_items)
        idx_list = np.arange(n_rows)
        recommendations = np.empty([n_rows, top_k], dtype=np.int64)
        all_preds = list()
        with torch.no_grad():
            for batch_idx in minibatch(
                    idx_list, batch_size=self.args.valid_batch_size):
                batch_data = data[batch_idx].toarray()

                preds = model(user_id=batch_idx)
                if return_preds:
                    all_preds.append(preds)
                if not allow_repeat:
                    preds[batch_data.nonzero()] = -np.inf
                if top_k > 0:
                    values, recs = preds.topk(k=top_k, dim=1)
                    recs[~torch.isfinite(values)] = -1
                    recommendations[batch_idx] = recs.cpu().numpy()

        if return_preds:
            return recommendations, torch.cat(all_preds, dim=0).cpu()
        return recommendations
