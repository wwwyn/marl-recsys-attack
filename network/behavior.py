

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from tianshou.data import Batch


class BehaviorExtractor(nn.Module):
    def __init__(self, device="cpu", explicit=False, **config):
        super().__init__()
        self.device = torch.device(device)
        self.explicit = explicit
        self.hidden_size = config["hidden_size"]
        self.embedding_size = config["embedding_size"]
        self.n_items = config["n_items"]
        self.pad_idxs = config["pad_idxs"]
        self.agent_num = config["agn_num"]
        required = {"agn_num": 1, "rnn_type": "lstm", "use_res": 1,
                    "use_lnorm": 0, "use_id": 0, "input_id": 0,
                    "use_att": 0, "use_att_res": 0, "use_cluster_input": 0}
        for key, expected in required.items():
            if config.get(key, expected) != expected:
                raise ValueError("lstm_residual_v1 requires {}={!r}".format(key, expected))
        self.use_res = True
        self.use_lnorm = False

        self.embedding = nn.Embedding(self.n_items, self.embedding_size,
                                      padding_idx=self.pad_idxs)
        if explicit:
            self.rating_embedding = nn.Embedding(6, self.embedding_size,
                                                 padding_idx=self.pad_idxs)
        self.inp_dim = self.embedding_size * (2 if explicit else 1)
        self.out_dim = self.hidden_size + self.inp_dim
        self.rnn_layer = nn.LSTM(self.inp_dim, self.hidden_size, batch_first=True)
        self.layer_norm = nn.LayerNorm(self.hidden_size)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Embedding):
            nn.init.xavier_normal_(module.weight)
        elif isinstance(module, nn.LSTM):
            nn.init.xavier_uniform_(module.weight_hh_l0)
            nn.init.xavier_uniform_(module.weight_ih_l0)

    def forward(self, items, lengths, ratings=None, state=None):
        batch, agents, steps = items.shape
        if agents != 1:
            raise ValueError("Behavior extraction represents one user per sequence")
        item_residual = self.embedding(items)
        flat_items = items.reshape(batch, steps)
        recurrent_input = self.embedding(flat_items)
        residuals = [item_residual]
        if self.explicit:
            rating_residual = self.embedding(ratings)
            recurrent_input = torch.cat(
                [recurrent_input, self.embedding(ratings.reshape(batch, steps))], dim=-1)
            residuals.append(rating_residual)
        packed = pack_padded_sequence(recurrent_input, lengths, batch_first=True,
                                      enforce_sorted=False)
        if state is None:
            hidden = torch.zeros(1, batch, self.hidden_size, device=self.device)
            cell = torch.zeros(1, batch, self.hidden_size, device=self.device)
        else:
            hidden, cell = torch.unbind(state.to(self.device), dim=1)
            hidden = hidden.reshape(1, batch, self.hidden_size)
            cell = cell.reshape(1, batch, self.hidden_size)
        output, next_hidden = self.rnn_layer(packed, (hidden, cell))
        output, _ = pad_packed_sequence(output, batch_first=True)
        if steps > output.shape[1]:
            output = F.pad(output, (0, 0, 0, steps - output.shape[1]))
        self.feature = torch.cat([output.unsqueeze(1)] + residuals, dim=-1)
        return self.feature, next_hidden


class BehaviorActor(nn.Module):
    def __init__(self, extractor, out_shape, device="cpu", **config):
        super().__init__()
        self.extractor = extractor
        self.out_shape = out_shape
        self.device = torch.device(device)
        if extractor.explicit:
            self.hidden_sizes_item = [64, 64, 64]
            self.hidden_sizes_rating = [64, 64, 64]
            self.layer_out = self._head(extractor.out_dim, out_shape)
            self.dense_layer_out = self._head(extractor.out_dim, 1)
        else:
            self.layer_out = nn.Linear(extractor.out_dim, out_shape)

    @staticmethod
    def _head(width, output_width):
        layers = []
        for next_width in (64, 64, 64):
            layers.extend([nn.Linear(width, next_width), nn.ReLU()])
            width = next_width
        layers.append(nn.Linear(width, output_width))
        return nn.Sequential(*layers)

    def forward(self, obs, rating=None, state=None, inp_len=None, group_act=None, info=None):
        items = torch.as_tensor(obs, dtype=torch.long, device=self.device)
        single_step = items.ndim == 2
        if single_step:
            items = items.unsqueeze(-1)
        if items.ndim != 3:
            raise ValueError("Behavior input must have shape [batch, agents, time]")
        batch, agents, steps = items.shape
        lengths = (torch.ones(batch * agents, dtype=torch.long) if inp_len is None else
                   torch.as_tensor(inp_len, dtype=torch.long, device="cpu").reshape(-1))
        if lengths.numel() != batch * agents or (lengths < 1).any() or (lengths > steps).any():
            raise ValueError("Behavior input lengths must be within the sequence and match batch * agents")
        ratings = None
        if self.extractor.explicit:
            if rating is None:
                raise ValueError("Explicit behavior prediction requires the rating history")
            ratings = torch.as_tensor(rating, dtype=torch.long, device=self.device)
            if single_step:
                ratings = ratings.unsqueeze(-1)
            if ratings.shape != items.shape:
                raise ValueError("Item and rating history shapes must match")
            ratings = ratings.reshape(batch * agents, 1, steps)
        inputs = items.reshape(batch * agents, 1, steps)
        feature, _ = self.extractor(inputs, lengths, ratings=ratings, state=state)
        logits = self.layer_out(feature).reshape(batch, agents, steps, self.out_shape)
        if single_step:
            logits = logits.squeeze(2)
        result = Batch(logits=logits, dist=torch.distributions.Categorical(logits=logits))
        if self.extractor.explicit:
            ratings_out = self.dense_layer_out(feature).reshape(batch, agents, steps, 1)
            result.dense_logits = ratings_out.squeeze(2) if single_step else ratings_out
        return result
