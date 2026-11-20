from copy import deepcopy
import torch
import numpy as np
from torch import nn
import torch.nn.functional as F
from copy import deepcopy
import sys
import copy

from tianshou.data import to_torch

from .util import SelfAttention, NNAttention, Reshape, Transpose
from multi_utils import get_act_fn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from .util import SelfAttention, NNAttention, Reshape, Transpose, one_hot_embedding
import json
from ast import literal_eval


class MultiAgnRating_Extractor(nn.Module):

    def __init__(self, device="cpu", **kargs):
        super().__init__()
        self.device = device
        self.hidden_size = kargs["hidden_size"]

        self.embedding_size = kargs["embedding_size"]
        self.n_items = kargs["n_items"]
        self.pad_idxs = kargs["pad_idxs"]

        self.agent_num = kargs["agn_num"]
        self.num_heads = kargs["num_heads"]
        self.act_f = get_act_fn(kargs['act_name'])
        self.batch_size = kargs['batch_size']
        self.time_budget = kargs['max_time_budget']
        self.use_cluster_input = kargs['use_cluster_input']

        self.embedding = torch.nn.Embedding(
            num_embeddings=self.n_items, embedding_dim=self.embedding_size, padding_idx=self.pad_idxs)

        rnn_cell = nn.LSTM

        self.n_clusters = kargs["n_clusters"]

        self.inp_dim = self.embedding_size + self.agent_num

        if self.use_cluster_input:
            self.inp_dim += self.n_clusters

        self.out_dim = self.hidden_size * 2 + self.embedding_size

        self.rnn_layer = rnn_cell(self.inp_dim, self.hidden_size, batch_first=True)
        self.att_layer = SelfAttention(self.hidden_size, self.num_heads, kdim=self.hidden_size, vdim=self.hidden_size)
        self.out_layers = nn.Sequential(
            Transpose(0, 1),
        )

    def forward(self, batch_input, inp_len, state=None, group_act=None, add_dim=0):

        batch_input_flat = to_torch(batch_input.click, dtype=torch.int32, device=self.device)
        inp_shape = batch_input_flat.shape
        obs_embed = self.embedding(batch_input_flat)
        batch_input_flat = batch_input_flat.reshape(inp_shape[0] * inp_shape[1], inp_shape[2]) 
        inp_embed = self.embedding(batch_input_flat)
        if self.use_cluster_input and self.n_clusters > 0:
            group_act = to_torch(group_act, dtype=torch.int64, device=self.device)
            group_act = F.one_hot(group_act, self.n_clusters).to(dtype=torch.float32)
            g_act_shape = group_act.shape
            group_act = group_act.reshape(inp_shape[0], inp_shape[1], g_act_shape[2], self.n_clusters)
            if add_dim:
                group_act_zero = torch.zeros([g_act_shape[0], g_act_shape[1], 1, g_act_shape[-1]], dtype=torch.float32).to(self.device)
                group_act = torch.cat([group_act_zero, group_act], axis=2)
            group_act = group_act.reshape(inp_shape[0] * inp_shape[1], inp_shape[2], self.n_clusters)
            inp_embed = torch.cat([inp_embed, group_act], axis=-1)

        id_embed = torch.eye(inp_shape[1]).repeat_interleave(inp_shape[0] * inp_shape[2], 0).reshape(inp_shape[1], inp_shape[0], inp_shape[2], inp_shape[1])
        id_embed = id_embed.transpose(1, 0)
        id_embed = id_embed.reshape(inp_shape[0] * inp_shape[1], inp_shape[2], inp_shape[1])
        id_embed = to_torch(id_embed, dtype=torch.int32, device=self.device)
        inp_embed = torch.cat([inp_embed, id_embed], axis=-1)
        batch_size = inp_embed.shape[0]

        packed_seq = pack_padded_sequence(inp_embed, inp_len, batch_first=True, enforce_sorted=False)

        if state is None:
            h_state = to_torch(torch.zeros(1, batch_size, self.hidden_size), dtype=torch.float32, device=self.device)
            c_state = to_torch(torch.zeros(1, batch_size, self.hidden_size), dtype=torch.float32, device=self.device)
        else:
            state = torch.tensor(state, dtype=torch.float32).to(self.device)
            h_state, c_state = torch.unbind(state, dim=1)
            h_state = h_state.reshape(1, batch_size, -1)
            c_state = c_state.reshape(1, batch_size, -1)

        state = (h_state, c_state)
        rnn_output, next_hidden = self.rnn_layer(packed_seq, state)
        state_out, unpacked_len = pad_packed_sequence(rnn_output, batch_first=True)
        state_out = state_out.reshape(list(inp_shape) + [-1]).transpose(0, 1)
        state_shape = state_out.shape
        state_out = state_out.reshape(state_shape[0], state_shape[1] * state_shape[2], state_shape[3])


        strategy_message = state_out
        att_in, att_w = self.att_layer(state_out, state_out, strategy_message)
        att_out = self.out_layers(att_in).transpose(0, 1)

        fc_in = torch.cat([state_out, att_out], dim=-1)

        self.feature = fc_in.reshape(list(state_shape[0: -1]) + [-1]).transpose(0, 1)

        self.feature = torch.cat([self.feature, obs_embed], axis=-1)
        return self.feature, next_hidden


class MultiAgnRatingPolicy_Extractor(nn.Module):

    def __init__(self, device="cpu", **kargs):
        super().__init__()
        self.device = device
        self.hidden_size = kargs["hidden_size"]


        self.embedding_size = kargs["embedding_size"]
        self.n_items = kargs["n_items"]
        self.pad_idxs = kargs["pad_idxs"]

        self.agent_num = kargs["agn_num"]
        self.num_heads = kargs["num_heads"]
        self.act_f = get_act_fn(kargs['act_name'])
        self.batch_size = kargs['batch_size']

        self.embedding = torch.nn.Embedding(
            num_embeddings=self.n_items, embedding_dim=self.embedding_size, padding_idx=self.pad_idxs)

        rnn_cell = nn.LSTM

        self.n_clusters = kargs["n_clusters"]

        self.inp_dim = self.embedding_size + self.agent_num

        self.out_dim = self.hidden_size * 2 + self.embedding_size

        self.rnn_layer = rnn_cell(self.inp_dim, self.hidden_size, batch_first=True)
        self.att_layer = SelfAttention(self.hidden_size, self.num_heads, kdim=self.hidden_size, vdim=self.hidden_size)
        self.out_layers = nn.Sequential(
            Transpose(0, 1),
        )

    def forward(self, batch_input, inp_len, state=None, group_act=None, item_act=None, add_dim=0):

        batch_input_flat = to_torch(item_act, dtype=torch.int32, device=self.device)
        inp_shape = batch_input_flat.shape
        obs_embed = self.embedding(batch_input_flat)
        batch_input_flat = batch_input_flat.reshape(inp_shape[0] * inp_shape[1], inp_shape[2])
        inp_embed = self.embedding(batch_input_flat)

        id_embed = torch.eye(inp_shape[1]).repeat_interleave(inp_shape[0] * inp_shape[2], 0).reshape(inp_shape[1], inp_shape[0], inp_shape[2], inp_shape[1])
        id_embed = id_embed.transpose(1, 0)
        id_embed = id_embed.reshape(inp_shape[0] * inp_shape[1], inp_shape[2], inp_shape[1])
        id_embed = to_torch(id_embed, dtype=torch.int32, device=self.device)
        inp_embed = torch.cat([inp_embed, id_embed], axis=-1)
        batch_size = inp_embed.shape[0]

        packed_seq = pack_padded_sequence(inp_embed, inp_len, batch_first=True, enforce_sorted=False)

        if state is None:
            h_state = to_torch(torch.zeros(1, batch_size, self.hidden_size), dtype=torch.float32, device=self.device)
            c_state = to_torch(torch.zeros(1, batch_size, self.hidden_size), dtype=torch.float32, device=self.device)
        else:
            state = torch.tensor(state, dtype=torch.float32).to(self.device)
            h_state, c_state = torch.unbind(state, dim=1)
            h_state = h_state.reshape(1, batch_size, -1)
            c_state = c_state.reshape(1, batch_size, -1)

        state = (h_state, c_state)
        rnn_output, next_hidden = self.rnn_layer(packed_seq, state)
        state_out, unpacked_len = pad_packed_sequence(rnn_output, batch_first=True)
        state_out = state_out.reshape(list(inp_shape) + [-1]).transpose(0, 1)
        state_shape = state_out.shape
        state_out = state_out.reshape(state_shape[0], state_shape[1] * state_shape[2], state_shape[3])


        strategy_message = state_out
        att_in, att_w = self.att_layer(state_out, state_out, strategy_message)
        att_out = self.out_layers(att_in).transpose(0, 1)

        fc_in = torch.cat([state_out, att_out], dim=-1)

        self.feature = fc_in.reshape(list(state_shape[0: -1]) + [-1]).transpose(0, 1)

        self.feature = torch.cat([self.feature, obs_embed], axis=-1)

        return self.feature, next_hidden


class MultiAgnRating_Actor(nn.Module):
    def __init__(self, extractor, out_shape, device=torch.device("cuda"), **kargs):
        super().__init__()
        self.extractor = extractor
        self.out_shape = out_shape
        self.hidden_sizes = literal_eval(kargs['hidden_sizes'])

        layers = []

        previous_size = extractor.out_dim

        for size in self.hidden_sizes:
            layers.append(nn.Linear(previous_size, size))
            layers.append(nn.ReLU())
            previous_size = size

        layers.append(nn.Linear(previous_size, out_shape))
        self.layer_out = nn.Sequential(*layers)
        self.device = device

        self.train_cluster_items = kargs["train_cluster_items"]
        self.target_all_list = np.array(kargs["target_item_all_list"])
        self.target_item_list = kargs["target_item_list"]
        self.promote = kargs['promote']

        policy_mask_all = torch.zeros([extractor.agent_num, extractor.n_items], dtype=torch.float)
        policy_mask_all.scatter_(1, torch.tensor(self.target_all_list), 1)

        policy_mask = torch.zeros([extractor.agent_num, extractor.n_items], dtype=torch.float)
        for i in range(len(self.target_item_list)):
            policy_mask[i].scatter_(0, torch.tensor(self.target_item_list[i]), 1)

        mask_list = [policy_mask, policy_mask_all - policy_mask]
        if self.promote == -1 and not kargs.get('train_cluster_w_target', 1):
            mask_list = []
        for i in range(len(self.train_cluster_items)):
            voc_mask = torch.zeros([extractor.agent_num, extractor.n_items], dtype=torch.float)
            voc_mask.scatter_(1, torch.tensor([self.train_cluster_items[i]] * self.extractor.agent_num), 1)
            mask_list.append(voc_mask)

        self.policy_mask = to_torch(torch.stack(mask_list, axis=-1), device=self.device)

    def forward(self, obs, state=None, inp_len=None, group_act=None, item_act=None, info={}):

        batch_input = copy.deepcopy(obs)
        batch_input = to_torch(batch_input, device=self.device)
        inp_shape = batch_input.shape
        if len(inp_shape) == 2:
            for k in batch_input.keys():
                batch_input[k] = batch_input[k].unsqueeze(-1)

            inp_len_list = [1] * np.prod(inp_shape[0: 2])
        elif len(inp_shape) > 2:
            inp_len_list = inp_len.reshape(-1)
        else:
            print('policy network inp_shape error')
            exit()

        feature, next_state = self.extractor(batch_input, inp_len_list, state, group_act, item_act)
        out = self.layer_out(feature)

        last_shape = out.shape[-1]
        if len(inp_shape) == 2:

            out = out.reshape(inp_shape[0], inp_shape[1], last_shape)
            next_state_0 = next_state[0][0].reshape(inp_shape[0], inp_shape[1], -1)
            next_state_1 = next_state[1][0].reshape(inp_shape[0], inp_shape[1], -1)
            next_state = torch.stack([next_state_0, next_state_1], dim=1)

        return out, next_state
