from copy import deepcopy
import torch
import numpy as np
from torch import nn
import torch.nn.functional as F
from copy import deepcopy
import sys
import copy

from tianshou.data import to_torch

from multi_utils import get_act_fn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
import json


class LOKI_Extractor(nn.Module):

    def __init__(self, device="cpu", **kargs):
        super().__init__()
        self.device = device
        self.hidden_size = kargs["hidden_size"]
        self.out_hidden_size = kargs["out_hidden_size"]

        # embedding layer
        self.embedding_size = kargs["embedding_size"]
        self.n_items = kargs["n_items"]
        self.pad_idxs = kargs["pad_idxs"]
        self.rnn_type = kargs["rnn_type"]

        self.agent_num = kargs["agn_num"]
        self.num_heads = kargs["num_heads"]
        self.agn_id = kargs["agn_id"]
        self.act_f = get_act_fn(kargs['act_name'])
        self.batch_size = kargs['batch_size']
        self.time_budget = kargs['time_budget']
        self.out_dim = self.hidden_size

        self.embedding = torch.nn.Embedding(
            num_embeddings=self.n_items, embedding_dim=self.embedding_size, padding_idx=self.pad_idxs)
        # if kargs['pretrain'] == 0:
        #     nn.init.normal_(self.embedding.weight, std=0.1)
        # else:
        if kargs['item_embed_path'] is not None:
            with open(kargs['item_embed_path'], 'r') as f:
                item_embed = np.array(json.load(f))
            self.embedding.weight.data.copy_(torch.from_numpy(item_embed))

        if self.rnn_type == "gru":
            rnn_cell = nn.GRU
        elif self.rnn_type == "lstm":
            rnn_cell = nn.LSTM
        else:
            print('need to specify rnn type')
            exit()

        self.n_clusters = kargs["n_clusters"]
        self.inp_dim = kargs['embedding_size'] + self.n_clusters

        self.rnn_layer = rnn_cell(self.inp_dim, self.hidden_size, batch_first=True)

    def forward(self, batch_input, inp_len, state=None, group_act=None):
        """
        :param batch_input: [b, n, T]
        :param inp_len: [b] list
        :param state: [b, 2, n, h]
        :return:
            self.feature: [b, n, T, h]
            state: ([1, b * n, h], [1, b * n, h])
        """
        batch_input_flat = to_torch(batch_input.click, dtype=torch.int32, device=self.device)
        inp_shape = batch_input_flat.shape
        batch_input_flat = batch_input_flat.reshape(inp_shape[0] * inp_shape[1], inp_shape[2])  # [b*n, T]
        inp_embed = self.embedding(batch_input_flat)  # [b*n, T, emb]

        if group_act is not None:
            group_act = to_torch(group_act, dtype=torch.int64, device=self.device)
            group_act_embed = F.one_hot(group_act, self.n_clusters).to(dtype=torch.float32)
        else:
            group_act_embed = torch.zeros([inp_shape[0] * inp_shape[1], inp_shape[2], self.n_clusters]).to(self.device)
        group_act_embed = group_act_embed.reshape(inp_shape[0] * inp_shape[1], inp_shape[2], self.n_clusters)
        inp_embed = torch.cat([inp_embed, group_act_embed], axis=-1)  # [b*n, T, emb + n_cluster]

        batch_size = inp_embed.shape[0]

        packed_seq = pack_padded_sequence(inp_embed, inp_len, batch_first=True, enforce_sorted=False)

        if state is None:
            h_state = to_torch(torch.zeros(1, batch_size, self.hidden_size), dtype=torch.float32, device=self.device)
            if self.rnn_type == "lstm":
                c_state = to_torch(torch.zeros(1, batch_size, self.hidden_size), dtype=torch.float32, device=self.device)
            else:
                state = h_state
        else:
            if self.rnn_type == "lstm":
                # print(state.shape)
                h_state, c_state = torch.unbind(state, dim=1)
                h_state = h_state.reshape(1, batch_size, -1)
                c_state = c_state.reshape(1, batch_size, -1)
                # h_state = state[:, 0, ...].reshape(1, batch_size, -1)
                # c_state = state[:, 1, ...].reshape(1, batch_size, -1)
            else:
                state = state.reshape(1, batch_size, -1)

        if self.rnn_type == "lstm":
            state = (h_state, c_state)

        rnn_output, next_hidden = self.rnn_layer(packed_seq, state)

        state_out, unpacked_len = pad_packed_sequence(rnn_output, batch_first=True)  # [b*n, T, h]
        state_out = state_out.reshape(list(inp_shape) + [-1]).transpose(0, 1)  # [n, b, T, h]
        self.feature = state_out.transpose(0, 1)
        return self.feature, next_hidden


class LOKI_Actor(nn.Module):
    def __init__(self, extractor, out_shape, device=torch.device("cuda"), **kargs):
        """
        :param extractor:
        :param out_shape: num items
        :param device:
        :param kargs:
        """
        super().__init__()
        self.extractor = extractor
        self.out_shape = out_shape
        # only one last layer
        # self.group_select = nn.Sequential(nn.Linear(extractor.out_dim, extractor.out_hidden_size), self.act_f(), nn.Linear(extractor.out_hidden_size, 2))
        # self.layer_out = nn.Sequential(nn.Linear(extractor.out_dim, extractor.out_hidden_size), self.act_f(), nn.Linear(extractor.out_hidden_size, out_shape))
        self.layer_out = nn.Linear(extractor.out_dim, out_shape)
        self.device = device

        self.train_cluster_items = kargs["train_cluster_items"]
        self.target_all_list = np.array(kargs["target_item_all_list"])
        self.target_item_list = kargs["target_item_list"]
        self.demote = kargs['promote']

        policy_mask_all = torch.zeros([extractor.agent_num, extractor.n_items], dtype=torch.float)
        policy_mask_all.scatter_(1, torch.tensor(self.target_all_list), 1)
        mask_list = [policy_mask_all]
        if self.demote == -1:
            mask_list = []
        #mask_list = [policy_mask_all]
        for i in range(len(self.train_cluster_items)):
            voc_mask = torch.zeros([extractor.agent_num, extractor.n_items], dtype=torch.float)
            voc_mask.scatter_(1, torch.tensor([self.train_cluster_items[i]] * self.extractor.agent_num), 1)
            mask_list.append(voc_mask)

        self.policy_mask = to_torch(torch.stack(mask_list, axis=-1), device=self.device)

    def forward(self, obs, state=None, inp_len=None, group_act=None, info={}):
        """
        :param obs: [n_env, n] or [b, n, T]
        :param state: [n_layer, b, h]
        :param inp_len: [b, n]
        :param info:
        :return:
            out: [b, n, T, h]
            next_state: [b, 2, n, h]
        """
        # print('actor input obs', obs)
        batch_input = copy.deepcopy(obs)  # only utilize click seq as input
        batch_input = to_torch(batch_input, device=self.device)
        inp_shape = batch_input.shape
        # print('inp_shape', inp_shape)
        if len(inp_shape) == 2:
            for k in batch_input.keys():
                batch_input[k] = batch_input[k].unsqueeze(-1)  # [n_env, n, 1]
            # during prediction, the length is always 1
            inp_len_list = [1] * np.prod(inp_shape[0: 2])
        elif len(inp_shape) > 2:
            inp_len_list = inp_len.reshape(-1)
            # for k in batch_input.keys():
            #     print(k, batch_input[k].shape)
            # print(batch_input)
        else:
            print('policy network inp_shape error')
            exit()
        # [b, n, T, h] [n_layer, b, h]
        feature, next_state = self.extractor(batch_input, inp_len_list, state, group_act)
        out = self.layer_out(feature)  # [b, n, T, h]
        # group_out = self.group_select(feature)
        # if len(inp_shape) == 2:
        #     print('out_shape', out.shape)
        #     print('inp_shape', inp_shape)
        #     print('state0 shape', next_state[0][0].shape)
        #     print('state1 shape', next_state[1][0].shape)
        #     exit()
        # out = out.permute(1, 0, 2)
        # h
        last_shape = out.shape[-1]
        if len(inp_shape) == 2:
            # [n_env, n_user, h]
            out = out.reshape(inp_shape[0], inp_shape[1], last_shape)
            # group_out = group_out.reshape(inp_shape[0], inp_shape[1], group_out.shape[-1])
            if self.extractor.rnn_type == 'lstm':
                next_state_0 = next_state[0][0].reshape(inp_shape[0], inp_shape[1], -1)
                next_state_1 = next_state[1][0].reshape(inp_shape[0], inp_shape[1], -1)
                next_state = torch.stack([next_state_0, next_state_1], dim=1)  # [b, 2, n, h]
                # print('inp_shape', inp_shape)
                # print(next_state.shape, next_state_0.shape)
                # exit()
            else:
                next_state = next_state[0].reshape(inp_shape[0], inp_shape[1], -1)
        # elif len(inp_shape) == 3:
        #     # print('reshape', inp_shape, last_shape)
        #     out = out.reshape(inp_shape[0], inp_shape[1], inp_shape[2], last_shape)
        return out, next_state


class LOKI_low_Actor(nn.Module):
    def __init__(self, device=torch.device("cuda"), **kargs):
        """
        :param kargs:
        """
        super().__init__()

        self.train_cluster_items = kargs["train_cluster_items"]
        self.target_all_list = kargs["target_item_all_list"]
        self.target_item_list = kargs["target_item_list"]
        self.agn_num = kargs["agn_num"]
        self.n_items = kargs["n_items"]
        self.device = device
        self.n_clusters = kargs["n_clusters"]
        self.hidden_size = kargs["hidden_size"]
        self.rnn_type = kargs["rnn_type"]
        self.demote = kargs['promote']
        policy_mask_all = torch.zeros([self.agn_num, self.n_items], dtype=torch.float)
        policy_mask_all.scatter_(1, torch.tensor(self.target_all_list), 1)
        mask_list = [policy_mask_all]
        if self.demote == -1:
            mask_list = []
        for i in range(len(self.train_cluster_items)):
            voc_mask = torch.zeros([self.agn_num, self.n_items], dtype=torch.float)
            voc_mask.scatter_(1, torch.tensor([self.train_cluster_items[i]] * self.agn_num), 1)
            mask_list.append(voc_mask)

        self.policy_mask = to_torch(torch.stack(mask_list, axis=-1), device=self.device).transpose(1, 2)  #[n, n_cluster, n_items]

    def forward(self, obs, state=None, inp_len=None, item_act=None, group_act=None, info={}):
        """
        :param group_act: [n_env, n] or [b, n, T]
        :param info:
        :return:
            out: [b, n, T, voc]
            next_state: [b, 2, n, h]
        """
        inp_shape = group_act.shape
        group_act = to_torch(group_act, dtype=torch.int64, device=self.device)
        group_act = F.one_hot(group_act, self.n_clusters).to(dtype=torch.float32)
        #print('g shape', group_act.shape, self.policy_mask.shape)

        batch_size = group_act.shape[0]
        h_state = to_torch(torch.zeros(1, batch_size, self.hidden_size), dtype=torch.float32, device=self.device)
        if self.rnn_type == "lstm":
            next_state = to_torch(torch.zeros(1, batch_size, self.hidden_size), dtype=torch.float32, device=self.device)
        else:
            next_state = h_state

        if self.rnn_type == 'lstm':
            next_state_0 = next_state[0][0].reshape(inp_shape[0], inp_shape[1], -1)
            next_state_1 = next_state[1][0].reshape(inp_shape[0], inp_shape[1], -1)
            next_state = torch.stack([next_state_0, next_state_1], dim=1)  # [b, 2, n, h]
            # print('inp_shape', inp_shape)
            # print(next_state.shape, next_state_0.shape)
            # exit()
        else:
            next_state = next_state[0].reshape(inp_shape[0], inp_shape[1], -1)

        out = torch.einsum('bntc,ncm->bntm', group_act, self.policy_mask)  # [n_env, n, t, n_voc]

        # elif len(inp_shape) == 3:
        #     # print('reshape', inp_shape, last_shape)
        #     out = out.reshape(inp_shape[0], inp_shape[1], inp_shape[2], last_shape)
        return out, next_state
