import torch
import numpy as np
from torch import nn
import torch.nn.functional as F
from copy import deepcopy
import sys
import math
import torch.nn.functional as F
from torch.autograd import Variable
from tianshou.data import to_torch
import math


class Attention(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.get_w = nn.Sequential(nn.Linear(in_dim * 2, in_dim), nn.ReLU(), nn.Linear(in_dim, 1))

        self.fc = nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(),)

    def forward(self, value, key):
        key = key.unsqueeze(dim=1)
        length = value.shape[1]
        key = key.repeat([1, length, 1])
        weight = self.get_w(torch.cat((key, value), dim=-1)).squeeze()  # B * l
        weight = weight.softmax(dim=-1).unsqueeze(dim=-1)  # B * l * 1
        out = (value * weight).sum(dim=1)
        out = self.fc(out)
        return out


class MaskAttention(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.get_w = nn.Sequential(nn.Linear(in_dim * 2, in_dim), nn.ReLU(), nn.Linear(in_dim, 1))

        self.fc = nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(),)

    def forward(self, value, key, seq_len, maxlen=9):
        # seq_len: (batch,)
        device = value.device
        key = key.unsqueeze(dim=1)
        length = value.shape[1]
        key = key.repeat([1, length, 1])  # (batch, 9, 64)
        weight = self.get_w(torch.cat((key, value), dim=-1)).squeeze(-1)  # (batch, 9)
        mask = sequence_mask(seq_len + 1, maxlen=maxlen, device=device)
        weight[~mask] = float("-inf")
        weight = weight.softmax(dim=-1).unsqueeze(dim=-1)
        out = (value * weight).sum(dim=1)
        out = self.fc(out)
        return out


class TFMaskAttention(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.get_w = nn.Sequential(nn.Linear(in_dim * 2, in_dim), nn.ReLU(), nn.Linear(in_dim, 1))

        self.fc = nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(),)

    def forward(self, value, key, seq_len, maxlen=9):
        device = value.device
        key = key.unsqueeze(dim=1)
        length = value.shape[1]
        key = key.repeat([1, length, 1])
        weight = self.get_w(torch.cat((key, value), dim=-1)).squeeze(-1)
        mask = sequence_mask(seq_len + 1, maxlen=maxlen, device=device)
        mask = mask.repeat(1, 3)  # (batch, 9*3)
        weight[~mask] = float("-inf")
        weight = weight.softmax(dim=-1).unsqueeze(dim=-1)
        out = (value * weight).sum(dim=1)
        out = self.fc(out)
        return out


class NNAttention(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.q_net = nn.Linear(in_dim, out_dim)
        self.k_net = nn.Linear(in_dim, out_dim)
        self.v_net = nn.Linear(in_dim, out_dim)

    def forward(self, Q, K, V):
        q = self.q_net(Q)
        k = self.k_net(K)
        v = self.v_net(V)

        attn = torch.einsum("ijk,ilk->ijl", q, k)
        attn = attn.to(Q.device)
        attn_prob = torch.softmax(attn, dim=-1)

        attn_vec = torch.einsum("ijk,ikl->ijl", attn_prob, v)

        return attn_vec


class Reshape(nn.Module):
    def __init__(self, *args):
        super(Reshape, self).__init__()
        self.shape = args

    def forward(self, x):
        return x.view(self.shape)


class DARNN(nn.Module):
    def __init__(self, device="cpu", **kargs):
        super().__init__()
        self.emb_dim = kargs["emb_dim"]
        self.hidden_size = kargs["hidden_size"]
        self.num_layers = kargs["num_layers"]
        self.is_bidir = kargs["is_bidir"]
        self.dropout = kargs["dropout"]
        self.seq_len = kargs["seq_len"]
        self.interval = kargs["interval"]
        self.today_length = 238
        self.prev_length = 240
        self.input_length = 480
        self.input_size = 6

        self.rnn = nn.LSTM(
            input_size=self.input_size + self.emb_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=self.is_bidir,
            dropout=self.dropout,
        )
        self.prev_rnn = nn.LSTM(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=self.is_bidir,
            dropout=self.dropout,
        )
        self.fc_out = nn.Linear(in_features=self.hidden_size * 2, out_features=1)
        self.attention = NNAttention(self.hidden_size, self.hidden_size)
        self.act_out = nn.Sigmoid()
        if self.emb_dim != 0:
            self.pos_emb = nn.Embedding(self.input_length, self.emb_dim)

    def forward(self, inputs):
        inputs = inputs.view(-1, self.input_length, self.input_size)  # [B, T, F]
        today_input = inputs[:, : self.today_length, :]
        today_input = torch.cat((torch.zeros_like(today_input[:, :1, :]), today_input), dim=1)
        prev_input = inputs[:, 240 : 240 + self.prev_length, :]
        if self.emb_dim != 0:
            embedding = self.pos_emb(torch.arange(end=self.today_length + 1, device=inputs.device))
            embedding = embedding.repeat([today_input.size()[0], 1, 1])
            today_input = torch.cat((today_input, embedding), dim=-1)
        prev_outs, _ = self.prev_rnn(prev_input)
        today_outs, _ = self.rnn(today_input)

        outs = self.attention(today_outs, prev_outs, prev_outs)
        outs = torch.cat((today_outs, outs), dim=-1)
        outs = outs[:, range(0, self.seq_len * self.interval, self.interval), :]
        # outs = self.fc_out(outs).squeeze()
        return self.act_out(self.fc_out(outs).squeeze(-1)), outs


class Transpose(nn.Module):
    def __init__(self, dim1=0, dim2=1):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        return x.transpose(self.dim1, self.dim2)


class SelfAttention(nn.Module):
    def __init__(self, *args, **kargs):
        super().__init__()
        self.attention = nn.MultiheadAttention(*args, **kargs)

    def forward(self, q, k, v):
        return self.attention(q, k, v)[0], self.attention(q, k, v)[1]


def onehot_enc(y, len):
    y = y.unsqueeze(-1)
    y_onehot = torch.zeros(y.shape[0], len)
    # y_onehot.zero_()
    y_onehot.scatter(1, y, 1)
    return y_onehot


def sequence_mask(lengths, maxlen=None, dtype=torch.bool, device=None):
    if maxlen is None:
        maxlen = lengths.max()
    mask = ~(torch.ones((len(lengths), maxlen), device=device).cumsum(dim=1).t() > lengths).t()
    mask.type(dtype)
    return mask


def one_hot_embedding(labels, num_classes):
    """Embedding labels to one-hot form.

    Args:
      labels: (LongTensor) class labels, sized [N,].
      num_classes: (int) number of classes.

    Returns:
      (tensor) encoded labels, sized [N, #classes].
    """
    y = torch.eye(num_classes)
    return y[labels]


def _sample_gumbel(shape, eps=1e-10, out=None):
    """
    Sample from Gumbel(0, 1)
    based on
    https://github.com/ericjang/gumbel-softmax/blob/3c8584924603869e90ca74ac20a6a03d99a91ef9/Categorical%20VAE.ipynb ,
    (MIT license)
    """
    U = out.resize_(shape).uniform_() if out is not None else torch.rand(shape)
    return - torch.log(eps - torch.log(U + eps))


def _gumbel_softmax_sample(logits, tau=1, eps=1e-10):
    """
    Draw a sample from the Gumbel-Softmax distribution
    based on
    https://github.com/ericjang/gumbel-softmax/blob/3c8584924603869e90ca74ac20a6a03d99a91ef9/Categorical%20VAE.ipynb
    (MIT license)
    """
    dims = logits.dim()
    gumbel_noise = _sample_gumbel(logits.size(), eps=eps, out=logits.data.new())
    y = logits + Variable(gumbel_noise)
    return F.softmax(y / tau, dims - 1)


def gumbel_softmax_correlated(*logits, tau=1, eps=1e-10):
    shape = logits[0].size()
    dims = logits[0].dim()
    assert len(shape) == 2
    gumbel_noise = _sample_gumbel(shape, eps=eps, out=logits[0].data.new())
    y = [F.softmax((logit + Variable(gumbel_noise)) / tau, dims -1)
         for logit in logits]
    return y


def gumbel_softmax(logits, tau=1, hard=False, eps=1e-10):
    """
    Sample from the Gumbel-Softmax distribution and optionally discretize.
    Args:
      logits: [batch_size, n_class] unnormalized log-probs
      tau: non-negative scalar temperature
      hard: if True, take argmax, but differentiate w.r.t. soft sample y
    Returns:
      [batch_size, n_class] sample from the Gumbel-Softmax distribution.
      If hard=True, then the returned sample will be one-hot, otherwise it will
      be a probability distribution that sums to 1 across classes
    Constraints:
    - this implementation only works on batch_size x num_features tensor for now
    based on
    https://github.com/ericjang/gumbel-softmax/blob/3c8584924603869e90ca74ac20a6a03d99a91ef9/Categorical%20VAE.ipynb ,
    (MIT license)
    """
    shape = logits.size()
    assert len(shape) == 2
    y_soft = _gumbel_softmax_sample(logits, tau=tau, eps=eps)
    if hard:
        _, k = y_soft.data.max(-1)
        # this bit is based on
        # https://discuss.pytorch.org/t/stop-gradients-for-st-gumbel-softmax/530/5
        y_hard = logits.data.new(*shape).zero_().scatter_(-1, k.view(-1, 1), 1.0)
        # this cool bit of code achieves two things:
        # - makes the output value exactly one-hot (since we add then
        #   subtract y_soft value)
        # - makes the gradient equal to y_soft gradient (since we strip
        #   all other gradients)
        y = Variable(y_hard - y_soft.data) + y_soft
    else:
        y = y_soft
    return y


def huber_loss(e, d):
    a = (abs(e) <= d).float()
    b = (e > d).float()
    return a*e**2/2 + b*d*(abs(e)-d/2)

def mse_loss(e):
    return e**2/2


def entropy(pi):
    '''
    return the Entropy of a probability distribution:
    entropy(p) = − SUM (Pi * log(Pi) )
    defintion:
            entropy is a metric to measure the uncertainty of a probability distribution.
    entropy ranges between 0 to 1
    Low entropy means the distribution varies (peaks and valleys).
    High entropy means the distribution is uniform.
    See:
            http://www.cs.csi.cuny.edu/~imberman/ai/Entropy%20and%20Information%20Gain.htm
    '''

    total = 0
    for p in pi:
        p = p / sum(pi)
        if p != 0:
            total += p * math.log(p, 2)
        else:
            total += 0
    total *= -1
    return total


def get_list_entropy(res_list, is_meta):
    res_dic = {}
    for ri in res_list:
        if ri not in res_dic:
            res_dic[ri] = 1
        else:
            res_dic[ri] += 1
    prob_list = []
    for k in res_dic.keys():
        p_k = res_dic[k] / len(res_list)
        prob_list.append(p_k)
    print('res keys', res_dic.keys())
    print('res_list', res_list)
    print('prob', prob_list)
    print('entropy', entropy(prob_list))
    if is_meta:
        base = math.log(2, 2)
    else:
        base = math.log(len(res_list), 2)
    print('base', base)
    # return entropy(prob_list)
    return entropy(prob_list) / base


def get_diversity_reward(reward_type, res_list, is_meta=0):
    if reward_type == 'diff_set':
        dv = len(set(res_list)) / float(len(res_list))
        r_dv = 1 - dv
    elif reward_type == 'entropy':
        dv = get_list_entropy(res_list, is_meta)
        r_dv = 1 - dv
        # r_dv = math.log(len(res_list), 2) - dv
    elif reward_type == 'positive_entropy':
        dv = get_list_entropy(res_list, is_meta)
        r_dv = - dv
    return r_dv
