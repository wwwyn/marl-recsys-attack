import numpy as np
import os
import copy
import torch
import sys
import random
import time
# from multiprocessing import Process, Pool, Value
import argparse
import scipy.signal
import math
from tianshou.data import Batch
import numpy as np
import torch
import copy
from typing import Union, Optional
from numbers import Number
desc = ""
parser = argparse.ArgumentParser(description=desc)
# optimization
parser.add_argument("-max_epoch", "--max_epoch", default=100, help='max_epoch', type=int)
parser.add_argument("-step_per_epoch", "--step_per_epoch", default=100, help='step_per_epoch', type=int)
parser.add_argument("-repeat_per_collect", "--repeat_per_collect", default=100, help='repeat_per_collect', type=int)
parser.add_argument("-collect_per_step", "--collect_per_step", default=100, help='collect_per_step', type=int)
parser.add_argument("-episode_per_test", "--episode_per_test", default=10, help='episode_per_test', type=int)
parser.add_argument("-weight_decay", "--weight_decay", default=0, help='weight_decay', type=float)
parser.add_argument('-adv_norm', '--adv_norm', type=int, default=0)
parser.add_argument("-batch_size", "--batch_size", default=32, help='Batch size to use during training.', type=int)
parser.add_argument("-agn_lr", "--agn_lr", default=0.001, help='learning rate.', type=float)
parser.add_argument("-agn_meta_lr", "--agn_meta_lr", default=0.0001, help='meta learning rate.', type=float)
parser.add_argument('-use_lr_decay', '--use_lr_decay', default=0, help='true if temperature is fixed', type=int)
parser.add_argument("-freeze_n", "--freeze_n", default=100, help='freeze_n', type=int)

# resource
parser.add_argument("-num_cpus", "--num_cpus", default=2, help='num_cpus', type=int)

# network conf
parser.add_argument("-hidden_size", "--hidden_size", default=64, help='hidden_size', type=int)
parser.add_argument("-out_hidden_size", "--out_hidden_size", default=64, help='out_hidden_size', type=int)
parser.add_argument("-meta_out_hidden_size", "--meta_out_hidden_size", default=64, help='meta_out_hidden_size', type=int)
parser.add_argument("-embedding_size", "--embedding_size", default=64, help='embedding_size', type=int)
parser.add_argument("-rnn_type", "--rnn_type", default="gru", help='rnn cell type', type=str)
parser.add_argument("-network_agn_name", "--network_agn_name", default="LOKI", help='network agent name', type=str)
parser.add_argument("-num_heads", "--num_heads", default=1, help='num of attention head', type=int)
parser.add_argument("-input_id", "--input_id", default=0, help='input_id', type=int)
parser.add_argument("-use_res", "--use_res", default=1, help='use_res', type=int)
parser.add_argument("-use_lnorm", "--use_lnorm", default=1, help='use_lnorm', type=int)
parser.add_argument("-use_id", "--use_id", default=1, help='use_id', type=int)
parser.add_argument("-act_name", "--act_name", default='relu', help='activation function name', type=str)
parser.add_argument("-use_att_lnorm", "--use_att_lnorm", default=0, help='use_att_lnorm', type=int)
parser.add_argument("-att_type", "--att_type", default='self_att', help='self attention', type=str)
parser.add_argument("-use_att_res", "--use_att_res", default=1, help='use_att_res', type=int)

# env_conf
parser.add_argument("-max_time_budget", "--max_time_budget", help='maximum allowed attack budget', type=int)
parser.add_argument("-time_budget", "--time_budget", default=30, help='budget for each attack agent for loki', type=int)
parser.add_argument("-seed", "--seed", default=1, help='seed', type=int)
parser.add_argument("-env_name", "--env_name", default="AttackEnv", help="environment name", type=str)
parser.add_argument("-is_asyn", "--is_asyn", default=0, help="is_asyn", type=int)
parser.add_argument("-n_vocab", "--n_vocab", default=30000, help='n_vocab', type=int)
parser.add_argument("-agn_num", "--agn_num", default=1, help='agn_num', type=int)
parser.add_argument("-act_mask_num", "--act_mask_num", default=1, help="act_mask_num", type=int)
parser.add_argument("-rec_model_path", "--rec_model_path",  help="pretrained rec model", type=str)
parser.add_argument("-s_test_path", "--s_test_path",  help="s_test path", type=str)
parser.add_argument("-save_data_path", "--save_data_path",  help="save data path", type=str)
parser.add_argument('--model', '-m', type=str, default='FPMC', help='name of models')
parser.add_argument('--dataset', '-d', type=str, default='ml-100k', help='name of datasets')
parser.add_argument('--config_files', type=str, default=None, help='config files')
parser.add_argument('--n_target_item', type=int, default=100, help='n_target_item')
parser.add_argument('--max_pad_len', type=int, default=20, help='max pad length')
parser.add_argument('--agn_id', type=int, default=-1, help='agn_id')
parser.add_argument('--promote', type=int, default=1, help='promote')
parser.add_argument('--norm_reward', type=int, default=0, help='norm reward')
parser.add_argument('--item_embed_path', type=str, help='item_embed_path')
parser.add_argument('--env_zero_init', type=int, default=0, help='env reset clicks')
parser.add_argument('--reward_loss_type', type=str, default='rank_loss', help='reward loss type')
parser.add_argument('--reward_type', type=str, default='indivi', help='indiv or group')
parser.add_argument('--reward_name', type=str, default='Influence_Reward', help='reward name')
parser.add_argument('--shell_name', type=str,  help='local rec shell name')
parser.add_argument('--rec_shell_name_2', type=str,  help='local rec shell name')
parser.add_argument('--eval_data_path', type=str, default=None,
                    help='directory with <dataset>/<dataset>.inter; enables the per-epoch NeuMF evaluation of LOKI')
parser.add_argument('--r_freq', type=int, default=1, help='frequency to calculate reward')
parser.add_argument('--use_rating', type=int, default=0, help='use_rating')
parser.add_argument('--use_budget', type=int, default=0, help='use_budget')
parser.add_argument('--debug_seed', type=int, default=0, help='debug_seed')
# policy_conf
parser.add_argument("-policy_name", "--policy_name", default="DQNPolicy", help="policy name", type=str)
parser.add_argument("-vf_coef", "--vf_coef", default=1.0, help="vf_coef", type=float)
parser.add_argument("-action_num", "--action_num", default=1, help='num of recommendations', type=int)
parser.add_argument("-grad_norm", "--grad_norm", default=5.0, help='gradient norm', type=float)
parser.add_argument('-rew_norm', '--rew_norm', type=int, default=0)
parser.add_argument("-entropy_factor", "--entropy_factor", default=0.01, help='entropy_factor', type=float)
parser.add_argument("-meta_entropy_factor", "--meta_entropy_factor", default=0.01, help='meta_entropy_factor', type=float)
parser.add_argument("-gae_lambda", "--gae_lambda", default=1.0, help='gae_lambda', type=float)
parser.add_argument("-gamma", "--gamma", default=0.99, help='gamma', type=float)
parser.add_argument("-recompute_advantage", "--recompute_advantage", default=False, help='recompute_advantage', type=bool)
parser.add_argument("-reward_scale", "--reward_scale", default=10000, help='reward_scale', type=float)
parser.add_argument("-value_clip", "--value_clip", default=0, help="value normalization", type=int)
parser.add_argument("-use_huber_loss", "--use_huber_loss", default=0, help="user_huber_loss", type=int)
parser.add_argument("-huber_delta", "--huber_delta", default=1, help="huber_delta", type=float)
parser.add_argument("-use_valuenorm", "--use_valuenorm", default=0, help="use_valuenorm", type=int)
parser.add_argument("-use_hier", "--use_hier", default=0, help="use_hier", type=int)
parser.add_argument("-use_diversity_reward", "--use_diversity_reward", default=0, help='use_diversity_reward', type=int)
parser.add_argument("-diversity_reward_type", "--diversity_reward_type", default=0, help='diversity_reward_type', type=str)
parser.add_argument("-diversity_reward_scale", "--diversity_reward_scale", default=0, help='diversity_reward_scale', type=float)
parser.add_argument("-split_trunk", "--split_trunk", default=1, help='split_trunk', type=int)
parser.add_argument("-split_time", "--split_time", default=10, help='split_time', type=int)
parser.add_argument("-use_att", "--use_att", default=0, help='use_att', type=int)
parser.add_argument("-max_batchsize", "--max_batchsize", default=8, help='max batchsize', type=int)
parser.add_argument("-meta_act_num", "--meta_act_num", default=2, help='cluster number for items', type=int)
parser.add_argument("-use_init", "--use_init", default=1, help='use_init', type=int)
parser.add_argument("-sample_size", "--sample_size", default=30, help='sample size', type=int)
parser.add_argument("-use_reward_m", "--use_reward_m", default=0, help='use_reward_m', type=int)
parser.add_argument("-use_debug", "--use_debug", default=0, help='use debug', type=int)
parser.add_argument("-init_type", "--init_type", default="xavier", help="initialization type", type=str)
parser.add_argument("-last_layer_scale", "--last_layer_scale", default=0.01, help='last_layer_scale', type=float)
parser.add_argument("-use_dense_reward", "--use_dense_reward", default=0, help='use dense reward', type=int)
parser.add_argument("-norm_adv_before", "--norm_adv_before", default=1, help='norm_adv_before', type=int)
parser.add_argument("-eval_freq", "--eval_freq", default=10000, help='eval freq', type=int)
# config
parser.add_argument("-buffer_size", "--buffer_size", default=3000000, help='off policy buffer size ', type=int)
parser.add_argument("-log_name", "--log_name", help="log name", type=str)
parser.add_argument("-restore_dir", "--restore_dir", default=None, help='restore the model parameter', type=str)
parser.add_argument('--target_item_file', type=str, help='target item file')
parser.add_argument('--train_cluster_file', type=str, help='target item file')
args = parser.parse_args()

# optimization conf

# log_name config for different run
# args.interact_data_dir = args.log_name + '/' + args.interact_data_dir
# args.agn_train_dir = args.log_name + '/' + args.agn_train_dir
# args.env_train_dir = args.log_name + '/' + args.env_train_dir
# args.agn_pre_train_dir = args.log_name + '/' + args.agn_pre_train_dir
# args.env_pre_train_dir = args.log_name + '/' + args.env_pre_train_dir
# args.dis_train_dir = args.log_name + '/' + args.dis_train_dir
# args.dis_pre_train_dir = args.log_name + '/' + args.dis_pre_train_dir
# args.agn_output_file = args.log_name + '/' + args.agn_output_file
# args.env_output_file = args.log_name + '/' + args.env_output_file
#
# if args.meta_test == 0:
#     os.mkdir(args.log_name)
# os.mkdir(args.log_name)
PAD_ID = 0
UNK_ID = 1
GO_ID = 2
EOS_ID = 3
_START_VOCAB = ['_PAD', '_UNK', '_GO', '_EOS']
# _START_VOCAB = []


def load_data(path, fname):
    """
    """
    session = {}
    output_session = []
    print("Reading data from: %s/%s" % (path, fname))
    with open("%s/%s"%(path,fname), "r") as fin:
        for line in fin:
            tmp = line.strip().split(";")
            if int(tmp[0]) in session:
                session[int(tmp[0])].append(
                    {
                        "click": tmp[2],
                        "rec_list": tmp[3].strip().split(","),
                        "purchase": int(tmp[4].strip()),
                        "log_prob": 0.0,
                        "rec_log_prob": 0.0,
                        "dis_reward": 1.,
                        "env_reward": 1.0})
            else:
                session[int(tmp[0])] = [
                    {
                        "click": tmp[2],
                        "rec_list": tmp[3].strip().split(","),
                        "purchase": int(tmp[4].strip()),
                        "log_prob": 0.0,
                        "rec_log_prob": 0.0,
                        "dis_reward":1.,
                        "env_reward": 1.0}]
            if session[int(tmp[0])][-1]["click"] not in session[int(tmp[0])][-1]["rec_list"]:
                session[int(tmp[0])][-1]["rec_list"] += [session[int(tmp[0])][-1]["click"]]

        skey = sorted(session.keys())
        for key in skey:
            if len(session[key]) >= args.min_data_len and len(session[key]) <= args.max_data_len:
                output_session.append(session[key])
        print("Number of sessions after filtering:", len(output_session))
    return output_session


def nan_weighted_avg(vals, weights, axis=None):
    """

    :param vals: The values to be averaged on.
    :param weights: The weights of weighted avrage.
    :param axis: On which axis to calculate the weighted avrage. (Default value = None)

    """
    assert vals.shape == weights.shape, AssertionError(f"{vals.shape} & {weights.shape}")
    vals = vals.copy()
    weights = weights.copy()
    res = (vals * weights).sum(axis=axis) / weights.sum(axis=axis)
    return np.nan_to_num(res, nan=vals[0])


def robust_auc(y_true, y_pred):
    """

    Calculate AUC.

    """
    try:
        return roc_auc_score(y_true, y_pred)
    except:
        return np.nan


def merge_dicts(d1, d2):
    """

    :param d1: Dict 1.
    :type d1: dict
    :param d2: Dict 2.
    :returns: A new dict that is d1 and d2 deep merged.
    :rtype: dict

    """
    merged = copy.deepcopy(d1)
    deep_update(merged, d2, True, [])
    return merged


def deep_update(
    original, new_dict, new_keys_allowed=False, whitelist=None, override_all_if_type_changes=None,
):
    """Updates original dict with values from new_dict recursively.
    If new key is introduced in new_dict, then if new_keys_allowed is not
    True, an error will be thrown. Further, for sub-dicts, if the key is
    in the whitelist, then new subkeys can be introduced.

    :param original: Dictionary with default values.
    :type original: dict
    :param new_dict(dict: dict): Dictionary with values to be updated
    :param new_keys_allowed: Whether new keys are allowed. (Default value = False)
    :type new_keys_allowed: bool
    :param whitelist: List of keys that correspond to dict
    values where new subkeys can be introduced. This is only at the top
    level. (Default value = None)
    :type whitelist: Optional[List[str]]
    :param override_all_if_type_changes: List of top level
    keys with value=dict, for which we always simply override the
    entire value (dict), iff the "type" key in that value dict changes. (Default value = None)
    :type override_all_if_type_changes: Optional[List[str]]
    :param new_dict:

    """
    whitelist = whitelist or []
    override_all_if_type_changes = override_all_if_type_changes or []

    for k, value in new_dict.items():
        if k not in original and not new_keys_allowed:
            raise Exception("Unknown config parameter `{}` ".format(k))

        # Both orginal value and new one are dicts.
        if isinstance(original.get(k), dict) and isinstance(value, dict):
            # Check old type vs old one. If different, override entire value.
            if (
                k in override_all_if_type_changes
                and "type" in value
                and "type" in original[k]
                and value["type"] != original[k]["type"]
            ):
                original[k] = value
            # Whitelisted key -> ok to add new subkeys.
            elif k in whitelist:
                deep_update(original[k], value, True)
            # Non-whitelisted key.
            else:
                deep_update(original[k], value, new_keys_allowed)
        # Original value not a dict OR new value not a dict:
        # Override entire value.
        else:
            original[k] = value
    return original


def get_seqlen(done_seq):
    """

    :param done_seq:

    """
    seqlen = []
    length = 0
    for i, done in enumerate(done_seq):
        length += 1
        if done:
            seqlen.append(length)
            length = 0
    if length > 0:
        seqlen.append(length)
    return np.array(seqlen)


def generate_seq(seqlen, list):
    """

    :param seqlen: param list:
    :param list:

    """
    res = []
    index = 0
    maxlen = np.max(seqlen)
    for i in seqlen:
        if isinstance(list, torch.Tensor):
            res.append(torch.cat((list[index : index + i], torch.zeros_like(list[: maxlen - i])), dim=0,))
        else:
            res.append(np.concatenate((list[index : index + i], np.zeros_like(list[: maxlen - i])), axis=0))
        index += i
    if isinstance(list, torch.Tensor):
        res = torch.stack(res, dim=0)
    else:
        res = np.stack(res, axis=0)
    return res


def sequence_batch(batch):
    """

    :param batch:

    """
    seqlen = get_seqlen(batch.done)
    # print(seqlen.max())
    # print(len(seqlen))
    res = Batch()
    # print(batch.keys())

    for v in batch.keys():
        if v not in ["policy", "info"]:
            res[v] = generate_seq(seqlen, batch[v])
        else:
            res[v] = batch[v]
    res.seqlen = seqlen
    return res


def flatten_seq(seq, seqlen):
    """

    :param seq: param seqlen:
    :param seqlen:

    """
    res = []
    for i, length in enumerate(seqlen):
        res.append(seq[i][:length])
    if isinstance(seq, torch.Tensor):
        res = torch.cat(res, dim=0)
    else:
        res = np.concatenate(res, axis=0)

    return res


def flatten_batch(batch):
    """

    :param batch:

    """
    for v in batch.keys():
        if v in ["policy", "info", "seqlen"]:
            continue
        batch[v] = flatten_seq(batch[v], batch.seqlen)
    return batch


def to_numpy(
    x: Union[Batch, dict, list, tuple, np.ndarray, torch.Tensor]
) -> Union[Batch, dict, list, tuple, np.ndarray, torch.Tensor]:
    """

    :param x: Union[Batch:
    :param dict: param list:
    :param tuple: param np.ndarray:
    :param torch: Tensor]:
    :param x: Union[Batch:
    :param list:
    :param np.ndarray:
    :param torch.Tensor]:
    :param x: Union[Batch:

    """
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    elif isinstance(x, dict):
        for k, v in x.items():
            x[k] = to_numpy(v)
    elif isinstance(x, Batch):
        x.to_numpy()
    elif isinstance(x, (list, tuple)):
        try:
            x = to_numpy(_parse_value(x))
        except TypeError:
            x = [to_numpy(e) for e in x]
    else:  # fallback
        x = np.asanyarray(x)
    return x


def to_torch(
    x: Union[Batch, dict, list, tuple, np.ndarray, torch.Tensor],
    dtype: Optional[torch.dtype] = None,
    device: Union[str, int, torch.device] = "cpu",
) -> Union[Batch, dict, list, tuple, np.ndarray, torch.Tensor]:
    """

    :param x: Union[Batch:
    :param dict: param list:
    :param tuple: param np.ndarray:
    :param torch: Tensor]:
    :param dtype: Optional[torch.dtype]:  (Default value = None)
    :param device: Union[str:
    :param int: param torch.device]:  (Default value = 'cpu')
    :param x: Union[Batch:
    :param list:
    :param np.ndarray:
    :param torch.Tensor]:
    :param dtype: Optional[torch.dtype]:  (Default value = None)
    :param device: Union[str:
    :param torch.device]: (Default value = 'cpu')
    :param x: Union[Batch:
    :param dtype: Optional[torch.dtype]:  (Default value = None)
    :param device: Union[str:

    """
    if isinstance(x, torch.Tensor):
        if dtype is not None:
            x = x.type(dtype)
        x = x.to(device)
    elif isinstance(x, dict):
        for k, v in x.items():
            x[k] = to_torch(v, dtype, device)
    elif isinstance(x, Batch):
        x.to_torch(dtype, device)
    elif isinstance(x, (np.number, np.bool_, Number)):
        x = to_torch(np.asanyarray(x), dtype, device)
    elif isinstance(x, (list, tuple)):
        try:
            x = to_torch(_parse_value(x), dtype, device)
        except TypeError:
            x = [to_torch(e, dtype, device) for e in x]
    else:  # fallback
        x = np.asanyarray(x)
        if issubclass(x.dtype.type, (np.bool_, np.number)):
            x = torch.from_numpy(x).to(device)
            if dtype is not None:
                x = x.type(dtype)
        else:
            raise TypeError(f"object {x} cannot be converted to torch.")
    return x


def to_torch_as(x: Union[torch.Tensor, dict, Batch, np.ndarray], y: torch.Tensor) -> Union[dict, Batch, torch.Tensor]:
    """

    :param x: Union[torch.Tensor:
    :param dict: param Batch:
    :param np: ndarray]:
    :param y: torch.Tensor:
    :param x: Union[torch.Tensor:
    :param Batch:
    :param np.ndarray]:
    :param y: torch.Tensor:
    :param x: Union[torch.Tensor:
    :param y: torch.Tensor:
    :returns: to_torch(x, dtype=y.dtype, device=y.device)``.

    """
    assert isinstance(y, torch.Tensor)
    return to_torch(x, dtype=y.dtype, device=y.device)


def update_lr(optimizer, initial_lr, update, num_updates, use_linear_lr_decay):
    if use_linear_lr_decay:
        lr = initial_lr * (1.0 - (update / float(num_updates)))
    else:
        lr = initial_lr
    assert lr >= 0.0, 'lr is negative'

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr

def flat_2d_list(x_list):
    res = []
    for xi in x_list:
        res += xi
    return list(set(res))


def get_act_fn(act_name):
    if act_name == 'relu':
        act_fn = torch.nn.ReLU
    elif act_name == 'tanh':
        act_fn = torch.nn.tanh
    elif act_name == 'elu':
        act_fn = torch.nn.ELU
    elif act_name == 'leaky_relu':
        act_fn = torch.nn.LeakyReLU
    elif act_name == 'sigmoid':
        act_fn = torch.nn.sigmoid
    elif act_name == 'same':
        return torch.nn.identity
    else:
        print('no act_fn, error')
        exit()
    return act_fn
