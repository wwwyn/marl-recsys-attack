import re
import os
import sys
sys.path.insert(1, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'target_recommenders')))
import argparse
from multi_trainer_LOKI import Train
import warnings
import json
from multi_utils import args

warnings.filterwarnings("ignore")
import torch

if __name__ == "__main__":

    # print(os.cpu_count())
    cur_path = os.path.abspath(__file__)
    pre_path = '/'.join(cur_path.split('/')[0: 3])

    env_conf = {
        "seed": args.seed,
        "time_budget": args.time_budget,
        "n_vocab": args.n_vocab,
        "name": args.env_name,
        "agn_num": args.agn_num,
        "act_mask_num": args.act_mask_num,
        "is_asyn": args.is_asyn,
        "obs": {
            "name": "MultiObs"
        },
        "reward": {
            "name": args.reward_name,
        },
        'device': "cuda",
        "s_test_path": args.s_test_path,
        "rec_model_path": args.rec_model_path,
        'save_data_path': args.save_data_path,
        'rec_model': args.model,
        'config_files': args.config_files,
        'model': args.model,
        'dataset': args.dataset,
        'n_target_item': args.n_target_item,
        "max_pad_len": args.max_pad_len,
        "reward_scale": args.reward_scale,
        "agn_id": args.agn_id,
        "promote": args.promote,
        "norm_reward": args.norm_reward,
        "n_real_items": args.n_vocab,
        'target_item_file': args.target_item_file,
        "train_cluster_file": args.train_cluster_file,
        'env_zero_init': args.env_zero_init,
        'reward_loss_type': args.reward_loss_type,
        'reward_type': args.reward_type,
        'shell_name': args.shell_name,
        'rec_shell_name_2': args.rec_shell_name_2,
        'r_freq': args.r_freq,
        'sample_size': args.sample_size,
        'use_dense_reward': args.use_dense_reward,
        'eval_data_path': args.eval_data_path,
    }

    network_conf = {}
    network_conf["name"] = args.network_agn_name
    network_conf["config"] = {
        "agn_num": args.agn_num,
        "hidden_size": args.hidden_size,
        "out_hidden_size": args.out_hidden_size,
        "meta_out_hidden_size": args.meta_out_hidden_size,
        "embedding_size": args.embedding_size,
        "n_items": args.n_vocab + args.act_mask_num,
        "pad_idxs": 0,  # TODO: handle multiple indexes
        "pretrain": 0,
        "item_emb": None,
        "out_shape": args.n_vocab + args.act_mask_num,
        "rnn_type": args.rnn_type,
        "num_heads": args.num_heads,
        "input_id": args.input_id,
        "agn_id": args.agn_id,
        "use_att": args.use_att,
        'item_embed_path': args.item_embed_path,
        'use_res': args.use_res,
        'use_lnorm': args.use_lnorm,
        'use_id': args.use_id,
        'act_name': args.act_name,
        'use_att_lnorm': args.use_att_lnorm,
        'att_type': args.att_type,
        "batch_size": args.batch_size,
        "time_budget": args.time_budget,
        'use_att_res': args.use_att_res,
        "promote": args.promote,
    }

    resources_config = {
        'device': "cuda",
        "num_cpus": args.num_cpus
    }

    policy_conf = {}
    policy_conf["name"] = args.policy_name
    policy_conf["config"] = {
        "action_num": args.action_num,
        "max_grad_norm": args.grad_norm,
        "reward_normalization": args.rew_norm,
        "act_mask_num": args.act_mask_num,
        "ent_coef": args.entropy_factor,
        "meta_ent_coef": args.meta_entropy_factor,
        "vf_coef": args.vf_coef,
        "gae_lambda": args.gae_lambda,
        "advantage_normalization": args.adv_norm,
        "discount_factor": args.gamma,
        "recompute_advantage": args.recompute_advantage,
        "value_clip": args.value_clip,
        "use_huber_loss": args.use_huber_loss,
        "huber_delta": args.huber_delta,
        "use_valuenorm": args.use_valuenorm,
        "use_hier": args.use_hier,
        "diversity_reward_scale": args.diversity_reward_scale,
        "use_diversity_reward": args.use_diversity_reward,
        "diversity_reward_type": args.diversity_reward_type,
        "split_trunk": args.split_trunk,
        "agn_num": args.agn_num,
        "split_time": args.split_time,
        "max_batchsize": args.max_batchsize,
        "meta_act_num": args.meta_act_num,
        'use_res': args.use_res,
        'use_lnorm': args.use_lnorm,
        'use_id': args.use_id,
        'use_init': args.use_init,
        'use_reward_m': args.use_reward_m,
        'sample_size': args.sample_size,
        'use_debug': args.use_debug,
        'init_type': args.init_type,
        'last_layer_scale': args.last_layer_scale,
        'use_dense_reward': args.use_dense_reward,
        'norm_adv_before': args.norm_adv_before,
        'eval_freq': args.eval_freq,
        "buffer_size": args.buffer_size,
    }

    optim_conf = {
        "max_epoch": args.max_epoch,
        "step_per_epoch": args.step_per_epoch,
        "repeat_per_collect": args.repeat_per_collect,
        "collect_per_step": args.collect_per_step,
        "episode_per_test": args.episode_per_test,
        "batch_size": args.batch_size,
        "weight_decay": args.weight_decay,
        "lr": args.agn_lr,
        "meta_lr": args.agn_meta_lr,
        "use_lr_decay": args.use_lr_decay,
        "freeze_n": args.freeze_n,
    }

    config = {
        "env_conf": env_conf,
        "network_conf": network_conf,
        "policy_conf": policy_conf,
        "optim": optim_conf,
        "resources": resources_config,
        "buffer_size": args.buffer_size,
        "seed": args.seed,
        "log_dir": args.log_name,
        "train_paths": args.log_name,
        "valid_paths": args.log_name,
        "test_paths": args.log_name,
        "policy_path": args.restore_dir,
    }
    executor = Train(**config)
    result = executor.train(**config["optim"])

