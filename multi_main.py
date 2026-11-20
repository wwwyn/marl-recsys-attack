import re
import os
import argparse
import warnings
import json
from multi_utils import parse_args

warnings.filterwarnings("ignore")
import torch

if __name__ == "__main__":
    args = parse_args()
    if args.available_cuda_id is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.available_cuda_id
    from multi_trainer import Train

    cur_path = os.path.abspath(__file__)
    pre_path = '/'.join(cur_path.split('/')[0: 3])

    env_conf = {
        "seed": args.seed,
        "max_time_budget": args.max_time_budget,
        "total_time_budget": args.total_time_budget,
        "n_vocab": args.n_vocab,
        "name": args.env_name,
        "agn_num": args.agn_num,
        "act_mask_num": args.act_mask_num,
        "obs": {
            "name": "MultiObs"
        },
        "reward": {
            "name": "Reward",
        },
        'device': args.device,
        'surrogate_epochs': args.surrogate_epochs,
        'available_cuda_id': args.available_cuda_id,
        'save_data_path': args.save_data_path,
        "promote": args.promote,
        "n_real_items": args.n_vocab,
        'target_item_file': args.target_item_file,
        'item_dic_path': args.item_dic_path,
        "train_cluster_file": args.train_cluster_file,
        'shell_name': args.shell_name,
        
        'use_rating': args.use_rating,
        'use_budget': 1,
        'surrogate_data_path': args.surrogate_data_path,
        'behavior_model_path': args.behavior_model_path,
        'hr_scale': args.hr_scale,
        'ndcg_scale': args.ndcg_scale,
    }

    network_conf = {}
    network_conf["name"] = args.network_agn_name
    network_conf["config"] = {
        "agn_num": args.agn_num,
        "hidden_size": args.hidden_size,
        "embedding_size": args.embedding_size,
        "n_items": args.n_vocab + args.act_mask_num,
        "pad_idxs": 0,
        "pretrain": 0,
        "item_emb": None,
        "out_shape": args.n_vocab + args.act_mask_num,
        "num_heads": args.num_heads,
        'use_cluster_input': args.use_cluster_input,
        'act_name': args.act_name,
        "batch_size": args.batch_size,
        "max_time_budget": args.max_time_budget,
        "promote": args.promote,
        "policy_h_sizes": args.policy_h_sizes,
        "meta_policy_h_sizes": args.meta_policy_h_sizes,
        "train_cluster_w_target": args.train_cluster_w_target,
    }

    budget_network_conf = {}
    budget_network_conf["name"] = args.budget_network_agn_name
    budget_network_conf["config"] = {
        "agn_num": args.agn_num,
        "hidden_size": args.hidden_size,
        "embedding_size": args.budget_embedding_size,
        "n_items": args.n_vocab + args.act_mask_num,
        "pad_idxs": 0,
        "use_tanh": args.use_tanh,
        "use_orthogonal_init": args.use_orthogonal_init,
    }
    resources_config = {
        'device': args.device,
        "num_cpus": args.num_cpus
    }

    policy_conf = {}
    policy_conf["name"] = args.policy_name
    policy_conf["config"] = {
        "action_num": args.action_num,
        "max_grad_norm": args.grad_norm,
        "eps_clip": args.epsilon,
        "act_mask_num": args.act_mask_num,
        "ent_coef": args.entropy_factor,
        "meta_ent_coef": args.meta_entropy_factor,
        "rating_ent_coef": args.rating_entropy_factor,
        "budget_ent_coef": args.budget_entropy_factor,
        "advantage_normalization": 0,
        "use_hier": args.use_hier,
        "split_trunk": args.split_trunk,
        "agn_num": args.agn_num,
        "split_time": args.split_time,
        "max_batchsize": args.max_batchsize,
        "meta_act_num": args.meta_act_num,
        'use_init': args.use_init,
        'init_type': args.init_type,
        'last_layer_scale': args.last_layer_scale,
        'norm_adv_before': args.norm_adv_before,
        'behavior_w': args.behavior_w,
        'log_dir': args.log_name,
        'behavior_rating_w': args.behavior_rating_w,
        "min_ratio": args.min_ratio,
        "max_ratio": args.max_ratio,
        "budget_dist_name": args.budget_dist_name,
        "test_repeat": args.test_repeat,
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
        "budget_lr": args.budget_lr,
        "use_lr_decay": args.use_lr_decay,
    }

    config = {
        "env_conf": env_conf,
        "network_conf": network_conf,
        "budget_network_conf": budget_network_conf,
        "policy_conf": policy_conf,
        "optim": optim_conf,
        "resources": resources_config,
        "buffer_size": args.buffer_size,
        "seed": args.seed,
        "log_dir": args.log_name,
    }
    executor = Train(**config)
    result = executor.train(**config["optim"])
