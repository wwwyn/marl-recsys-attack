import numpy as np
import random
import re
import math
from numbers import Real
from pathlib import Path

from gym import spaces
import matplotlib.pyplot as plt
from scipy import stats
import env
import json
import os
import tianshou as ts
from tianshou.env import SubprocVectorEnv
from tianshou.data import Collector, VectorReplayBuffer, AsyncCollector
from tianshou.utils.net.discrete import Actor, Critic
from tianshou.utils.net.common import Net
import subprocess
import os
os.environ['MKL_THREADING_LAYER'] = 'GNU'
from torch import nn
import network
import torch
torch.set_num_threads(5)
from torch.utils.tensorboard import SummaryWriter
import time
import tqdm
from tianshou.utils import tqdm_config, MovAvg
import pickle
from tianshou.data import Batch

import copy
from multi_utils import update_lr
import ast
import multiprocessing
from multiprocessing import Manager
import pandas as pd
from ast import literal_eval
from behavior_model import load_behavior_checkpoint, mapping_tokens
from surrogate_rec.runtime import write_reward_script

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
TEST_SHELL_DIR = os.path.join(PROJECT_ROOT, "surrogater_rec_train")


def resolve_test_shell_path(shell_name):
    if shell_name is None:
        return None
    if os.path.isabs(shell_name):
        return shell_name
    if os.path.exists(shell_name):
        return shell_name
    candidate = os.path.join(PROJECT_ROOT, shell_name)
    if os.path.exists(candidate):
        return candidate
    name = shell_name
    if name.endswith(".sh"):
        name = name[:-3]
    return os.path.join(TEST_SHELL_DIR, f"{name}.sh")


def replace_cuda_visible_devices(line, cuda_id):
    if cuda_id is None or "CUDA_VISIBLE_DEVICES=" not in line:
        return line
    return re.sub(r"CUDA_VISIBLE_DEVICES=\S+", f"CUDA_VISIBLE_DEVICES={cuda_id}", line)

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return super(NpEncoder, self).default(obj)


def worker_function(id, get_res_shell_i, attack_res_file, agn_num, promote, hr_scale, ndcg_scale, result_list):
    result_path = os.path.join(attack_res_file, "saved", "res.txt")
    if os.path.isfile(result_path):
        os.remove(result_path)
    subprocess.run(["bash", get_res_shell_i], check=True)
    with open(result_path) as f:
        dic_s = ast.literal_eval(f.readlines()[-1])
    batch_r = []
    for agn_i in range(agn_num):
        hr_i = 'agn@{}hit@{}'.format(agn_i, 50)
        ndcg_i = 'agn@{}ndcg@{}'.format(agn_i, 50)
        batch_r.append((dic_s[hr_i] * hr_scale + dic_s[ndcg_i] * ndcg_scale) * promote)
    if not np.isfinite(batch_r).all():
        raise ValueError("Surrogate returned a non-finite reward")
    result_list.append({"id": id, "reward": batch_r})


def compute_epoch_score(target_item_list, metrics):
    """Compute Supplement section 4's score from unscaled surrogate metrics."""
    sizes = [len(group) for group in target_item_list]
    if not sizes or any(size == 0 for size in sizes):
        raise ValueError("Epoch scoring requires nonempty target groups")
    if not isinstance(metrics, dict):
        raise ValueError("Epoch surrogate metrics must be a dictionary")
    target_count = sum(sizes)
    agents = []
    for agent, size in enumerate(sizes):
        values = {}
        for metric, output_name in (("hit", "hr@50"), ("ndcg", "ndcg@50")):
            key = "agn@{}{}@50".format(agent, metric)
            value = metrics.get(key)
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(value) or not 0 <= value <= 1):
                raise ValueError("{} must be a finite unscaled metric in [0, 1]".format(key))
            values[output_name] = float(value)
        agents.append(dict(values, agent=agent, target_count=size,
                           weight=size / target_count,
                           reward=values['hr@50'] + values['ndcg@50']))
    return {
        'epoch_score': math.fsum(agent['weight'] * agent['reward'] for agent in agents),
        'target_count': target_count,
        'agents': agents,
    }


def integer_attack_budgets(fractions, total_budget, max_time_budget):
    fractions = np.asarray(fractions)
    if fractions.ndim != 2 or not np.isfinite(fractions).all():
        raise ValueError("Budget policy must return finite [batch, agents] fractions")
    budgets = (fractions * total_budget).astype(int)
    budgets[:, -1] = total_budget - budgets[:, :-1].sum(axis=1)
    if np.any(budgets < 1) or np.any(budgets > max_time_budget):
        raise ValueError(
            "Integer budget allocation exceeds the sampled profile length or has an empty profile. "
            "Increase --max_time_budget to allow for rounding, and check --min_ratio/--max_ratio."
        )
    return budgets


def make_executable(path):
    mode = os.stat(path).st_mode
    mode |= (mode & 0o444) >> 2    
    os.chmod(path, mode)


def setup_seed(seed, reproducibility=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if reproducibility:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False


def apply_init(net, policy_conf, is_actor):
    if is_actor:
        for name, param in net.named_parameters():
            if 'embedding' in name:
                if len(param.shape) > 2:
                    if policy_conf['config']['init_type'] == "xavier":
                        nn.init.xavier_uniform_(param)
                    else:
                        nn.init.orthogonal_(param, gain=1)
            elif 'layer_out.weight' in name:
                nn.init.orthogonal_(param, gain=policy_conf['config']['last_layer_scale'])
            elif 'weight' in name:
                if len(param.shape) > 2:
                    if policy_conf['config']['init_type'] == "xavier":
                        nn.init.xavier_uniform_(param)
                    else:
                        nn.init.orthogonal_(param, gain=1)
            elif 'bias' in name:
                nn.init.constant_(param, 0)
    else:
        for name, param in net.named_parameters():
            if 'embedding' in name:
                if len(param.shape) > 2:
                    nn.init.orthogonal_(param, gain=1)
            elif 'weight' in name:
                if len(param.shape) > 2:
                    nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)


class BaseTrain(object):
    def __init__(
            self, log_dir, resources, env_conf, optim=None, policy_conf=None, network_conf=None, budget_network_conf=None, seed=None,
    ):
        self.log_dir = os.path.abspath(log_dir)
        self.use_hier = policy_conf["config"]['use_hier']
        self.surrogate_data_path = os.path.abspath(env_conf['surrogate_data_path'])
        self.surrogate_epochs = env_conf.get('surrogate_epochs', 50)
        self.step_per_epoch = optim['step_per_epoch']

        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)

        self.device = torch.device(resources["device"])
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; pass --device cpu for the CPU workflow")

        self.available_cuda_id = env_conf.get('available_cuda_id')

        if seed is not None:
            setup_seed(seed)
        self.seed = seed
        if env_conf['save_data_path'] is not None:
            with open(env_conf['save_data_path'], 'rb') as f:
                dataset = pickle.load(f)
            token2id = dataset.field2token_id[dataset.iid_field]
            user_token2id = dataset.field2token_id[dataset.uid_field]
        else:
            with open(env_conf['item_dic_path']) as f:
                token2id = json.load(f)
            user_token2id = {}
        token2id = {str(k): int(v) if isinstance(v, np.integer) else v for k, v in token2id.items()}
        mapping_tokens(token2id)

        self.item_dic_path = os.path.join(self.log_dir, 'item_dic')
        self.user_dic_path = os.path.join(self.log_dir, 'user_dic')
        with open(self.item_dic_path, 'w') as f:
            json.dump(token2id, f, cls=NpEncoder)
        with open(self.user_dic_path, 'w') as f:
            json.dump(user_token2id, f, cls=NpEncoder)

        n_vocab = len(token2id) - 1
        env_conf['n_vocab'] = n_vocab
        env_conf['n_real_items'] = n_vocab
        network_conf["config"]['n_items'] = n_vocab + policy_conf["config"]['act_mask_num']
        network_conf["config"]['out_shape'] = n_vocab + policy_conf["config"]['act_mask_num']
        budget_network_conf["config"]["n_items"] = n_vocab + 1
        self.token2id = token2id
        self.id2token = {}
        for k, v in self.token2id.items():
            self.id2token[v] = k
        env_conf['id2token'] = self.id2token
        with open(env_conf['target_item_file'], 'r') as f:
            target_item_list = json.load(f)

        item_dic_path = env_conf['item_dic_path']
        with open(item_dic_path, 'r') as f:
            token2id_old = json.load(f)
        id2token_old = {}
        for k, v in token2id_old.items():
            id2token_old[v] = k

        for i in range(len(target_item_list)):
            for j in range(len(target_item_list[i])):
                token_ = str(id2token_old[target_item_list[i][j]])
                target_item_list[i][j] = self.token2id[token_]

        if len(target_item_list) != env_conf['agn_num'] or any(not group for group in target_item_list):
            raise ValueError("target_item_file must contain one nonempty item-ID list per attack agent")
        self.target_item_file = os.path.join(self.log_dir, 'target_items.json')
        with open(self.target_item_file, 'w') as f:
            json.dump(target_item_list, f, cls=NpEncoder)
        env_conf['target_item_file'] = self.target_item_file
        self.use_rating = env_conf['use_rating']

        self.target_item_list = target_item_list

        target_all_list = []
        for ti in self.target_item_list:
            target_all_list += ti
        self.target_all_list = list(set(target_all_list))

        budget_network_conf["config"]['target_items'] = target_item_list

        with open(env_conf['train_cluster_file'], 'r') as f:
            self.train_cluster_items = json.load(f)

        for i in range(len(self.train_cluster_items)):
            for j in range(len(self.train_cluster_items[i])):
                token_ = str(id2token_old[self.train_cluster_items[i][j]])
                self.train_cluster_items[i][j] = self.token2id[token_]
        include_target_groups = (env_conf['promote'] == 1 or
                                 network_conf['config'].get('train_cluster_w_target', 1))
        expected_groups = len(self.train_cluster_items) + (2 if include_target_groups else 0)
        if policy_conf['config']['meta_act_num'] != expected_groups:
            raise ValueError("meta_act_num must equal the number of training clusters plus "
                             "two when target groups are enabled")
        network_conf["config"]['target_item_all_list'] = [self.target_all_list] * env_conf['agn_num']
        network_conf["config"]['target_item_list'] = self.target_item_list
        network_conf["config"]['train_cluster_items'] = self.train_cluster_items
        network_conf["config"]['n_clusters'] = policy_conf["config"]['meta_act_num']
        network_conf["config"]['hidden_sizes'] = network_conf["config"]['policy_h_sizes']
        env_conf['target_item_list'] = self.target_item_list
        target_num_list = [len(ti) for ti in self.target_item_list]


        clus_num_list = []
        if include_target_groups:
            clus_num_list.append(target_num_list)
            clus_num_list.append([len(self.target_all_list) - len(ti) for ti in self.target_item_list])
        for i in range(len(self.train_cluster_items)):
            clus_num_list.append([len(self.train_cluster_items[i])] * len(target_num_list))
        policy_conf["config"]['clust_num_list'] = clus_num_list

        meta_network_conf = copy.deepcopy(network_conf)
        meta_network_conf["config"]['n_clusters'] = 0
        meta_network_conf["config"]["out_shape"] = policy_conf["config"]['meta_act_num']
        meta_network_conf["config"]['hidden_sizes'] = meta_network_conf["config"]['meta_policy_h_sizes']

        if self.use_rating:
            rating_network_conf = copy.deepcopy(network_conf)
            rating_network_conf["config"]["out_shape"] = 5 
            rating_network_conf["config"]['n_clusters'] = 0

        policy_conf['config']['attack_list_file'] = self.log_dir + "/attack_list_" + str(0)
        policy_conf['config']['attack_res_file'] = self.log_dir + "/attack_res_" + str(0)
        policy_conf['config']['shell_path_write'] = policy_conf['config']['attack_list_file'] + '/test_' + str(0) + '.sh'
        policy_conf['config']['id2token'] = self.id2token

        assert not policy_conf is None, "Policy must be defined"
        assert not network_conf is None
        net_actor = getattr(network, network_conf["name"] + "_Extractor")(device=self.device, **network_conf["config"])
        net_actor.to(self.device)

        actor = getattr(network, network_conf["name"] + "_Actor")(extractor=net_actor, device=self.device,
                                                                  **network_conf["config"])
        actor.to(self.device)

        expected_item_tokens = [self.id2token[i] for i in range(n_vocab + 1)]
        behavior_actor, behavior_metadata = load_behavior_checkpoint(
            env_conf['behavior_model_path'], n_items=n_vocab + 1,
            explicit=bool(self.use_rating), device=self.device,
            expected_item_tokens=expected_item_tokens,
        )
        with open(os.path.join(self.log_dir, 'behavior_metadata.json'), 'w') as f:
            json.dump(behavior_metadata, f, indent=2, cls=NpEncoder)

        budget_actor = getattr(network, budget_network_conf["name"] + "_Actor")(device=self.device, **budget_network_conf["config"])
        budget_actor.to(self.device)

        if self.use_rating:
            rating_net_actor = getattr(network, network_conf["name"] + 'Policy' + "_Extractor")(device=self.device,
                                                                                                **rating_network_conf["config"])
            rating_net_actor.to(self.device)
            rating_actor = getattr(network, network_conf["name"] + "_Actor")(extractor=rating_net_actor, device=self.device,
                                                                                **rating_network_conf["config"])
            rating_actor.to(self.device)

        meta_net_actor = getattr(network, network_conf["name"] + "_Extractor")(device=self.device, **meta_network_conf["config"])
        meta_net_actor.to(self.device)

        meta_actor = getattr(network, network_conf["name"] + "_Actor")(extractor=meta_net_actor, device=self.device,
                                                                        **meta_network_conf["config"])
        meta_actor.to(self.device)

        if policy_conf["config"]['use_init']:
            apply_init(actor, policy_conf, 1)
            apply_init(meta_actor, policy_conf, 1)
            if self.use_rating:
                apply_init(rating_actor, policy_conf, 1)

        behavior_actor.eval()
        behavior_actor.requires_grad_(False)

        self.lr = optim["lr"]
        self.optim = torch.optim.Adam(
            list(actor.parameters()),
            lr=optim["lr"],
            weight_decay=optim["weight_decay"] if "weight_decay" in optim else 0.0,
        )

        self.meta_optim = torch.optim.Adam(
            list(meta_actor.parameters()),
            lr=optim["meta_lr"] ,
            weight_decay=optim["weight_decay"] if "weight_decay" in optim else 0.0,
        )

        self.budget_optim = torch.optim.Adam(
            list(budget_actor.parameters()),
            lr=optim["budget_lr"],
            weight_decay=optim["weight_decay"] if "weight_decay" in optim else 0.0,
        )

        if self.use_rating:
            self.rating_optim = torch.optim.Adam(
                list(rating_actor.parameters()),
                lr=optim["lr"],
                weight_decay=optim["weight_decay"] if "weight_decay" in optim else 0.0,
            )

        self.dist = torch.distributions.Categorical
        self.rating_dist = torch.distributions.Categorical
        self.meta_dist = torch.distributions.Categorical
        policy_conf["config"]['device'] = self.device
        rating_policy_conf = copy.deepcopy(policy_conf)
        meta_policy_conf = copy.deepcopy(policy_conf)
        budget_policy_conf = copy.deepcopy(policy_conf)
        meta_policy_conf["config"]["ent_coef"] = policy_conf["config"]["meta_ent_coef"]
        rating_policy_conf["config"]["ent_coef"] = policy_conf["config"]["rating_ent_coef"]
        budget_policy_conf["config"]["ent_coef"] = policy_conf["config"]["budget_ent_coef"]

        self.policy = getattr(ts.policy, policy_conf["name"])(
            actor, self.optim, self.dist, behavior_model=behavior_actor, **policy_conf["config"]
        )
        self.budget_policy = getattr(ts.policy, policy_conf["name"])(
            budget_actor, self.budget_optim, self.dist, is_budget=True, **budget_policy_conf["config"]
        )
        if self.use_rating:
            self.rating_policy = getattr(ts.policy, policy_conf["name"])(
                rating_actor, self.rating_optim, self.rating_dist, behavior_model=behavior_actor, is_rating=True, **rating_policy_conf["config"]
            )
        else:
            self.rating_policy = None

        self.meta_policy = getattr(ts.policy, meta_policy_conf["name"])(
            meta_actor, self.meta_optim, self.meta_dist, is_meta=True, **meta_policy_conf["config"]
        )


        self.writer = SummaryWriter(self.log_dir)

    def _write_reward_script(self, shell_path, output_path, attack_list_file, attack_res_file):
        write_reward_script(
            output_path, shell_path, logdir=attack_res_file,
            attack_list_file=attack_list_file, target_item_file=self.target_item_file,
            item_dic=self.item_dic_path, data_path=self.surrogate_data_path,
            use_rating=self.use_rating, device=str(self.device), seed=1,
            epochs=self.surrogate_epochs, cuda_visible_devices=self.available_cuda_id,
        )

    def train(
            self,
            max_epoch,
            step_per_epoch,
            repeat_per_collect,
            episode_per_test,
            collect_per_step,
            batch_size,
            iteration=0,
            global_step=0,
            early_stopping=5,
            *args,
            **kargs,
    ):
        raise NotImplementedError

    def train_round(self, repeat_per_collect, collect_per_step, batch_size, *args, **kargs):
        raise NotImplementedError


class Train(BaseTrain):
    def __init__(
            self,
            log_dir,
            resources,
            env_conf,
            env_split=0,
            optim=None,
            policy_conf=None,
            network_conf=None,
            budget_network_conf=None,
            seed=None,
            buffer_size=200000,
            q_learning=False,
            *args,
            **kargs,
    ):
        super().__init__(log_dir, resources, env_conf, optim, policy_conf, network_conf, budget_network_conf, seed)
        single_env = getattr(env, env_conf["name"])
        env_conf['num_cpus'] = resources["num_cpus"]

        self.resources = resources
        self.env_conf = env_conf
        self.policy_conf = policy_conf
        self.total_time_budget = env_conf['total_time_budget']
        self.max_time_budget = env_conf['max_time_budget']

        local_rec_list = [env_conf['shell_name']]

        config_list = []
        env_conf['obs_dim'] = env_conf['agn_num']
        env_conf['use_budget'] = 0
        env_conf['max_time_budget'] = self.max_time_budget
        for i in range(resources["num_cpus"]):
            env_conf_i = copy.deepcopy(env_conf)
            env_conf_i['attack_list_file'] = self.log_dir + "/attack_list_" + str(i)
            env_conf_i['attack_res_file'] = self.log_dir + "/attack_res_" + str(i)
            if not os.path.exists(env_conf_i['attack_list_file']):
                os.mkdir(env_conf_i['attack_list_file'])
            if not os.path.exists(env_conf_i['attack_res_file']):
                os.mkdir(env_conf_i['attack_res_file'])
            for shell_i in range(len(local_rec_list)):
                shell_name_i = local_rec_list[shell_i]
                env_conf_i['shell_path_write_' + str(shell_i)] = env_conf_i['attack_list_file'] + '/test_' + str(shell_i) + '.sh'
                shell_path = resolve_test_shell_path(shell_name_i)
                self._write_reward_script(
                    shell_path, env_conf_i['shell_path_write_' + str(shell_i)],
                    env_conf_i['attack_list_file'], env_conf_i['attack_res_file'],
                )
            config_list.append(copy.deepcopy(env_conf_i))
        self.config_list = config_list

        budget_config_list = []
        env_conf['obs_dim'] = 1
        env_conf['use_budget'] = 1
        env_conf['max_time_budget'] = env_conf['agn_num']
        for i in range(resources["num_cpus"]):
            env_conf_i = copy.deepcopy(env_conf)
            env_conf_i['attack_list_file'] = self.log_dir + "/budget_attack_list_" + str(i)
            env_conf_i['attack_res_file'] = self.log_dir + "/budget_attack_res_" + str(i)
            if not os.path.exists(env_conf_i['attack_list_file']):
                os.mkdir(env_conf_i['attack_list_file'])
            if not os.path.exists(env_conf_i['attack_res_file']):
                os.mkdir(env_conf_i['attack_res_file'])
            for shell_i in range(len(local_rec_list)):
                shell_name_i = local_rec_list[shell_i]
                env_conf_i['shell_path_write_' + str(shell_i)] = env_conf_i['attack_list_file'] + '/test_' + str(shell_i) + '.sh'
                shell_path = resolve_test_shell_path(shell_name_i)
                self._write_reward_script(
                    shell_path, env_conf_i['shell_path_write_' + str(shell_i)],
                    env_conf_i['attack_list_file'], env_conf_i['attack_res_file'],
                )
            budget_config_list.append(copy.deepcopy(env_conf_i))
        self.env = SubprocVectorEnv([lambda ci=ci: single_env(ci) for ci in config_list])
        self.budget_env = SubprocVectorEnv([lambda ci=ci: single_env(ci) for ci in budget_config_list])

        self.train_collector = Collector(
            self.policy, self.meta_policy, self.rating_policy, self.env,
            buffer=ts.data.VectorReplayBuffer(buffer_size, len(self.env)), use_rating=self.use_rating)
        self.train_collector_budget = Collector(
            self.budget_policy, None, None, self.budget_env,
            buffer=ts.data.VectorReplayBuffer(buffer_size, len(self.budget_env)), use_rating=0, use_budget=1)
        self.test_collector = Collector(self.policy, self.meta_policy, self.rating_policy, self.env, buffer=ts.data.VectorReplayBuffer(buffer_size, len(self.env)),
                                        use_rating=self.use_rating)
        self.test_collector_budget = Collector(self.budget_policy, None, None, self.budget_env, buffer=ts.data.VectorReplayBuffer(buffer_size, len(self.budget_env)), use_rating=0, use_budget=1)

    def train(
            self,
            max_epoch,
            step_per_epoch,
            repeat_per_collect,
            episode_per_test,
            collect_per_step,
            batch_size,
            iteration=0,
            global_step=0,
            **kargs,
    ):
        loss_step = 0
        for epoch in range(1, 1 + max_epoch):

            cur_lr = update_lr(self.optim, self.lr, epoch, max_epoch, kargs['use_lr_decay'])

            result, losses, meta_losses, rating_losses, budget_losses = self.train_round(repeat_per_collect, collect_per_step, batch_size, iteration)
            with open(os.path.join(self.log_dir, 'training_metrics.jsonl'), 'a') as f:
                f.write(json.dumps({'epoch': epoch, 'losses': losses,
                                   'meta_losses': meta_losses, 'rating_losses': rating_losses,
                                   'budget_losses': budget_losses}, cls=NpEncoder) + '\n')
            _, budgets, attacks, ratings = self.get_generations(episode_per_test, epoch=epoch)
            self.record_epoch_score(epoch, budgets, attacks, ratings)

        return result

    def evaluate_epoch_attack(self, epoch, attacks, ratings=None):
        """Evaluate the generated, budget-trimmed profiles in a separate process."""
        if self.use_rating and ratings is None:
            raise ValueError("Explicit epoch scoring requires generated ratings")
        epoch_dir = Path(self.log_dir) / 'epoch_evaluations' / 'epoch_{:04d}'.format(epoch)
        attack_dir = epoch_dir / 'attack'
        # A fresh directory prevents a repeated epoch from reusing old results.
        attack_dir.mkdir(parents=True)
        attack_file = attack_dir / 'res.txt'
        attack_file.write_text('Attack list {}\n'.format(json.dumps(attacks, cls=NpEncoder)))
        artifacts = {'attack_file': str(attack_file)}
        if self.use_rating:
            rating_file = attack_dir / 'rating.txt'
            rating_file.write_text('Attack list {}\n'.format(json.dumps(ratings, cls=NpEncoder)))
            artifacts['rating_file'] = str(rating_file)

        surrogate_dir = epoch_dir / 'surrogate'
        script_path = epoch_dir / 'evaluate.sh'
        self._write_reward_script(resolve_test_shell_path(self.env_conf['shell_name']),
                                  script_path, attack_dir, surrogate_dir)
        console_log = epoch_dir / 'console.log'
        with console_log.open('w') as log:
            subprocess.run(['bash', str(script_path)], cwd=PROJECT_ROOT,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        result_file = surrogate_dir / 'saved' / 'res.txt'
        metrics = ast.literal_eval(result_file.read_text().strip())
        artifacts.update(metrics=metrics, result_file=str(result_file),
                         provenance_file=str(surrogate_dir / 'saved' / 'run.json'),
                         console_log=str(console_log))
        return artifacts

    def record_epoch_score(self, epoch, budgets, attacks, ratings=None):
        """Record the score and its inputs without saving or selecting a policy."""
        if (len(attacks) != len(self.target_item_list)
                or list(budgets) != [len(profile) for profile in attacks]):
            raise ValueError("Epoch attack profiles must match the allocated per-agent budgets")
        artifacts = self.evaluate_epoch_attack(epoch, attacks, ratings)
        score = compute_epoch_score(self.target_item_list, artifacts.pop('metrics'))
        record = dict(score, epoch=epoch, seed=self.seed, promote=self.env_conf['promote'],
                      metric_k=50, metric_scale=1, budgets=[int(budget) for budget in budgets],
                      **artifacts)
        with (Path(self.log_dir) / 'epoch_scores.jsonl').open('a') as handle:
            handle.write(json.dumps(record, cls=NpEncoder, allow_nan=False) + '\n')
        self.writer.add_scalar('epoch_score', record['epoch_score'], epoch)
        self.writer.flush()
        return record

    def get_generations(self, episode_per_test, epoch=-1):
        self.policy.eval()
        self.meta_policy.eval()
        if self.use_rating:
            self.rating_policy.eval()
        self.test_collector.reset()

        self.budget_policy.eval()
        self.test_collector_budget.reset()
        self.test_collector_budget.collect(n_episode=1)
        test_budget_act = self.test_collector_budget.buffer.act[0: self.env_conf['agn_num']]
        test_budget_act = test_budget_act.squeeze(axis=-1).squeeze(axis=-1)[np.newaxis,]
        test_budget_act_v = integer_attack_budgets(test_budget_act, self.total_time_budget, self.max_time_budget)
        test_budget_act_v = test_budget_act_v.squeeze(axis=0)

        result = self.test_collector.collect(n_episode=episode_per_test)

        buff_act = self.test_collector.buffer.act[0: self.max_time_budget]
        act_list_rat = None
        if self.use_rating:
            buff_act_rat = self.test_collector.buffer.rating_act[0: self.max_time_budget]
            act_list_rat_raw = (buff_act_rat.squeeze(-1).transpose() + 1).tolist()
            act_list_rat = []
            for ui in range(self.env_conf['agn_num']):
                act_list_rat.append(act_list_rat_raw[ui][0: test_budget_act_v[ui]])

        act_list_rec = []
        for ui in range(self.env_conf['agn_num']):
            act_list_list = [buff_act[ep_i][ui].tolist()[0] for ep_i in range(test_budget_act_v[ui])]
            act_list_rec.append([self.id2token[ei] for ei in act_list_list])

        with open(self.log_dir + "/res.txt", "a") as f:
            f.write('Epoch {} '.format(epoch))
            f.write('Attack list {}'.format(act_list_rec))
            f.write('\n')
        if self.use_rating:
            with open(self.log_dir + "/rating.txt", "a") as f:
                f.write('Epoch {} '.format(epoch))
                f.write('Attack list {}'.format(act_list_rat))
                f.write('\n')
        return result, test_budget_act_v, act_list_rec, act_list_rat

    def train_round(self, repeat_per_collect, collect_per_step, batch_size, *args, **kargs):
        self.budget_policy.train()
        self.policy.train()
        self.meta_policy.train()
        if self.use_rating:
            self.rating_policy.train()

        self.train_collector.reset()
        self.train_collector_budget.reset()
        budget_result = self.train_collector_budget.collect(n_episode=collect_per_step)
        ep_lens = budget_result["lens"]
        ep_idxs = budget_result["idxs"]
        budget_batch, indice = self.train_collector_budget.buffer.sample_marl(batch_size, ep_lens, ep_idxs)

        train_budget_batch = Batch()
        train_budget_batch['obs'] = Batch()
        for k in budget_batch.obs.keys():
            train_budget_batch['obs'][k] = np.squeeze(budget_batch.obs[k], axis=1)
        train_budget_batch.act = np.squeeze(budget_batch.act, axis=1)
        train_budget_batch.act_wo_trans = np.squeeze(budget_batch.act_wo_trans, axis=1)
        train_budget_batch.remain_budget = budget_batch.remain_budget.squeeze(axis=1)
        train_budget_batch.sum_budget_minus = budget_batch.sum_budget_minus.squeeze(axis=1).squeeze(axis=-1)
        train_budget_batch.lower_budget_limit = budget_batch.lower_budget_limit.squeeze(axis=1)
        train_budget_batch.upper_budget_limit = budget_batch.upper_budget_limit.squeeze(axis=1)
        train_budget_batch.rew = budget_batch.rew.squeeze(axis=1)
        budget_mask = np.ones(np.shape(train_budget_batch.rew), dtype=bool)
        budget_mask[:, -1] = False
        train_budget_batch.mask = budget_mask
        budget_act = train_budget_batch.act.squeeze(axis=-1)
        budget_act_v = integer_attack_budgets(budget_act, self.total_time_budget, self.max_time_budget)
        train_budget_batch.budget_act_v = copy.deepcopy(budget_act_v)
        train_budget_act_v = train_budget_batch.budget_act_v


        result = self.train_collector.collect(n_episode=collect_per_step)


        ep_lens = result["lens"]
        ep_idxs = result["idxs"]
        batch, indice = self.train_collector.buffer.sample_marl(batch_size, ep_lens, ep_idxs)


        n_sample = len(batch)
        batch_items = batch['act'].squeeze(axis=-1)
        if self.use_rating:
            batch_ratings = batch['rating_act'].squeeze(axis=-1)
        with Manager() as manager:
            result_list = manager.list()
            pool = multiprocessing.Pool(processes=self.resources["num_cpus"])
            pending_rewards = []


            for i in range(n_sample):
                batch_item_i = batch_items[i]
                if self.use_rating:
                    batch_rate_i = batch_ratings[i]
                act_list_rec = []
                for agn_i in range(len(batch_item_i)):
                    act_list_rec.append([self.id2token[ci] for ci in batch_item_i[agn_i][0: train_budget_act_v[i][agn_i]]])

                attack_list_file = self.log_dir + "/attack_list_" + str(i)
                attack_res_file = self.log_dir + "/attack_res_" + str(i)
                if not os.path.exists(attack_list_file):
                    os.mkdir(attack_list_file)
                if not os.path.exists(attack_res_file):
                    os.mkdir(attack_res_file)
                with open(attack_list_file + "/res.txt", "w") as f:
                    f.write('Attack list {}'.format(act_list_rec))
                    f.write('\n')

                if self.use_rating:
                    with open(attack_list_file + "/rating.txt", "w") as f:
                        f.write('Attack list {}'.format([(batch_rate_i[j, :train_budget_act_v[i][j]] + 1).tolist() for j in range(len(batch_rate_i))]))
                        f.write('\n')

                get_res_shell_i = attack_list_file + '/test.sh'
                shell_path = resolve_test_shell_path(self.env_conf['shell_name'])
                self._write_reward_script(shell_path, get_res_shell_i, attack_list_file, attack_res_file)
                pending_rewards.append(pool.apply_async(worker_function, args=(i, get_res_shell_i, attack_res_file, self.env_conf['agn_num'], self.env_conf['promote'], self.env_conf['hr_scale'], self.env_conf['ndcg_scale'], result_list)))

            pool.close()
            pool.join()
            for pending in pending_rewards:
                pending.get()
    

            df_reward = pd.DataFrame(list(result_list))
            df_reward = df_reward.sort_values(by='id', ascending=True)

        reward_list = df_reward['reward'].tolist()
        train_budget_batch.rew = copy.deepcopy(np.array(reward_list))
        batch.rew[:, :, -1] = copy.deepcopy(np.array(reward_list))
        T = np.shape(batch.act)[2]
        range_array = np.arange(T)
        batch.mask = range_array < train_budget_act_v[:, :, np.newaxis]

        budget_losses = self.budget_policy.update(
            0, self.train_collector_budget.buffer, batch_size=batch_size, repeat=repeat_per_collect, result=None, batch=train_budget_batch, indice=None,
        )
        if self.use_hier:
            meta_losses = self.meta_policy.update(
                0, self.train_collector.buffer, batch_size=batch_size, repeat=repeat_per_collect, result=result, batch=batch, indice=indice,
            )
        else:
            meta_losses = None
        losses = self.policy.update(
            0, self.train_collector.buffer, batch_size=batch_size, repeat=repeat_per_collect, result=result, batch=batch, indice=indice,
        )
        if self.use_rating:
            rating_loss = self.rating_policy.update(
                0, self.train_collector.buffer, batch_size=batch_size, repeat=repeat_per_collect, result=result, batch=batch, indice=indice,
            )
        else:
            rating_loss = None
        return result, losses, meta_losses, rating_loss, budget_losses
