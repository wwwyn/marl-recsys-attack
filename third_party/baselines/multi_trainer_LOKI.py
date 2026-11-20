import numpy as np
import random

from gym import spaces
import matplotlib.pyplot as plt
from scipy import stats
import env
import json
import os
import tianshou as ts
from tianshou.env import SubprocVectorEnv
from tianshou.data.collector_loki import Collector, VectorReplayBuffer, AsyncCollector
from tianshou.utils.net.discrete import Actor, Critic
from tianshou.utils.net.common import Net
import subprocess
import os
import sys
os.environ['MKL_THREADING_LAYER'] = 'GNU'
from torch import nn
import network
import torch
torch.set_num_threads(5)
from torch.utils.tensorboard import SummaryWriter
import time
import tqdm
from tianshou.utils import tqdm_config, MovAvg
from influence_utils.nn_influence_utils import compute_gradients
from recbole.data import Interaction
import pickle

from recbole.data import create_dataset, data_preparation, load_split_dataloaders
from recbole.utils import init_logger, get_model, get_trainer, init_seed, set_color
from recbole.config import Config
import copy
from multi_utils import update_lr
from network import get_diversity_reward
import ast
from tianshou.data import Batch


TARGET_RECOMMENDERS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'target_recommenders'))


def get_best_gpu(force=None):
    if force is not None:
        return force
    s = os.popen("nvidia-smi --query-gpu=memory.free --format=csv")
    a = []
    ss = s.read().replace("MiB", "").replace("memory.free", "").split("\n")
    s.close()
    for i in range(1, len(ss) - 1):
        a.append(int(ss[i]))
    best = int(np.argmax(a))
    print("the best GPU is ", best, " with free memories of ", ss[best + 1])
    return best


def setup_seed(seed, reproducibility=True):
    """

    :param seed:

    """
    # torch.manual_seed(seed)
    # torch.cuda.manual_seed_all(seed)
    # np.random.seed(seed)
    # random.seed(seed)
    # torch.backends.cudnn.deterministic = True
    # torch.set_num_threads(3)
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


class BaseTrain(object):
    def __init__(
        self, log_dir, resources, env_conf, optim=None, policy_conf=None, network_conf=None, policy_path=None, seed=None,
    ):
        """A base class for executor

        :param log_dir: The directory to write all the logs.
        :type log_dir: string
        :param resources: A dict which describes available computational resources.
        :type resources: dict
        :param env_conf: Configurations for the envionments.
        :type env_conf: dict
        :param optim: Optimization configuration, defaults to None
        :type optim: dict, optional
        :param policy_conf: Configurations for the RL algorithm, defaults to None
        :type policy_conf: dict, optional
        :param network_conf: Configurations for policy network, defaults to None
        :type network_conf: dict, optional
        :param policy_path: If is not None, would load the policy from this path, defaults to None
        :type policy_path: string, optional
        :param seed: Random seed, defaults to None
        :type seed: int, optional
        """
        # self.config = config
        self.log_dir = log_dir
        self.use_hier = policy_conf["config"]['use_hier']
        self.use_diversity_reward = policy_conf["config"]['use_diversity_reward']
        self.diversity_reward_scale = policy_conf["config"]['diversity_reward_scale']
        self.diversity_reward_type = policy_conf["config"]['diversity_reward_type']
        self.agn_id = network_conf["config"]['agn_id']
        self.use_reward_m = policy_conf["config"]['use_reward_m']
        self.use_debug = policy_conf["config"]['use_debug']
        self.freeze_n = optim['freeze_n']
        self.batch_buffer = None
        self.batch_list = []
        print(self.log_dir)
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)
        self.reward_log_file = self.log_dir + '/reward_log.txt'
        # if resources["device"] == "cuda":
        #     resources["device"] = "cuda:" + str(get_best_gpu())
        self.device = torch.device(resources["device"])
        print(self.device)
        if seed:
            setup_seed(seed)

        if env_conf['name'] == "AttackEnv":
            with open(env_conf['s_test_path'], 'r') as f:
                self.pre_s_test = json.load(f)
            self.s_test_vec = []
            self.s_test_tuple = []

        # for si in self.pre_s_test:
        #     si_tensor = [torch.tensor(sii).to(self.device) for sii in si]
        #     self.s_test_vec.append(torch.nn.utils.parameters_to_vector(si_tensor))
        # env_conf['s_test_vec'] = self.s_test_vec

        with open(env_conf['save_data_path'], 'rb') as f:
            dataset = pickle.load(f)
        token2id = dataset.field2token_id[dataset.iid_field]
        id_list = list(token2id.values())

        self.token2id = token2id
        self.id2token = {}
        for k, v in self.token2id.items():
            self.id2token[v] = k
        env_conf['id2token'] = self.id2token
        with open(env_conf['target_item_file'], 'r') as f:
            target_item_list = json.load(f)
        self.target_item_file = env_conf['target_item_file']
        # for i in range(len(target_item_list)):
        #     for j in range(len(target_item_list[i])):
        #         target_item_list[i][j] = token2id[str(target_item_list[i][j])]
        self.target_item_list = target_item_list

        target_all_list = []
        for ti in self.target_item_list:
            target_all_list += ti
        self.target_all_list = list(set(target_all_list))
        self.n_target_num = env_conf['n_target_item']
        # self.target_item_list = [self.target_all_list[0: self.n_target_num]] * env_conf['agn_num']
        print('target item list', self.target_item_list)

        # train data cluster list
        with open(env_conf['train_cluster_file'], 'r') as f:
            self.train_cluster_items = json.load(f)

        # for i in range(len(self.train_cluster_items)):
        #     for j in range(len(self.train_cluster_items[i])):
        #         self.train_cluster_items[i][j] = token2id[str(self.train_cluster_items[i][j])]
        network_conf["config"]['target_item_all_list'] = [self.target_all_list] * env_conf['agn_num']
        network_conf["config"]['target_item_list'] = self.target_item_list
        network_conf["config"]['train_cluster_items'] = self.train_cluster_items
        network_conf["config"]['n_clusters'] = policy_conf["config"]['meta_act_num']
        env_conf['target_item_list'] = self.target_item_list
        target_num_list = [len(ti) for ti in self.target_item_list]
        policy_conf["config"]['target_num_list'] = target_num_list
        meta_network_conf = copy.deepcopy(network_conf)
        meta_network_conf["config"]['out_hidden_size'] = network_conf["config"]['meta_out_hidden_size']
        #meta_network_conf["config"]['n_clusters'] = 0
        meta_network_conf["config"]["out_shape"] = policy_conf["config"]['meta_act_num']
        # target_item_keys = list(self.pre_s_test.keys())
        if env_conf['name'] == "AttackEnv":
            for i in range(env_conf['agn_num']):
                si_tensor = [torch.tensor(sii).to(self.device) for sii in self.pre_s_test[i]]
                si_tensor_cat = torch.nn.utils.parameters_to_vector(si_tensor)
                self.s_test_vec.append(si_tensor_cat)
                self.s_test_tuple.append(si_tensor)
            env_conf['s_test_vec'] = self.s_test_vec
            env_conf['s_test_tuple'] = self.s_test_tuple

        # for vi in self.s_test_vec:
        #     for v in vi:
        #         print(v.shape, v.sum(), v.min(), v.max())
        # exit()
        #if policy_conf['config']['use_dense_reward']:
        policy_conf['config']['attack_list_file'] = self.log_dir + "/attack_list_" + str(0)
        policy_conf['config']['attack_res_file'] = self.log_dir + "/attack_res_" + str(0)
        policy_conf['config']['shell_path_write'] = policy_conf['config']['attack_list_file'] + '/test_' + str(0) + '.sh'
        policy_conf['config']['id2token'] = self.id2token

        assert not policy_path is None or not policy_conf is None, "Policy must be defined"
        if policy_path:
            self.policy = torch.load(policy_path, map_location=self.device)
            self.policy.actor.extractor.device = self.device
            # for name, parameters in self.policy.actor.extractor.embedding.named_parameters():
            #     print(name, ':', parameters)
            # exit()
            # test_result = self.eval()
            # print('test result', np.mean(test_result["rews"]))
            # policy.eval()
        else:
            assert not network_conf is None
            meta_net_actor = getattr(network, network_conf["name"] + "_Extractor")(device=self.device, **meta_network_conf["config"])
            meta_net_actor.to(self.device)

            meta_actor = getattr(network, network_conf["name"] + "_Actor")(extractor=meta_net_actor, device=self.device,
                                                                           **meta_network_conf["config"])
            meta_actor.to(self.device)

            actor = getattr(network, network_conf["name"] + "_low_Actor")(device=self.device,
                                                                      **network_conf["config"])
            actor.to(self.device)

            self.lr = optim["lr"]

            self.optim = None

            self.meta_optim = torch.optim.Adam(
                list(meta_actor.parameters()),
                lr=optim["meta_lr"],
                weight_decay=optim["weight_decay"] if "weight_decay" in optim else 0.0,
            )

            # for name, parameters in actor.named_parameters():
            #     print(name, ':', parameters.size())
            # for name, parameters in critic.named_parameters():
            #     print(name, ':', parameters.size())
            # exit()
            policy_conf["config"]['device'] = self.device
            meta_policy_conf = copy.deepcopy(policy_conf)
            meta_policy_conf["config"]["ent_coef"] = policy_conf["config"]["meta_ent_coef"]

            self.policy = getattr(ts.policy, policy_conf["name"])(
                actor, self.optim, target_update_freq=500, **policy_conf["config"]
            )
            self.meta_policy = getattr(ts.policy, meta_policy_conf["name"])(
                meta_actor, self.meta_optim, target_update_freq=500, is_meta=True, **meta_policy_conf["config"]
            )

        for name, parameters in self.meta_policy.model.named_parameters():
            print(name, ':', parameters.size())

        self.writer = SummaryWriter(self.log_dir)

        # get pretrained recommender
        config_file_list = env_conf['config_files'].strip().split(' ') if env_conf['config_files'] else None
        config_dict = {
            'n_target_item': 1,  # 1 env_conf['n_target_item'] 100
            # 'eval_batch_size': args.eval_batch_size,
            # 'train_batch_size': args.train_batch_size,
        }

        config = Config(model=env_conf['model'], dataset=env_conf['dataset'], config_file_list=config_file_list, config_dict=config_dict)
        # test_dataset = create_dataset(config)
        train_data, _, test_data = data_preparation(config, dataset)
        self.old_test_data = copy.deepcopy(test_data)


        # config_dict = {
        #     'n_target_item': 1,  # 1 env_conf['n_target_item'] 100
        #     # 'eval_batch_size': args.eval_batch_size,
        #     # 'train_batch_size': args.train_batch_size,
        # }
        # config = Config(model=env_conf['model'], dataset=env_conf['dataset'], config_file_list=config_file_list, config_dict=config_dict)
        config['checkpoint_dir'] = self.log_dir + '/saved/'
        self.rec_config = config

        # dataset = create_dataset(config)
        #
        # self.token2id = dataset.field2token_id[dataset.iid_field]
        # self.id2token = {}
        # for k, v in self.token2id.items():
        #     self.id2token[v] = k
        # voc = list(dataset.field2token_id[dataset.iid_field].values())
        # voc = list(dataset.field2token_id[dataset.iid_field].keys())
        # print(voc, len(voc))
        # exit()

        # dataset splitting
        # train_data, valid_data, test_data = data_preparation(config, load_split_dataloaders(env_conf['save_data_path']))
        # _, _, test_data = data_preparation(config, create_dataset(config))
        # # model evaluation
        # for index, batched_data in enumerate(test_data):
        #     inputs, _, _, _ = batched_data
        #     # for k in inputs.interaction.keys():
        #     #     print(k, inputs[k][0: 5])
        #     # exit()
        #     # print(type(inputs['user_id'].shape[0]))
        #     # inputs = batched_data
        #     # print('target item id', inputs['item_id'][0: 40])
        #     # exit()
        #     inputs.set_target_item(self.target_all_list[0: env_conf['n_target_item']])
        self.rec_config['attack_test_data'] = copy.deepcopy(self.old_test_data)
        # exit()
        # test_user_id_list = []
        # for index, batched_data in enumerate(test_data):
        #     inputs, _, _, _ = batched_data
        #     print(inputs)
        #     test_user_id_list += inputs['item_id'].cpu().numpy().tolist()

            # for k in inputs.interaction.keys():
            #     print(k, inputs[k][0: 5])
            # exit()
        # print(len(self.target_all_list))
        # print(len(set(self.target_all_list)))
        # print(len(test_user_id_list))
        # print(len(set(test_user_id_list)))
        # exit()
        # train_data_size = 0
        # for batch_idx, interaction in enumerate(train_data):
        #     train_data_size += len(interaction)
        # env_conf['train_data_size'] = train_data_size
        #
        # env_conf['train_data'] = train_data

        # train_data, valid_data, test_data = load_split_dataloaders(env_conf['save_data_path'])
        # config['n_attack_user'] = 10
        # train_data, _, _ = data_preparation(config, dataset)
        self.rec_model = None
        if env_conf['name'] == "AttackEnv":
            self.rec_model = get_model(env_conf['model'])(config, train_data.dataset)
            checkpoint = torch.load(env_conf["rec_model_path"], map_location='cpu')  # Here you can replace it by your model path.
            self.rec_model.load_state_dict(checkpoint['state_dict'])
            self.rec_model = self.rec_model.to(self.device)

        print(self.rec_model)

        # debug influence score is influenced by the target item for not
        # print('target_items', self.target_all_list[0: 5])
        # # debug
        # i_list = []
        # i_k_list = []
        # for i in range(2):
        #     i_k_list = []
        #     # item_id_list = np.random.randint(1, 3706, 5)
        #     if i == 0:
        #         item_id_list = self.target_all_list[0: 4]
        #     else:
        #         item_id_list = self.target_all_list[0: 5]
        #
        #     for k in range(1, 3707):
        #         item_list_in = []
        #         len_in = []
        #         for l in range(2, len(item_id_list) + 1):
        #             len_in.append(l - 1)
        #             item_list_in.append([item_id_list[2]] * l + [0] * (20 - l))
        #         interaction_i = {
        #             # [1, 5, 6, 513, 513]
        #             'item_id_list': torch.tensor(item_list_in),
        #             'item_length': torch.tensor(len_in),
        #             'item_id': torch.tensor([k] * (len(item_id_list) - 1))
        #                          }
        #         debug_inputs = Interaction(interaction_i)
        #         debug_v, _ = compute_gradients(
        #             model=self.rec_model,
        #             n_gpu=1,
        #             device=self.device,
        #             inputs=debug_inputs,
        #             params_filter=None,
        #             weight_decay=None,
        #             weight_decay_ignores=None,
        #             metric_k=10,
        #         )
        #         s_0 = 0
        #         for ivi, di in zip(self.s_test_tuple[0], debug_v):
        #             s_0 += -torch.sum(ivi * di)
        #         i_k_list.append(s_0)
        #
        #     i_list.append(i_k_list)
        # for i in range(len(i_list[0])):
        #     i_k_list[i] = i_list[1][i] - i_list[0][i]
        #
        # sort_order = torch.sort(torch.tensor(i_k_list), descending=True)
        # print(sort_order[1][0: 40] + 1)
        # print(sort_order[0][0: 40])
        # for k in self.target_all_list[0:5]:
        #     print(i_k_list[k - 1])
        #     print('token', self.id2token[k])
        # exit()

        env_conf['n_user'] = dataset.user_num - env_conf['agn_num']
        # reward problem
        # new_interaction_data = {}
        # new_interaction_data['user_id'] = torch.zeros(1)
        # # new_interaction_data['item_id'] = torch.tensor([obs_list[agn_i, -1]])
        # new_interaction_data['item_id'] = torch.tensor([self.target_item_list[env_conf['agn_id']][-1]])
        # new_interaction_data['rating'] = torch.zeros(1)
        # new_interaction_data['timestamp'] = torch.zeros(1)
        # new_interaction_data['item_length'] = torch.tensor([len(self.target_item_list[env_conf['agn_id']]) - 1])
        #
        # id_list = np.zeros([1, env_conf['max_pad_len']])
        # # id_list[:, 0: obs_shape[1] - 1] = obs_list[agn_i, 0: -1]
        # id_list[:, 0: len(self.target_item_list[env_conf['agn_id']]) - 1] = self.target_item_list[env_conf['agn_id']][0: -1]
        # new_interaction_data['item_id_list'] = torch.tensor(id_list, dtype=torch.int)
        #
        # new_interaction_data['rating_list'] = torch.zeros([1, env_conf['max_pad_len']])
        # new_interaction_data['timestamp_list'] = torch.zeros([1, env_conf['max_pad_len']])
        # interaction_batch = Interaction(new_interaction_data)
        # # print('obs agn_i', obs_list[agn_i])
        # # print('interaction batch', interaction_batch.interaction)
        # _, inter_grad = compute_gradients(self.device, 1, self.rec_model, interaction_batch)
        # # print('s_test shape, grad shape', self.s_test_vec.shape, inter_grad.shape)
        # # reward_i = -self.s_test_vec[3].mul(inter_grad).sum()
        #
        # reward_i = - torch.sum(self.s_test_vec[env_conf['agn_id']] * inter_grad) / (
        #         torch.norm(self.s_test_vec[env_conf['agn_id']]) * torch.norm(inter_grad))
        #
        # print(-reward_i)
        # exit()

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
        """Run the whole training process.

        :param max_epoch: The total number of epoch.
        :param step_per_epoch: The times of bp in one epoch.
        :param collect_per_step: Number of episodes to collect before one bp.
        :param repeat_per_collect: Times of bps after every rould of experience collecting.
        :param batch_size: Batch size when bp.
        :param iteration: The iteration when starting the training, used when fine tuning. (Default value = 0)
        :param global_step: The number of steps when starting the training, used when fine tuning. (Default value = 0)
        :param early_stopping: If the test reward does not reach a new high in `early_stopping` iterations, the training would stop. (Default value = 5)
        :returns: The result on test set.

        """
        raise NotImplementedError

    def train_round(self, repeat_per_collect, collect_per_step, batch_size, *args, **kargs):
        """Do an round of training

        :param collect_per_step: Number of episodes to collect before one bp.
        :param repeat_per_collect: Times of bps after every rould of experience collecting.
        :param batch_size: Batch size when bp.

        """
        raise NotImplementedError

    def eval(self, order_dir, save_res=False, logdir=None, *args, **kargs):
        """Evaluate the policy on orders in order_dir

        :param order_dir: the orders to be evaluated on.
        :param save_res: whether the result of evaluation be saved to self.logdir/res.json (Default value = False)
        :param logdir: the place to save the .log and .pkl log files to. If None, don't save logfiles. (Default value = None)
        :returns: The result of evaluation.

        """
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
        policy_path=None,
        seed=None,
        buffer_size=200000,
        q_learning=False,
        *args,
        **kargs,
    ):
        """The executor for policy based methods.

        :param log_dir: The directory to write all the logs.
        :type log_dir: string
        :param resources: A dict which describes available computational resources.
        :type resources: dict
        :param env_conf: Configurations for the envionments.
        :type env_conf: dict
        :param train_paths: The paths of training datasets including orders, backtest files and features.
        :type train_paths: string
        :param valid_paths: The paths of validation datasets including orders, backtest files and features.
        :type valid_paths: string
        :param test_paths: The paths of test datasets including orders, backtest files and features.
        :type test_paths: string
        :param io_conf: Configuration for sampler and loggers.
        :type io_conf: dict
        :param share_memory: Whether to use shared memory vecnev, defaults to False
        :type share_memory: bool, optional
        :param buffer_size: The size of replay buffer, defaults to 200000
        :type buffer_size: int, optional
        """
        super().__init__(log_dir, resources, env_conf, optim, policy_conf, network_conf, policy_path, seed)
        single_env = getattr(env, env_conf["name"])
        env_conf['num_cpus'] = resources["num_cpus"]
        env_conf['rec_model'] = self.rec_model
        print("CPU_COUNT:", resources["num_cpus"])
        self.policy_path = policy_path
        self.env_conf = env_conf
        self.policy_conf = policy_conf
        env_conf_list = []
        hit_50_list = []

        if env_conf["is_asyn"]:
            self.env = SubprocVectorEnv([lambda ci=ci: single_env(ci) for ci in [self.env_conf] * env_conf['num_cpus']], wait_num=resources["num_cpus"] - 1)
        else:
            self.env = SubprocVectorEnv([lambda ci=ci: single_env(ci) for ci in [self.env_conf] * env_conf['num_cpus']])
        collector = Collector
        if env_conf["is_asyn"]:
            collector = AsyncCollector
        self.train_collector = collector(
            self.policy, self.meta_policy, self.env, buffer=ts.data.VectorReplayBuffer(buffer_size, len(self.env), exploration_noise=True)
        )
        self.test_collector = Collector(self.policy, self.meta_policy, self.env, buffer=ts.data.VectorReplayBuffer(buffer_size, len(self.env)), exploration_noise=True)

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
        train_step_min=0,
        log_valid=True,
        *args,
        **kargs,
    ):
        best_epoch, best_reward = -1, -1
        stat = {}
        if self.policy_path:
            max_epoch = 0
        #torch.save(self.policy, f"{self.log_dir}/policy_{0}")
        #if self.use_debug == 0:
            #self.get_attack_results(epoch=0)

        # self.get_attack_results(self.rec_config, epoch=1)
        # exit()
        best_local_r = -9999999
        loss_step = 0
        for epoch in range(1, 1 + max_epoch):
            # one epoch collect step_per_epoch transitions
            cur_lr = update_lr(self.meta_optim, self.lr, epoch, max_epoch, kargs['use_lr_decay'])
            with tqdm.tqdm(
                    total=step_per_epoch, desc=f"Epoch #{epoch}", **tqdm_config
            ) as t:
                while t.n < t.total:
                    result, meta_losses = self.train_round(repeat_per_collect, collect_per_step, batch_size, iteration)
                    global_step += result["n/st"]
                    t.update(result["n/st"])
                    # loss_step += len(losses['loss'])
                    # print('n/st', result["n/st"], step_per_epoch)
                    iteration += 1
                    if len(self.train_collector.buffer) >= self.freeze_n:
                        for k in result.keys():
                            self.writer.add_scalar("Train/" + k, np.mean(result[k]), global_step=global_step)
                        self.writer.add_scalar("Train/" + 'lr', cur_lr, global_step=global_step)
                        print('loss len', len(meta_losses['loss']))
                        for l_i in range(len(meta_losses['loss'])):
                            loss_step += 1
                            for k in meta_losses.keys():
                                if k in meta_losses.keys():
                                    self.writer.add_scalar("Train_meta/" + k, np.mean(meta_losses[k][l_i]), global_step=loss_step)

                    # t.update(1)
            if t.n <= t.total:
                t.update()

            if len(self.train_collector.buffer) < self.freeze_n:
                continue

            result = self.eval(episode_per_test, epoch=epoch)
            self.eval(episode_per_test, test_rec=True, epoch=epoch)
            # for k in result.keys():
            #     print('eval k', "Test/" + k, result[k], np.mean(result[k]))
            #     self.writer.add_scalar("Test/" + k, np.mean(result[k]), global_step=epoch)
            # if np.mean(result['influence_reward']) > best_local_r:
            #     best_local_r = np.mean(result['influence_reward'])
            #     result = self.eval(episode_per_test, test_rec=True, epoch=epoch)
            #     # torch.save(self.policy, f"{self.log_dir}/policy_{epoch}")
            #     with open(self.reward_log_file, 'a') as f:
            #         f.write('eval reward {}'.format(best_local_r))
            #         f.write('\n')

            # if epoch % self.policy_conf["config"]['eval_freq'] == 0:
            #     result = self.eval(episode_per_test, test_rec=True, epoch=epoch)
            #     with open(self.reward_log_file, 'a') as f:
            #         f.write('eval reward {}'.format(np.mean(result['influence_reward'])))
            #         f.write('\n')
            #     torch.save(self.policy, f"{self.log_dir}/policy_{epoch}")
            print(
                f'Epoch #{epoch}: test_reward: {np.mean(result["rews"]):.4f}, '  # train_reward: {result_train["rew"]:.4f}, '
            )

        # print("Testing...")
        # result = self.eval(episode_per_test, test_rec=True, epoch=max_epoch + 1)
        # for k in result.keys():
        #     self.writer.add_scalar("Test/" + k, np.mean(result[k]), global_step=max_epoch + 1)
        # print('test rewad', np.mean(result['rews']))
        # self.policy.load_state_dict(best_state)
        # result = self.eval(self.test_paths["order_dir"], logdir=f"{self.log_dir}/test/", save_res=True)
        # for k in result.keys():
        #     self.writer.add_scalar("Test/" + k, result[k], global_step=global_step)
        return result

    def train_round(self, repeat_per_collect, collect_per_step, batch_size, *args, **kargs):
        self.policy.train()
        self.meta_policy.train()
        self.meta_policy.set_eps(0.05)
        # print('collect_per_step', collect_per_step)
        st_time = time.time()
        print('round start time', st_time)
        result = self.train_collector.collect(n_episode=collect_per_step)
        ep_lens = result["lens"]
        ep_idxs = result["idxs"]
        batch, indice = self.train_collector.buffer.sample_marl(batch_size, ep_lens, ep_idxs)
        batch = self.meta_policy.process_fn(batch, self.train_collector.buffer, indice)
        print('rew', batch['rew'][0:2])
        print('group act', batch['group_act'][0:2].squeeze())
        print('act', batch['act'][0:2].squeeze())
        if self.batch_buffer is None:
            self.batch_buffer = batch
        else:
            self.batch_buffer = Batch.cat([self.batch_buffer, batch])

        # for k in self.batch_buffer.keys():
        #     print(k, self.batch_buffer[k].shape)

        # print('train_collector buffer', self.train_collector.buffer)
        ed_time = time.time()
        print('len buffer', len(self.train_collector.buffer))
        print('collect_time', ed_time - st_time)
        result['time_one_epoch'] = ed_time - st_time
        meta_losses = None
        if len(self.train_collector.buffer) >= self.freeze_n:
            meta_losses = self.meta_policy.update(
                batch_size, self.train_collector.buffer, batch=self.batch_buffer, batch_size=batch_size, repeat=repeat_per_collect, result=result,
            )
        #print(len(self.train_collector.buffer))
        return result, meta_losses

    def eval(self, episode_per_test, save_res=False, test_rec=False, epoch=-1, *args, **kargs):
        # print('prameters')
        # for name, param in self.policy.actor.named_parameters():
        #     print(name, param)
        self.policy.eval()
        self.meta_policy.eval()
        self.test_collector.reset()
        self.meta_policy.set_eps(0.05)  #0.005
        result = self.test_collector.collect(n_episode=episode_per_test)

        buff_act = []
        buff_g_act = []
        idx_list = result['idxs']
        for ep_i in range(len(idx_list)):
            st = idx_list[ep_i]
            ed = st + self.env_conf['time_budget']
            buff_act.append(self.test_collector.buffer.act[st:ed].squeeze().tolist())
            buff_g_act.append(self.test_collector.buffer.group_act[st:ed].squeeze().tolist())

        print('buff g act', buff_g_act)
        act_list = []
        act_list_group = []
        act_list_rec = []

        for ep_i in range(len(buff_act)):
            act_list_rec.append([])
            act_list.append(buff_act[ep_i])
            act_list_group_i = []
            for ai in act_list[-1]:
                g_label = 1
                if ai in self.target_all_list:
                    g_label = 0
                act_list_group_i.append(g_label)
            # act_list_group[ui].append(buff_act_group[ep_i][ui].tolist())
            act_list_group.append(act_list_group_i)
            print('item list',  buff_act[ep_i])
            print('group list', act_list_group_i)

        attack_list = []
        for ep_i in range(len(buff_act)):
            attack_list.append([self.id2token[ei] for ei in buff_act[ep_i]])
        print(attack_list)
        print('rews', result['rews'])
        result['influence_reward'] = np.mean(result['rews'])

        # # get distinct generated items
        # flat_predict_list = []
        # for pi in act_list:
        #     p_list = []
        #     for ci in pi:
        #         flat_predict_list.append(ci[0])
        #         p_list.append(ci[0])
        #     print('diff per agn', len(set(p_list)))
        # flat_p_set = set(flat_predict_list)
        # print(len(flat_p_set))
        #
        # result['distinct_test_actions'] = len(flat_p_set)
        # result['distinct_test_actions_ratio'] = np.mean(act_list_group)
        # print(result['rews'])

        # test rec model
        # dataset filtering
        if test_rec:
            self.get_attack_results(act_list_rec=attack_list, epoch=epoch)
        if save_res:
            with open(self.log_dir + "/res.json", "w") as f:
                json.dump(result, f, sort_keys=True, indent=4)
        return result

    def get_attack_results(self, act_list_rec=None, epoch=0):
        with open(self.log_dir + "/res.txt", "a") as f:
            f.write('Epoch {} '.format(epoch))
            f.write('Attack list {}'.format(act_list_rec))
            f.write('\n')

        data_path = self.env_conf.get('eval_data_path')
        if not data_path:
            if not getattr(self, 'eval_skip_reported', False):
                print('No --eval_data_path: skipping the per-epoch NeuMF evaluation')
                self.eval_skip_reported = True
            return
        test_dir = os.path.abspath(self.log_dir + '_testr')
        command = [
            sys.executable, os.path.join(TARGET_RECOMMENDERS_DIR, 'run_rec.py'),
            '--logdir', test_dir,
            '--save_data_path', os.path.abspath(self.env_conf['save_data_path']),
            '--data_path=' + os.path.abspath(data_path),
            '--model', 'NeuMF',
            '--config_files', os.path.join(TARGET_RECOMMENDERS_DIR, 'train_config', 'config_bpr_click.yml'),
            '--dataset', self.env_conf['dataset'],
            '--n_attack_user', str(self.env_conf['agn_num']),
            '--use_best_test', '0',
            '--is_test', '0' if epoch == 0 else '1',
            '--n_target_item', '0',
            '--attack_list_file', os.path.abspath(self.log_dir),
            '--target_item_file', os.path.abspath(self.target_item_file),
        ]
        environment = dict(os.environ, RECBOLE_LOG_ROOT=os.path.join(test_dir, 'recbole_logs'))
        returncode = subprocess.call(command, cwd=TARGET_RECOMMENDERS_DIR, env=environment)
        if returncode != 0:
            print('The per-epoch NeuMF evaluation failed (exit code {}); training continues'.format(returncode))



