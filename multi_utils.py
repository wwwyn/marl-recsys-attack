import argparse
import torch
desc = ""
parser = argparse.ArgumentParser(description=desc)

parser.add_argument("-max_epoch", "--max_epoch", default=100, help='max_epoch', type=int)
parser.add_argument("-step_per_epoch", "--step_per_epoch", default=100, help='step_per_epoch', type=int)
parser.add_argument("-repeat_per_collect", "--repeat_per_collect", default=15, help='repeat_per_collect', type=int)
parser.add_argument("-collect_per_step", "--collect_per_step", default=100, help='collect_per_step', type=int)
parser.add_argument("-episode_per_test", "--episode_per_test", default=1, help='episode_per_test', type=int)
parser.add_argument("-weight_decay", "--weight_decay", default=0, help='weight_decay', type=float)
parser.add_argument("-batch_size", "--batch_size", default=16, help='Batch size to use during training.', type=int)
parser.add_argument("-agn_lr", "--agn_lr", default=0.001, help='learning rate.', type=float)
parser.add_argument("-agn_meta_lr", "--agn_meta_lr", default=0.001, help='meta learning rate.', type=float)
parser.add_argument("-budget_lr", "--budget_lr", default=0.001, help='budget_lr.', type=float)
parser.add_argument('-use_lr_decay', '--use_lr_decay', default=0, help='true if temperature is fixed', type=int)


parser.add_argument("-num_cpus", "--num_cpus", default=5, help='num_cpus', type=int)
parser.add_argument("--available_cuda_id", default=None, help='available cuda id for sub shells', type=str)
parser.add_argument("--device", default="cuda", help="PyTorch device, e.g. cpu, cuda, or cuda:0")
parser.add_argument("--surrogate_epochs", default=50, type=int, help="WMF training epochs per reward evaluation")
parser.add_argument("--epsilon", default=0.2, type=float, help="PPO clipping threshold; explicitly wired to eps_clip")
parser.add_argument("--train_cluster_w_target", default=1, type=int, choices=(0, 1),
                    help="Include target/other-target groups in demotion; promotion always includes them")


parser.add_argument("-hidden_size", "--hidden_size", default=64, help='hidden_size', type=int)
parser.add_argument("-embedding_size", "--embedding_size", default=64, help='embedding_size', type=int)
parser.add_argument("-network_agn_name", "--network_agn_name", default=None, help='defaults to MultiAgn (implicit) or MultiAgnRating (explicit)', type=str)
parser.add_argument("-num_heads", "--num_heads", default=1, help='num of attention head', type=int)
parser.add_argument("-use_cluster_input", "--use_cluster_input", default=1, help='use_cluster_input', type=int)
parser.add_argument("-act_name", "--act_name", default='relu', help='activation function name', type=str)
parser.add_argument("-budget_embedding_size", "--budget_embedding_size", default=8, help='budget_embedding_size', type=int)
parser.add_argument("-use_tanh", "--use_tanh", default=1, help='use tanh', type=int)
parser.add_argument("-use_orthogonal_init", "--use_orthogonal_init", default=1, help='use_orthogonal_init', type=int)
parser.add_argument("-budget_network_agn_name", "--budget_network_agn_name", default="Budget_Beta", help='budget network agn name', type=str)
parser.add_argument("-min_ratio", "--min_ratio",  help='the minimum allowed attack budget ratio', type=float)
parser.add_argument("-max_ratio", "--max_ratio", help='the maximum allowed budget ratio', type=float)
parser.add_argument("-budget_dist_name", "--budget_dist_name", default='beta', help='torch distribution name for budget policy', type=str)
parser.add_argument("-policy_h_sizes", "--policy_h_sizes", default="[256, 256, 256]", help='policy_h_sizes', type=str)
parser.add_argument("-meta_policy_h_sizes", "--meta_policy_h_sizes", default="[64, 32, 16]", help='meta_policy_h_sizes', type=str)


parser.add_argument("-total_time_budget", "--total_time_budget", help='total attack budget', type=int)
parser.add_argument("-max_time_budget", "--max_time_budget", help='maximum allowed attack budget', type=int)
parser.add_argument("-seed", "--seed", default=1, help='seed', type=int)
parser.add_argument("-env_name", "--env_name", default="AttackEnvRet", help="environment class name", type=str)
parser.add_argument("-n_vocab", "--n_vocab", default=30000, help='n_vocab', type=int)
parser.add_argument("-agn_num", "--agn_num", default=10, help='agn_num', type=int)
parser.add_argument("-act_mask_num", "--act_mask_num", default=1, help="act_mask_num", type=int)
parser.add_argument("-save_data_path", "--save_data_path",  help="save data path", type=str)
parser.add_argument('--promote', type=int, default=-1, help='promote')
parser.add_argument('--shell_name', type=str,  help='local rec shell name to train surrogate rec with inject fake user profiles')
parser.add_argument('--use_rating', type=int, default=0, help='use_rating')
parser.add_argument('--surrogate_data_path', type=str,  help='surrogate_data_path')
parser.add_argument('--behavior_model_path', type=str,  help='behavior_model_path')
parser.add_argument('--hr_scale', type=float, default=1, help='hit ratio scale')
parser.add_argument('--ndcg_scale', type=float, default=1, help='hit ratio scale')

parser.add_argument("-policy_name", "--policy_name", default="PPOMarlPolicyNoC", help="policy name", type=str)
parser.add_argument("-action_num", "--action_num", default=1, help='', type=int)
parser.add_argument("-grad_norm", "--grad_norm", default=10.0, help='gradient norm', type=float)
parser.add_argument("-entropy_factor", "--entropy_factor", default=0.01, help='entropy_factor', type=float)
parser.add_argument("-meta_entropy_factor", "--meta_entropy_factor", default=0.01, help='meta_entropy_factor', type=float)
parser.add_argument("-rating_entropy_factor", "--rating_entropy_factor", default=0.01, help='rating_entropy_factor', type=float)
parser.add_argument("-budget_entropy_factor", "--budget_entropy_factor", default=0.01, help='budget_entropy_factor', type=float)
parser.add_argument("-use_hier", "--use_hier", default=1, help="use_hier", type=int)
parser.add_argument("-split_trunk", "--split_trunk", default=1, help='split_trunk', type=int)
parser.add_argument("-split_time", "--split_time", default=30, help='split_time', type=int)
parser.add_argument("-max_batchsize", "--max_batchsize", default=8, help='max batchsize', type=int)
parser.add_argument("-meta_act_num", "--meta_act_num", help='cluster number for items', type=int)
parser.add_argument("-use_init", "--use_init", default=1, help='use_init', type=int)
parser.add_argument("-behavior_w", "--behavior_w", default=0.01, help='behavior_w', type=float)
parser.add_argument("-behavior_rating_w", "--behavior_rating_w", default=0.01, help='behavior_rating_w', type=float)
parser.add_argument("-init_type", "--init_type", default="xavier", help="initialization type", type=str)
parser.add_argument("-last_layer_scale", "--last_layer_scale", default=0.001, help='last_layer_scale', type=float)
parser.add_argument("-norm_adv_before", "--norm_adv_before", default=1, help='norm_adv_before', type=int)
parser.add_argument("-test_repeat", "--test_repeat", default=0, help='test_repeat', type=int)

parser.add_argument("-buffer_size", "--buffer_size", default=30000, help='off policy buffer size ', type=int)
parser.add_argument("-log_name", "--log_name", help="log name", type=str)
parser.add_argument('--target_item_file', type=str, help='target item file')
parser.add_argument('--item_dic_path', type=str, help='item dic path')
parser.add_argument('--train_cluster_file', type=str, help='target item file')
def parse_args(argv=None):
    args = parser.parse_args(argv)
    required = ("total_time_budget", "max_time_budget", "meta_act_num", "min_ratio",
                "max_ratio", "log_name", "target_item_file", "item_dic_path",
                "train_cluster_file", "surrogate_data_path", "behavior_model_path")
    missing = ["--" + name for name in required if getattr(args, name) is None]
    if missing:
        parser.error("required experiment arguments: " + ", ".join(missing))
    for name in ("total_time_budget", "max_time_budget", "meta_act_num", "max_epoch",
                 "num_cpus", "agn_num", "batch_size", "collect_per_step",
                 "repeat_per_collect", "surrogate_epochs", "split_time"):
        if getattr(args, name) <= 0:
            parser.error("--%s must be positive" % name)
    if not 0 < args.min_ratio <= args.max_ratio <= 1:
        parser.error("budget ratios must satisfy 0 < min_ratio <= max_ratio <= 1")
    if not 0 < args.epsilon < 1:
        parser.error("--epsilon must be between 0 and 1")
    if not args.agn_num * args.min_ratio <= 1 <= args.agn_num * args.max_ratio:
        parser.error("budget ratios cannot allocate the total budget across --agn_num agents")
    if args.total_time_budget * args.min_ratio < 1:
        parser.error("total_time_budget * min_ratio must allocate at least one item per agent")
    if args.max_time_budget < args.total_time_budget * args.max_ratio:
        parser.error("max_time_budget must cover total_time_budget * max_ratio")
    if args.split_trunk and args.max_time_budget % args.split_time:
        parser.error("with --split_trunk 1, --max_time_budget must be divisible by --split_time; "
                     "choose a matching chunk length or use --split_trunk 0")
    if args.act_mask_num != 1:
        parser.error("this release reserves exactly one item ID (0) for padding; use --act_mask_num 1")
    if args.use_rating not in (0, 1) or args.promote not in (-1, 1):
        parser.error("--use_rating must be 0 or 1; --promote must be -1 or 1")
    expected_network = "MultiAgnRating" if args.use_rating else "MultiAgn"
    if args.network_agn_name is None:
        args.network_agn_name = expected_network
    elif args.network_agn_name != expected_network:
        parser.error("--network_agn_name must be %s for this feedback mode" % expected_network)
    if args.shell_name is None:
        args.shell_name = "explicit_wmf" if args.use_rating else "implicit_wmf"
    return args


def update_lr(optimizer, initial_lr, update, num_updates, use_linear_lr_decay):
    if use_linear_lr_decay:
        lr = initial_lr * (1.0 - (update / float(num_updates)))
    else:
        lr = initial_lr
    assert lr >= 0.0, 'lr is negative'

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr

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
