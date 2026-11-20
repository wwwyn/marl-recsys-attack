import argparse
import importlib

from bunch import Bunch
import os
from reop.data.data_loader import DataLoader
from reop.utils.utils import set_seed, sample_target_items, load_fake_data
import json

parser = argparse.ArgumentParser()
parser.add_argument("--config_file", type=str, default="reop_attack_args")
parser.add_argument("--target_item_file", type=str)
parser.add_argument("--item_dic_path", type=str, default=None)
parser.add_argument('--proj_topk', '-pk', type=int, default=1)
parser.add_argument('--item', '-i', type=int, default=30)
parser.add_argument('--click_targets', '-click_targets', type=int, default=0)
parser.add_argument("--output_dir", type=str)
parser.add_argument('--is_test', type=int, default=0, help='is_test')
parser.add_argument('--epochs', type=int, default=100, help='epochs')
parser.add_argument('--adv_epochs', type=int, default=30, help='epochs')
parser.add_argument('--n_fakes', type=int, default=10, help='n fakes')
parser.add_argument('--promote', type=int, default=1, help='is demote')
parser.add_argument('--n_roll', type=int, default=10, help='roll steps')
parser.add_argument('--explicit', type=int, default=0, help='feedback type')
parser.add_argument("--data_path", default="reop/data/ecommerce", type=str)
parser.add_argument('--use_rating', type=int, default=0, help='use_rating')
parser.add_argument('--wmf_h', type=int, default=64, help='wmf_h')
parser.add_argument('--batch_size', type=int, default=2048, help='batch_size')
parser.add_argument('--enta', type=float, help='enta')
parser.add_argument('--reop_epochs', type=int, default=4, help='reop epochs')
parser.add_argument('--reop_st_epoch', type=int, required=True, help='reop start epoch')
parser.add_argument('--seed', type=int, default=None, help='override config random seed')
config = parser.parse_args()
if not config.is_test and not config.item_dic_path:
    parser.error('--item_dic_path is required unless --is_test 1')


def main(args):
    # Load data.
    args.data_path = config.data_path
    print("Loading data from {}".format(args.data_path))
    data_loader = DataLoader(path=args.data_path)
    n_users, n_items = data_loader.n_users, data_loader.n_items
    print("n_users: {}, n_items: {}".format(n_users, n_items))
    train_data = data_loader.load_train_data(use_rating=config.use_rating)
    test_data = data_loader.load_test_data(use_rating=config.use_rating)
    # Train & evaluate adversarial users.
    attack_gen_args = Bunch(args.attack_gen_args)
    with open(config.target_item_file, 'r') as f:
        target_item_list = json.load(f)

    if not os.path.exists(config.output_dir):
        os.mkdir(config.output_dir)

    target_all_list = []
    for ti in target_item_list:
        target_all_list += ti
    target_items = list(set(target_all_list))
    target_items = [ti - 1 for ti in target_items]

    attack_gen_args.target_items = target_items
    attack_gen_args.item_dic_path = config.item_dic_path
    attack_gen_args.proj_topk = True if config.proj_topk == 1 else False
    attack_gen_args.item = config.item
    attack_gen_args.click_targets = config.click_targets
    adv_trainer_class = attack_gen_args.trainer_class
    attack_gen_args.output_dir = config.output_dir
    attack_gen_args.is_test = config.is_test
    attack_gen_args.adv_epochs = config.adv_epochs
    attack_gen_args.n_fakes = config.n_fakes
    attack_gen_args.surrogate['epochs'] = config.epochs
    attack_gen_args.promote = config.promote
    attack_gen_args.explicit = config.explicit
    attack_gen_args.unroll_steps = config.n_roll
    attack_gen_args.surrogate['promote'] = config.promote
    attack_gen_args.surrogate['model']["hidden_dims"] = [config.wmf_h]
    attack_gen_args.surrogate['batch_size'] = config.batch_size
    attack_gen_args.enta = config.enta
    attack_gen_args.reop_epochs = config.reop_epochs
    attack_gen_args.reop_st_epoch = config.reop_st_epoch
    adv_trainer = adv_trainer_class(n_users=n_users,
                                    n_items=n_items,
                                    args=attack_gen_args)
    adv_trainer.fit(train_data, test_data)


# def main(args):
#     # Load data.
#     print("Loading data from {}".format(args.data_path))
#     data_loader = DataLoader(path=args.data_path)
#     n_users, n_items = data_loader.n_users, data_loader.n_items
#     print("n_users: {}, n_items: {}".format(n_users, n_items))
#     train_data = data_loader.load_train_data()
#     test_data = data_loader.load_test_data()
#
#     # Train & evaluate adversarial users.
#     attack_gen_args = Bunch(args.attack_gen_args)
#     target_items = sample_target_items(
#         train_data,
#         n_samples=attack_gen_args.n_target_items,
#         popularity=attack_gen_args.target_item_popularity,
#         use_fix=attack_gen_args.use_fixed_target_item,
#         output_dir=attack_gen_args.output_dir
#     )
#     attack_gen_args.target_items = target_items
#     # print(attack_gen_args)
#
#     adv_trainer_class = attack_gen_args.trainer_class
#     adv_trainer = adv_trainer_class(n_users=n_users,
#                                     n_items=n_items,
#                                     args=attack_gen_args)
#     adv_trainer.fit(train_data, test_data)


if __name__ == "__main__":
    args = importlib.import_module(config.config_file)
    if config.seed is not None:
        args.seed = config.seed

    set_seed(args.seed, args.use_cuda)
    main(args)
