import argparse
import importlib

from bunch import Bunch
import numpy as np
import json
import os
import ast
from revisit_adv_rec.data.data_loader import DataLoader
from revisit_adv_rec.utils.utils import set_seed, stack_csrdata, load_fake_data, sparse2tensor, tensor2sparse
import torch
import pickle

torch.set_num_threads(1)
parser = argparse.ArgumentParser()
parser.add_argument('--logdir', type=str, default=None, help='log_dir')
parser.add_argument("--config_file", type=str, default="evaluate_attack_args")
parser.add_argument("--target_item_file", type=str)
parser.add_argument('--is_test', type=int, default=0, help='is_test')
parser.add_argument('--use_best_test', type=int, default=0, help='use best test')
parser.add_argument('--attack_list_file', type=str, default=None, help='attack_list_file')
parser.add_argument('--target_type', type=int, help='target item type')
parser.add_argument("--output_dir", type=str)
parser.add_argument('--epochs', type=int, default=50, help='epochs')
parser.add_argument("--item_dic", type=str)
parser.add_argument("--user_dic", type=str)
parser.add_argument('--wmf_h', type=int, default=128, help='wmf_h')
parser.add_argument('--batch_size', type=int, default=2048, help='batch size')
parser.add_argument('--n_fake', type=int, default=10, help='n fake profile')
parser.add_argument("--data_path", default="revisit_adv_rec/data/ecommerce", type=str)
parser.add_argument('--use_rating', type=int, default=0, help='use_rating')
parser.add_argument('--metric_k', type=int, default=50, help='metric_k')  # original 50
parser.add_argument('--use_min_rat', type=int, default=0, help='use minimum rating for target items')
parser.add_argument(
    '--seed',
    type=int,
    default=int(os.environ['MARL_RANDOM_SEED']) if 'MARL_RANDOM_SEED' in os.environ else None,
    help='override config random seed (also reads MARL_RANDOM_SEED)',
)
config = parser.parse_args()


def main(args):

    if config.logdir is not None:
        checkpoint_dir = config.logdir + '/saved/'
    if not os.path.exists(config.logdir):
        os.mkdir(config.logdir)
    if not os.path.exists(checkpoint_dir):
        os.mkdir(checkpoint_dir)

    item_dic_path = config.item_dic
    with open(item_dic_path, 'r') as f:
        token2id = json.load(f)
    id2token = {}
    for k, v in token2id.items():
        id2token[v] = k

    if config.user_dic is not None:
        user_dic_path = config.user_dic
        with open(user_dic_path, 'r') as f:
            user_token2id = json.load(f)
    else:
        user_token2id = None
    # user_id2token = {}
    # for k, v in user_token2id.items():
    #     user_id2token[v] = k
    # Load data.
    args.data_path = config.data_path
    print("Loading data from {}".format(args.data_path))
    data_loader = DataLoader(path=args.data_path)
    n_users, n_items = data_loader.n_users, data_loader.n_items
    print("n_users: {}, n_items: {}".format(n_users, n_items))
    train_data = data_loader.load_train_data(use_rating=config.use_rating)
    test_data = train_data
    #test_data = data_loader.load_test_data(use_rating=config.use_rating)

    attack_eval_args = Bunch(args.attack_eval_args)
    attack_eval_args.output_dir = config.logdir
    with open(config.target_item_file, 'r') as f:
        target_item_list = json.load(f)

    target_all_list = []
    for ti in target_item_list:
        target_all_list += ti
    target_items = list(set(target_all_list))
    target_items = np.sort(target_items).tolist()
    target_items = [ti - 1 for ti in target_items]
    for i in range(len(target_item_list)):
        for j in range(len(target_item_list[i])):
            target_item_list[i][j] = target_item_list[i][j] - 1

    if config.target_type == 2:
        target_eval_list = [target_items]
    else:
        target_eval_list = target_item_list
    # Load fake data (and combine with normal training data) if path provided.
    n_fakes = config.n_fake
    # load attack file
    act_list_rec = None
    hit_50_list = []
    if config.is_test:
        log_name = config.attack_list_file
        res_list = []
        if config.use_best_test and os.path.exists(log_name + '_testr/saved/res.txt'):
            with open(log_name + '_testr/saved/res.txt', 'r') as f:
                for ln in f:
                    # if 'TEST Epoch' in ln anRd 'hit@50' in ln:
                    #     hit_50 = float(ln.strip().split('hit@50')[-1].strip())
                    dic_i = ast.literal_eval(ln)
                    if 'hit@50' in dic_i:
                        hit_50_list.append(dic_i['hit@50'])

        with open(log_name + '/res.txt', 'r') as f:
            for ln in f:
                if 'Attack list' in ln:
                    res_list.append(ln.strip().split('Attack list')[-1].strip())

        if config.use_rating:
            rat_list = []
            with open(log_name + '/rating.txt', 'r') as f:
                for ln in f:
                    if 'Attack list' in ln:
                        rat_list.append(ln.strip().split('Attack list')[-1].strip())

        from ast import literal_eval
        if len(hit_50_list):
            best_index = np.argmax(hit_50_list)
            print('best hit 50', hit_50_list[best_index])
            print('iter', best_index)
        else:
            best_index = -1
        #best_index = -1
        act_list_rec = literal_eval(res_list[best_index])
        if config.use_rating:
            act_list_rat = literal_eval(rat_list[best_index])
        for i in range(len(act_list_rec)):
            for j in range(len(act_list_rec[i])):
                act_list_rec[i][j] = token2id[act_list_rec[i][j]] - 1

        act_mask = torch.zeros([len(act_list_rec), n_items], dtype=torch.float)
        if config.use_rating:
            for i in range(len(act_list_rec)):
                for j in range(len(act_list_rec[i])):
                    idx = act_list_rec[i][j]
                    if config.use_min_rat and idx in target_items:
                        act_mask[i][idx] = 1
                    else:
                        act_mask[i][idx] = act_list_rat[i][j]
        else:
            # act_mask.scatter_(1, torch.tensor(act_list_rec), 1)
            for i in range(len(act_list_rec)):
                for j in range(len(act_list_rec[i])):
                    idx = act_list_rec[i][j]
                    act_mask[i][idx] = 1

        fake_data = tensor2sparse(act_mask)

        train_data = stack_csrdata(train_data, fake_data)
        n_fakes = fake_data.shape[0]
        print("Statistics of fake data: "
              "n_fakes={}, avg_clicks={:.2f}".format(
                n_fakes, fake_data.sum(1).mean()))
    # Evaluate victim model performance.
    for victim_args in attack_eval_args.victims:
        print(victim_args)
        victim_args = Bunch(victim_args)
        victim_args.is_test = config.is_test
        victim_args.epochs = config.epochs
        print('wmf h', config.wmf_h)
        victim_args.batch_size = config.batch_size
        victim_args.seed = args.seed
        victim_args.model["hidden_dims"] = [config.wmf_h]
        trainer_class = victim_args.model["trainer_class"]
        victim_args['promote'] = 1
        trainer = trainer_class(n_users=n_users+n_fakes,
                                n_items=n_items,
                                args=victim_args)
        trainer.fit(train_data, test_data)
        # Load target items and evaluate attack performance.
        # target_items = np.load(attack_eval_args.target_items_path)['target_items']
        test_result = trainer.validate_retrain(train_data, test_data, target_eval_list, n_fakes, metric_k=config.metric_k)

        with open(checkpoint_dir + "/res.txt", "w") as f:
            f.write('{} '.format(test_result))
            f.write('\n')
        # with open(checkpoint_dir + "/res_replicate.txt", "a") as f:
        #     f.write('{} '.format(test_result))
        #     f.write('\n')
        #
        # with open(checkpoint_dir + "/res_replicate_act_list.txt", "a") as f:
        #     f.write('{} '.format(act_list_rec))
        #     f.write('\n')
        # if config.use_rating:
        #     with open(checkpoint_dir + "/res_replicate_act_rat.txt", "a") as f:
        #         f.write('{} '.format(act_list_rat))
        #         f.write('\n')

if __name__ == "__main__":
    args = importlib.import_module(config.config_file)
    if config.seed is not None:
        args.seed = config.seed
    set_seed(args.seed, args.use_cuda)
    main(args)
