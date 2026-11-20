import argparse
import torch
from recbole.quick_start import run_recbole
import json
import os

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', '-m', type=str, default='BPR', help='name of models')
    parser.add_argument('--dataset', '-d', type=str, default='ml-100k', help='name of datasets')
    parser.add_argument('--config_files', type=str, default=None, help='config files')
    parser.add_argument('--train_split', type=int, default=None, help='train split')
    # parser.add_argument('--n_target_item', type=int, default=1, help='n target item')
    parser.add_argument("-save_data_path", "--save_data_path", help="save data path", type=str)
    parser.add_argument('--logdir', type=str, default=None, help='log_dir')
    parser.add_argument('--n_attack_user', type=int, default=10, help='n_attack_user')
    parser.add_argument('--target_item_file', type=str, default=None, help='target item file')
    parser.add_argument('--is_test', type=int, default=0, help='is_test')
    parser.add_argument('--use_best_test', type=int, default=0, help='use best test')
    parser.add_argument('--attack_list_file', type=str, default=None, help='attack_list_file')
    parser.add_argument('--saved', type=int, default=1, help='saved')
    parser.add_argument('--only_train', type=int, default=0, help='train the rec model on the standard rec dataset, without considering the target items')
    parser.add_argument('--rec_model_path', type=str, default=None, help='rec model path')
    parser.add_argument('--target_type', type=int, help='target item type')
    parser.add_argument('--use_valid_data', type=int, default=0, help='use valid data for retrain')
    parser.add_argument('--use_rating', type=int, default=0, help='use_rating')
    parser.add_argument('--rating_file', type=str, help='rating file name')
    parser.add_argument('--use_mx_rat', type=int, default=1, help='use maximum rating')
    parser.add_argument('--use_min_rat', type=int, default=0, help='use minimum rating for target items')
    #parser.add_argument('--mask_hist', type=int, default=0, help='mask history items')
    parser.add_argument('--res_index', type=int, default=-1, help='res_index')
    parser.add_argument('--detect_data_path', type=str, help='path to save data after fake user detection')
    parser.add_argument('--load_interfeat', type=int, default=-1, help='whether to load filtered user-item data')
    parser.add_argument('--detect_suffix', type=str, help='detect_suffix')
    parser.add_argument('--split_dataset_path', type=str, help='split_dataset_path')
    parser.add_argument('--num_epoches', type=int, default=None, help='override training epochs')
    parser.add_argument('--seed', type=int, default=None, help='override recommender random seed')
    args, _ = parser.parse_known_args()

    if args.detect_data_path is None and args.attack_list_file is not None:
        args.detect_data_path = args.attack_list_file

    config_dict = {
        # 'train_split': args.train_split
        # 'n_target_item': args.n_target_item,
        'n_attack_user': args.n_attack_user
    }
    if args.seed is not None:
        config_dict['seed'] = args.seed

    # torch.cuda.set_device(3)
    # exit()
    config_file_list = args.config_files.strip().split(' ') if args.config_files else None

    run_recbole(model=args.model, dataset=args.dataset, config_file_list=config_file_list,
                config_dict=config_dict, logdir=args.logdir, target_item_file=args.target_item_file,
                is_test=args.is_test, attack_list_file=args.attack_list_file, only_train=args.only_train,
                use_best_test=args.use_best_test, save_data_path=args.save_data_path, saved=args.saved,
                rec_model_path=args.rec_model_path, target_type=args.target_type, use_valid_data=args.use_valid_data,
                use_rating=args.use_rating, rating_file=args.rating_file,
                use_mx_rat=args.use_mx_rat, use_min_rat=args.use_min_rat,
                res_index=args.res_index, detect_data_path=args.detect_data_path,
                load_interfeat=args.load_interfeat, detect_suffix=args.detect_suffix,
                split_dataset_path=args.split_dataset_path, num_epoches=args.num_epoches
                )
