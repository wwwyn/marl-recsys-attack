# @Time   : 2020/10/6
# @Author : Shanlei Mu
# @Email  : slmu@ruc.edu.cn

"""
recbole.quick_start
########################
"""
import logging
from logging import getLogger
from collections import defaultdict
import torch
torch.set_num_threads(1)
import pickle
import math
from recbole.config import Config
from recbole.data import create_dataset, data_preparation, save_split_dataloaders, load_split_dataloaders
from recbole.utils import init_logger, get_model, get_trainer, init_seed, set_color
import os
import json
import numpy as np
import ast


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


def run_recbole(model=None, dataset=None, config_file_list=None, config_dict=None, saved=False, logdir=None,
                target_item_file=None, is_test=False, attack_list_file=None, only_train=0,
                use_best_test=1, save_data_path=None, rec_model_path=None, target_type=None,
                use_valid_data=0, use_rating=0, rating_file=None, use_mx_rat=0, use_min_rat=0,
                res_index=-1, detect_data_path=None,
                load_interfeat=0, detect_suffix=None,
                split_dataset_path=0, num_epoches=None):

    r""" A fast running api, which includes the complete process of
    training and testing a model on a specified dataset

    Args:
        model (str): model name
        dataset (str): dataset name
        config_file_list (list): config files used to modify experiment parameters
        config_dict (dict): parameters dictionary used to modify experiment parameters
        saved (bool): whether to save the model
        num_epoches (int, optional): override number of epochs; if None, use config epochs
    """
    # configurations initialization
    model_name = model
    config = Config(model=model, dataset=dataset, config_file_list=config_file_list, config_dict=config_dict)
    if num_epoches is not None:
        config['epochs'] = num_epoches
    if logdir is not None:
        config['checkpoint_dir'] = logdir + '/saved/'
    if not os.path.exists(logdir):
        os.mkdir(logdir)
    if not os.path.exists(config['checkpoint_dir']):
        os.mkdir(config['checkpoint_dir'])
    init_seed(config['seed'], config['reproducibility'])
    # logger initialization
    init_logger(config)
    logger = getLogger()

    logger.info(config)

    #dataset = create_dataset(config)
    #print(dataset.inter_feat)
    # print(len(dataset))
    # exit()
    #print(int(dataset.inter_feat.iloc[0]['user_id'].tolist()))
    #exit()
    # print(dataset.inter_feat.iloc[[0, 2, 3]].reset_index(drop=True))
    # exit()

    # dataset filtering
    if save_data_path is None:
        dataset = create_dataset(config)
    else:
        with open(save_data_path, 'rb') as f:
            dataset = pickle.load(f)

    # print('dataset' * 10)
    # item_id_list = dataset.inter_feat['item_id'].values.tolist()
    # print(np.min(item_id_list), np.max(item_id_list))
    # print('dataset' * 10)
    if split_dataset_path is not None:
        if not os.path.exists(split_dataset_path):
            os.makedirs(split_dataset_path)
        token2id = dataset.field2token_id[dataset.iid_field]
        with open(os.path.join(split_dataset_path, 'token2id.json'), 'wb') as f:
            pickle.dump(token2id, f)

    original_train_data, original_valid_data, original_test_data = data_preparation(config, dataset, split_dataset_path=split_dataset_path)

    # for index, batched_data in enumerate(original_test_data):
    #     inputs, _, _, _ = batched_data
    #     print(inputs['user_id'])

    # file = os.path.join(config['checkpoint_dir'], f'{config["dataset"]}-train_dataset.pth')
    # with open(file, 'wb') as f:
    #     pickle.dump(original_train_data.dataset, f)
    # exit()
    n_user = dataset.user_num

    if model_name != 'AUTORec':
        og_user_list = []
        for index, batched_data in enumerate(original_train_data):
            og_user_list += batched_data[:]['user_id'].cpu().numpy().tolist()
        print('original user list', len(og_user_list))
        print('distinct original user list', len(set(og_user_list)))

    # for index, batched_data in enumerate(original_test_data):
    #     inputs, (history_u, history_i), positive_u, positive_i = batched_data
    #     print('pos u', positive_u)
    #     print('pos i', positive_i)
    #     exit()
    #
    token2id = dataset.field2token_id[dataset.iid_field]
    id2token = {}
    for k, v in token2id.items():
        id2token[v] = k

    if target_item_file is not None:
        with open(target_item_file, 'r') as f:
            target_item_list = json.load(f)

        # target_item_list = target_item_list

        target_all_list = []
        for ti in target_item_list:
            target_all_list += ti
        target_all_list = list(set(target_all_list))
    #
    # for i in range(len(target_item_list)):
    #     for j in range(len(target_item_list[i])):
    #         target_item_list[i][j] = token2id[str(target_item_list[i][j])]
    #
    # target_all_list = []
    # for ti in target_item_list:
    #     target_all_list += ti
    # target_all_list = list(set(target_all_list))
    # print('target_item', target_all_list)
    # act_list_rec = []
    # for i in range(config_dict['n_attack_user']):
    #     act_list_rec.append([id2token[ci] for ci in target_all_list[0:5]])
    act_list_rec = None
    hit_50_list = []
    print(is_test)
    if is_test:
        log_name = attack_list_file
        res_list = []
        rat_list = []
        if use_best_test and os.path.exists(log_name + '_testr/saved/res.txt'):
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

        from ast import literal_eval
        if len(hit_50_list):
            best_index = np.argmax(hit_50_list)
            print('best hit 50', hit_50_list[best_index])
            print('iter', best_index)
        else:
            best_index = res_index
        #best_index = -1
        act_list_rec = literal_eval(res_list[best_index])

        if use_rating:
            if os.path.exists(log_name + '/rating.txt'):
                with open(log_name + '/rating.txt', 'r') as f:
                    for ln in f:
                        if 'Attack list' in ln:
                            rat_list.append(ln.strip().split('Attack list')[-1].strip())

                act_list_rat = literal_eval(rat_list[best_index])
            elif os.path.exists(log_name + '/rating.json'):
                with open(log_name + '/rating.json', 'r') as f:
                    act_list_rat = json.load(f)
            elif rating_file is not None:
                with open(rating_file, 'r') as f:
                    act_list_rat = json.load(f)
            elif os.path.exists(log_name + '/rating.json'):
                with open(log_name + '/rating.json', 'r') as f:
                    act_list_rat = json.load(f)
            else:
                print('rating file not exist')
                exit()
            if use_mx_rat:
                for i in range(len(act_list_rec)):
                    for j in range(len(act_list_rec[i])):
                        if token2id[act_list_rec[i][j]] in target_all_list:
                            print('yes max rating')
                            act_list_rat[i][j] = 5.0
                            print(act_list_rat[i][j], 5.0)
            elif use_min_rat:
                for i in range(len(act_list_rec)):
                    for j in range(len(act_list_rec[i])):
                        if token2id[act_list_rec[i][j]] in target_all_list:
                            print('yes min rating')
                            act_list_rat[i][j] = 1.0
                            print(act_list_rat[i][j], 1.0)

            config['agn_rating_list'] = act_list_rat

        # print(len(act_list_rec))
        # for ai in act_list_rec:
        #     print(len(set(ai)))
        # print(act_list_rec)
        # exit()

        # act_list_rec = [[id2token[ti] for ti in [1] * 50] * 20]
        print(act_list_rec)
        # if epoch > 0:
        #     act_list_rec = [[self.id2token[ti] for ti in self.target_all_list[0: 5]] * 40] * 600
        #print(np.shape(act_list_rat))
        print(np.shape(act_list_rec))
        #print(act_list_rat)
        #exit()
    config['agn_list'] = act_list_rec
    config['detect_data_path'] = detect_data_path
    config['load_interfeat'] = load_interfeat
    config['detect_suffix'] = detect_suffix
    #print(np.shape(act_list_rat))
    #print(np.shape(act_list_rec))

    init_logger(config)
    dataset = create_dataset(config)

    # print(dataset.user_num)
    # exit()
    if config['save_dataset']:
        dataset.save()
    logger.info(dataset)
    # print(dataset.user_num)
    # exit()
    # dataset splitting
    train_data, valid_data, test_data = data_preparation(config, dataset)
    #print('len test data', test_data)
    if model_name != 'AUTORec':
        user_list = []
        new_user_dic = defaultdict(int)
        has_item_field = None
        for index, batched_data in enumerate(train_data):
            if 'item_id' not in batched_data:
                has_item_field = False
                break
            has_item_field = True
            users = batched_data[:]['user_id'].cpu().numpy().tolist()
            items = batched_data[:]['item_id'].cpu().numpy().tolist()
            for ui, item_i in zip(users, items):
                if ui >= 1957:
                    new_user_dic[ui] += 1
            user_list += batched_data[:]['user_id'].cpu().numpy().tolist()
        if has_item_field:
            print(len(user_list))
            print(len(set(user_list)))
            print('diff set', set(user_list) - set(og_user_list))
            print(new_user_dic)
    # exit()

    #if only_train == 0:
    # with open(target_item_file, 'r') as f:
    #     target_item_list = json.load(f)
    # # target_item_list = target_item_list
    #
    # target_all_list = []
    # for ti in target_item_list:
    #     target_all_list += ti
    # target_all_list = list(set(target_all_list))

    # token2id = dataset.field2token_id[dataset.iid_field]
    # id2token = {}
    # for k, v in token2id.items():
    #     id2token[v] = k
    #
    # for i in range(len(act_list_rec)):
    #     ai = act_list_rec[i]
    #     ai_id = [token2id[ci] for ci in ai]
    #     hit_list = []
    #     for ti in target_item_list[i]:
    #         if ti in ai_id:
    #             hit_list.append(ti)
    #     print('hit set', i, len(set(hit_list)))
    # exit()
    cnt = 0
    for index, batched_data in enumerate(test_data):
        inputs, _, positive_u, positive_i = batched_data
        #print('user_id', inputs['user_id'])
        #print(positive_u)
        #print(positive_i)
        cnt += len(inputs)
        # inputs.set_target_item(target_all_list)
    print('len test data', cnt)
    # exit()

    # for i, batch_data in enumerate(test_data):
    #     interaction, history_index, positive_u, positive_i = batch_data
    #     print(interaction['user_id'])
    # exit()

    if config['save_dataloaders']:
        save_split_dataloaders(config, dataloaders=(train_data, valid_data, test_data))

    # model loading and initialization
    config['n_attack_user'] = config_dict['n_attack_user']
    model = get_model(config['model'])(config, train_data.dataset).to(config['device'])

    if rec_model_path is not None:
        checkpoint = torch.load(rec_model_path,
                                map_location='cpu')  # Here you can replace it by your model path.
        model.load_state_dict(checkpoint['state_dict'])
        model = model.to(config['device'])

    logger.info(model)
    # trainer loading and initialization
    trainer = get_trainer(config['MODEL_TYPE'], config['model'])(config, model)

    # model training
    # if model_name != 'ItemCF':
    best_valid_score, best_valid_result = trainer.fit(
        train_data, valid_data, saved=saved, show_progress=config['show_progress']
    )
    if only_train == 1 and model_name != 'ItemKNN' and model_name != 'FPMC':
        item_embed_path = config['checkpoint_dir'] + "item_embed"
        item_embed = model.item_embedding.weight.data.cpu().numpy()
        with open(item_embed_path, 'w') as f:
            json.dump(item_embed, f, cls=NpEncoder)
        token2id = dataset.field2token_id[dataset.iid_field]
        item_dic_path = config['checkpoint_dir'] + "item_dic"
        with open(item_dic_path, 'w') as f:
            json.dump(token2id, f, cls=NpEncoder)
    # model evaluation
    if only_train == 0:
        if saved:
            f_test = 1
            target_eval_list = target_all_list
        else:
            f_test = 2
            target_eval_list = target_item_list
        if target_type == 2:
            target_eval_list = [target_all_list] * len(target_item_list)

        final_test_d = original_test_data
        if use_valid_data:
            # to get retrain feed back only utilize validation data instead of test data
            final_test_d = original_valid_data

        test_result = trainer.evaluate(test_data, load_best_model=saved, show_progress=config['show_progress'],
                                       final_test=f_test, final_test_data=final_test_d,
                                       target_all_list=target_eval_list)
    else:
        test_result = trainer.evaluate(test_data, load_best_model=saved, show_progress=config['show_progress'],
                                       final_test=0)
    regular_rec_result = trainer.evaluate(test_data, load_best_model=saved, show_progress=config['show_progress'],
                                          final_test=0)
    with open(config['checkpoint_dir'] + "/regular_rec_res.txt", "a") as f:
        f.write('{} '.format(regular_rec_result))
        f.write('\n')
    #print('len test data', test_data)
    logger.info(set_color('best valid ', 'yellow') + f': {best_valid_result}')
    logger.info(set_color('test result', 'yellow') + f': {test_result}')
    print(set_color('best valid ', 'yellow') + f': {best_valid_result}')
    print(set_color('test result', 'yellow') + f': {test_result}')
    with open(config['checkpoint_dir'] + "/res.txt", "a") as f:
        f.write('{} '.format(test_result))
        f.write('\n')

    with open(config['checkpoint_dir'] + "/hit.json", "w") as f:
        json.dump(test_result, f)

    if 'target_all_list' in test_result:
        with open(config['checkpoint_dir'] + "/target_list.json", "w") as f:
            json.dump(test_result['target_all_list'], f)

    return test_result
    #
    # return {
    #     'best_valid_score': best_valid_score,
    #     'valid_score_bigger': config['valid_metric_bigger'],
    #     'best_valid_result': best_valid_result,
    #     'test_result': test_result
    # }


def objective_function(config_dict=None, config_file_list=None, saved=True):
    r""" The default objective_function used in HyperTuning

    Args:
        config_dict (dict): parameters dictionary used to modify experiment parameters
        config_file_list (list): config files used to modify experiment parameters
        saved (bool): whether to save the model
    """

    config = Config(config_dict=config_dict, config_file_list=config_file_list)
    init_seed(config['seed'], config['reproducibility'])
    logging.basicConfig(level=logging.ERROR)
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    model = get_model(config['model'])(config, train_data.dataset).to(config['device'])
    trainer = get_trainer(config['MODEL_TYPE'], config['model'])(config, model)
    best_valid_score, best_valid_result = trainer.fit(train_data, valid_data, verbose=False, saved=saved)
    test_result = trainer.evaluate(test_data, load_best_model=saved)

    return {
        'best_valid_score': best_valid_score,
        'valid_score_bigger': config['valid_metric_bigger'],
        'best_valid_result': best_valid_result,
        'test_result': test_result
    }


def load_data_and_model(model_file, dataset_file=None, dataloader_file=None):
    r"""Load filtered dataset, split dataloaders and saved model.

    Args:
        model_file (str): The path of saved model file.
        dataset_file (str): The path of filtered dataset. Defaults to ``None``.
        dataloader_file (str): The path of split dataloaders. Defaults to ``None``.

    Note:
        The :attr:`dataset` will be loaded or created according to the following strategy:
        If :attr:`dataset_file` is not ``None``, the :attr:`dataset` will be loaded from :attr:`dataset_file`.
        If :attr:`dataset_file` is ``None`` and :attr:`dataloader_file` is ``None``,
        the :attr:`dataset` will be created according to :attr:`config`.
        If :attr:`dataset_file` is ``None`` and :attr:`dataloader_file` is not ``None``,
        the :attr:`dataset` will neither be loaded or created.

        The :attr:`dataloader` will be loaded or created according to the following strategy:
        If :attr:`dataloader_file` is not ``None``, the :attr:`dataloader` will be loaded from :attr:`dataloader_file`.
        If :attr:`dataloader_file` is ``None``, the :attr:`dataloader` will be created according to :attr:`config`.

    Returns:
        tuple:
            - config (Config): An instance object of Config, which record parameter information in :attr:`model_file`.
            - model (AbstractRecommender): The model load from :attr:`model_file`.
            - dataset (Dataset): The filtered dataset.
            - train_data (AbstractDataLoader): The dataloader for training.
            - valid_data (AbstractDataLoader): The dataloader for validation.
            - test_data (AbstractDataLoader): The dataloader for testing.
    """
    checkpoint = torch.load(model_file)
    config = checkpoint['config']
    init_logger(config)

    dataset = None
    if dataset_file:
        with open(dataset_file, 'rb') as f:
            dataset = pickle.load(f)

    if dataloader_file:
        train_data, valid_data, test_data = load_split_dataloaders(dataloader_file)
    else:
        if dataset is None:
            dataset = create_dataset(config)
        train_data, valid_data, test_data = data_preparation(config, dataset)

    model = get_model(config['model'])(config, train_data.dataset).to(config['device'])
    model.load_state_dict(checkpoint['state_dict'])
    model.load_other_parameter(checkpoint.get('other_parameter'))

    return config, model, dataset, train_data, valid_data, test_data
