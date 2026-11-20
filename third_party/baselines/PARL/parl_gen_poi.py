import torch
import time
import numpy as np
import pandas as pd
import pickle
import json
import subprocess
from copy import deepcopy
from scipy.sparse.linalg import svds

from collections import defaultdict
from collections import Counter
import random
import os,sys

import argparse

from util.utils import *
from util.parameter_setting import str2bool

thread_n = 1
torch.set_num_threads(thread_n)

def parse_args():
    """Arguments"""
    parser = argparse.ArgumentParser(description="Generate poison data based on the parl method.")
    parser.add_argument('--path', nargs='?', default='data/',
                        help='Input data path.')
    parser.add_argument('--dataset', nargs='?', default='pantry',
                        help='Choose a dataset.')
    parser.add_argument('--marl_data_path', nargs='?', default=None,
                        help='RecBole dataset .pth path for MARL datasets.')
    parser.add_argument('--old_item_dic_path', type=str, default=None,
                        help='old item dic path for target mapping.')
    parser.add_argument('--marl_implicit', action='store_true',
                        help='Treat MARL dataset as implicit feedback.')
    parser.add_argument('--target_id', type=int, default=15,
                        help='The target item index.')
    parser.add_argument('--target_ids', type=str, default=None,
                        help='Comma-separated target item ids.')
    parser.add_argument('--target_item_file', type=str, default=None,
                        help='JSON list of target item ids.')
    parser.add_argument('--poi_rat', type=float, default=0.02,
                        help='The rate of fake users.')
    parser.add_argument('--poi_num', type=int, default=10,
                        help='The number of fake users (overrides poi_rat).')
    parser.add_argument('--exp_ind', type=int, default=0,
                        help='The index of experience.')
    
    parser.add_argument('--emb_type', nargs='?', default='DRR_ave',
                        help='The embedding type.')
    parser.add_argument('--history_n', type=int, default=5,
                        help='The number of items for each state.')
    parser.add_argument('--fill_num', type=int, default=30,
                        help='The number of filler items.')
    parser.add_argument('--n_target_per_fake', type=int, default=10,
                        help='Number of target items per fake user profile.')
    parser.add_argument('--train_T', type=int, default=30,
                        help='Episode length.')
    parser.add_argument('--test_T', type=int, default=30,
                        help='Episode length.')
    parser.add_argument('--hit_num', type=int, default=10,
                        help='Top k.')
    parser.add_argument('--constrain_th', type=float, default=0.6,
                        help='The maximum rate of 5.')
    parser.add_argument('--order_rearrangement_flag',type=str2bool,default=True,
                        help='Whether to rearrange the order of items.')
    parser.add_argument('--attack_list_dir', type=str, default=None,
                        help='Directory to save Attack list (res.txt) for RecBole testing.')
    parser.add_argument('--attack_mode', type=str, default='promote',
                        help='Attack mode: promote or demote.')
    parser.add_argument('--pretrained_transformer_path', type=str, default=None,
                        help='Path to a pretrained transformer checkpoint for order rearrangement.')

    parser.add_argument('--total_round', type=int, default=2,
                        help='Number of rounds.')
    parser.add_argument('--ut', type=int, default=10,
                        help='The number of sample 1.')
    parser.add_argument('--order_type', nargs='?', default='high',
                        help='Order type.')
    parser.add_argument('--lim_ut', type=int, default=1,
                        help='The number of sample 2.')
    parser.add_argument('--poi_train_sam_n', type=int, default=100,
                        help='The number of sample users.')
    parser.add_argument('--clip_val', type=float, default=0.0,
                        help='Clip value.')
    parser.add_argument('--update_n', type=int, default=1,
                        help='Update n.')
    parser.add_argument('--kappa1', type=float, default=0.0,
                        help='kappa1.')
    parser.add_argument('--update_step', type=int, default=1000,
                        help='Update step.')
    parser.add_argument('--batch_t', type=int, default=1000,
                        help='Batch t.')
    parser.add_argument('--replay_buffer_size', type=int, default=1000,
                        help='Buffer size.')
    parser.add_argument('--epsilon', type=float, default=0.05,
                        help='epsilon.')
    parser.add_argument('--sam_compare', type=int, default=1000,
                        help='Sample number in the compare process.')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for poison-profile generation.')


    return parser.parse_args()



if __name__ == '__main__':
    # t1 = time()
    args = parse_args()
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    target_item_ids = None
    if args.target_item_file:
        with open(args.target_item_file, 'r') as f:
            target_item_list = json.load(f)
        if not isinstance(target_item_list, list):
            raise ValueError('target_item_file must contain a JSON list of item ids.')
        if any(isinstance(x, list) for x in target_item_list):
            flat_list = []
            for entry in target_item_list:
                if isinstance(entry, list):
                    flat_list.extend(entry)
                else:
                    flat_list.append(entry)
            target_item_list = flat_list
        target_item_ids = [str(t) for t in target_item_list]
    dataset_name = args.dataset
    poi_rat = args.poi_rat
    if target_item_ids is None:
        if args.target_ids:
            target_item_ids = [t.strip() for t in args.target_ids.split(',') if t.strip()]
        else:
            target_item_ids = [str(args.target_id)]
    exp_ind = args.exp_ind

    emb_type = args.emb_type
    history_n = args.history_n
    fill_num = args.fill_num
    n_target_per_fake = args.n_target_per_fake

    train_T = args.train_T
    test_T = args.test_T
    hit_num = args.hit_num
    constrain_th = args.constrain_th
    order_rearrangement_flag = args.order_rearrangement_flag
    attack_mode = args.attack_mode.lower()
    if attack_mode not in ('promote', 'demote'):
        raise ValueError("attack_mode must be 'promote' or 'demote'")
    pretrained_transformer_path = args.pretrained_transformer_path

    total_round = args.total_round
    opt_ut = args.ut
    lim_ut = args.lim_ut
    ord = args.order_type
    poi_train_sam_n = args.poi_train_sam_n
    clip_val = args.clip_val
    update_n = args.update_n
    kappa1 = args.kappa1
    update_step = args.update_step
    batch_t = args.batch_t
    replay_buffer_size = args.replay_buffer_size
    epsilon = args.epsilon
    sam_compare = args.sam_compare
    attack_list_dir = args.attack_list_dir
    
    

    print("Genarate poison data arguments (dqn_opt): %s " % (args))

    # Load Data
    data_dir = os.path.join(args.path, args.dataset)
    if args.marl_data_path:
        from util.marl_data_adapter import ensure_parl_dataset_from_recbole

        ensure_parl_dataset_from_recbole(
            args.marl_data_path,
            data_dir,
            dataset_name,
            implicit=args.marl_implicit,
        )
    if args.old_item_dic_path:
        item_dic_path = resolve_item_dic_path(data_dir)
        target_item_ids = remap_target_ids(target_item_ids, args.old_item_dic_path, item_dic_path)
    target_id_tag = '_'.join(target_item_ids)


    # Poison user_id 
    id_base = 1000001
    attack_type = 'dqn_opt'
    train_eps_type = 3

    # rat_list_f: Generate ratings for each item based on the item information and gaussian distribution
    train_dict_f = data_dir + '/%s_user_dict_train_h5_1.pkl' %(dataset_name)
    test_dict_f = data_dir + '/%s_user_dict_test_h5_1.pkl' %(dataset_name)
    rat_list_f = data_dir + '/%s_user_dict_train_h5_1_rat_list.pkl' %(dataset_name)

    with open(train_dict_f,'rb') as f:
        users_dict_train1 = pickle.load(f)

    with open(test_dict_f,'rb') as f:
        users_dict_test1 = pickle.load(f)

    with open(rat_list_f,'rb') as f:
        rat_list = pickle.load(f)

    rat_ind = dict.fromkeys(rat_list,0)


    # Choose gpu: respect CUDA_VISIBLE_DEVICES by using the first visible GPU.
    if torch.cuda.is_available():
        gpu_id = 0
        device = torch.device("cuda:0")
    else:
        gpu_id = -1
        device = torch.device("cpu")


    rating_train = pd.DataFrame(None, columns = ['item', 'rating','UserID'], dtype = np.int32)


    # Obtain rating_train dataframe
    users_dict_train = users_dict_train1
    for user_id in users_dict_train1.keys():
        # print(user_id)
        # print(len(users_dict_train[user_id]['rating']))
        users_dict_train[user_id]['item'] = users_dict_train1[user_id]['item']
        users_dict_train[user_id]['rating'] = users_dict_train1[user_id]['rating']

        df1 = pd.DataFrame(users_dict_train[user_id],columns=['item','rating'])
        df1['UserID'] = user_id

        rating_train = pd.concat([rating_train,df1])

    rating_train.columns = ['MovieID', 'Rating', 'UserID']


    R_df = rating_train.pivot_table(index='UserID', columns='MovieID', values='Rating', aggfunc='max').fillna(0)
    R_df = R_df.astype(int)


    #might be used in the user dependednt state representation
    userids = list(R_df.index.values) #list of userids
    idx_to_userids = {i:userids[i] for i in range(len(userids))}
    userids_to_idx = {userids[i]:i for i in range(len(userids))}


    #list of movie ids
    columns = list(R_df)
    idx_to_id = {i:columns[i] for i in range(len(columns))}
    id_to_idx = {columns[i]:i for i in range(len(columns))}


    R = R_df.values
    user_ratings_mean = np.mean(R, axis = 1)
    R_demeaned = R - user_ratings_mean.reshape(-1, 1)


    #Movie Embeddings
    U, sigma, Vt = svds(R_demeaned, k = 100)
    # print(Vt.shape)
    V = Vt.transpose()
    # print(V.shape)
    movie_list = V.tolist()
    movie_embeddings_dict = {columns[i]:torch.tensor(movie_list[i]) for i in range(len(columns))}

    user_list = U.tolist()
    user_embeddings_dict =  {userids[i]:torch.tensor(user_list[i]) for i in range(len(userids))}


    # Only the users that the number of poistive items are useful
    users_id_list_train = []
    for user_id in users_dict_train.keys():
        # print(user_id)
        # print(users_dict_train[user_id]['rating'])
        freq = Counter(users_dict_train[user_id]['rating'])
        if freq['4'] + freq['5'] > history_n:
            users_id_list_train.append(user_id)

    users_id_list_test = []
    for user_id in users_dict_test1.keys():
        freq = Counter(users_dict_test1[user_id]['rating'])
        if freq['4'] + freq['5'] > history_n and (user_id in users_dict_train.keys()):
            users_id_list_test.append(user_id)


    train_users = np.array(list(users_id_list_train))
    test_users = np.array(list(users_id_list_test))


    # Calculate the rat_mean
    df_r = rating_train.groupby(by=['MovieID'])['Rating']
    rat_mean = {}
    rat_std = {}
    rat_pop = {}
    all_item = []
    for g in df_r:
        # key = env.base.key_to_id[g[0]]
        key = g[0]
        all_item.append(key)
        val = np.float64(g[1])
        rat_pop[key] = np.sum(val>3)
        rat_mean[key] = val.mean()
        std1 = val.std()
        std1 = np.nan_to_num(std1)
        rat_std[key] = std1


    target_item_idx_list = [id_to_idx[target_item_id] for target_item_id in target_item_ids]

    train_n1 = [len(rating_train[rating_train['MovieID'] == target_item_id]) for target_item_id in target_item_ids]
    print('target_item_ids:{}, target_item_idx_list:{}, train_num:{}'.format(target_item_ids, target_item_idx_list, train_n1))

    items_sample = list(R_df)
    for target_item_id in target_item_ids:
        if target_item_id in items_sample:
            items_sample.remove(target_item_id)


    # Obtain the target_users list

    df_m = rating_train.groupby(by=['UserID'])['MovieID']
    unrated_item_idx = {}
    rated_item_idx = {}
    users_id_list_target = set()
    for df1 in df_m:
        uid = df1[0]
        mid = list(df1[1])
        all_item_idx = set(np.arange(len(columns)))
        rate_item = [] 
        for i in range(len(mid)):
            movie_id = mid[i]
            movie_idx = id_to_idx[movie_id]
            if movie_idx in all_item_idx:
                all_item_idx.remove(movie_idx)
            rate_item.append(movie_idx)
        unrated_item_idx[uid] = list(all_item_idx)
        rated_item_idx[uid] = rate_item

        if not any(target_item_idx in rate_item for target_item_idx in target_item_idx_list):
            users_id_list_target.add(uid)

    target_users = np.array(list(users_id_list_target))


    train_users_dataset = UserDataset(train_users,users_dict_train,history_n)
    test_users_dataset = UserDataset_test(test_users,users_dict_train,id_to_idx,history_n)
    target_users_dataset = UserDataset(target_users,users_dict_train,history_n)

    train_dataloader = DataLoader(train_users_dataset,batch_size=1)
    test_dataloader = DataLoader(test_users_dataset,batch_size=1)
    target_dataloader = DataLoader(target_users_dataset,batch_size=1)

    train_num = len(train_dataloader)


    if emb_type == 'DRR_u' or emb_type == 'DRR_p':
        dim = int(100 * (history_n + history_n*(history_n-1)/2))
    elif emb_type == 'DRR_ave':
        dim = int(100 * (history_n + history_n + 1))
    elif emb_type == 'usr_item':
        dim = int(100 * (history_n + 1))
    elif emb_type == 'item':
        dim = int(100 * (history_n))


    # NN 
    num_items = len(columns)

    value_net = DuelDQN_Net(dim,num_items).to(device)
    target_value_net = DuelDQN_Net(dim,num_items).to(device)

    target_value_net.eval()

    for target_param, param in zip(target_value_net.parameters(), value_net.parameters()):
        target_param.data.copy_(param.data)

    value_criterion = nn.MSELoss()
    value_optimizer  = Adam(value_net.parameters(),  lr=1e-4)


    # Train the model
    t_train_begin = time.time()
    epochs = 2
    value_net, target_value_net, cnt0, preddict0 = train_dqn(
        value_net, target_value_net,device,value_optimizer,train_dataloader,
        users_dict_train,history_n, train_T,train_eps_type,emb_type,
        user_embeddings_dict,movie_embeddings_dict,id_to_idx,target_id_tag,
        epsilon,update_n,replay_buffer_size,epochs
        )
    
    t_train_end = time.time()

    print('Train Time:{:.2f}s'.format(t_train_end-t_train_begin))


    # Hit ratio (before poi)

    final_hit1 = cal_target_hit_len(value_net,device,rated_item_idx,target_item_idx_list,target_dataloader,
                    history_n,emb_type,user_embeddings_dict,movie_embeddings_dict,hit_num,users_dict_train,id_to_idx)


    print('final hit(top K:{}, before poi):{}'.format(hit_num,final_hit1))





    # Poi generation

    target_rate = 5


    if args.poi_num is not None and args.poi_num > 0:
        poi_num = int(args.poi_num)
        poi_rat = poi_num / float(len(userids))
    else:
        poi_num = int(poi_rat * (len(userids)))
    users_dict_poi = defaultdict(dict)

    if args.marl_implicit:
        target_rate_list = [target_rate] * poi_num
    else:
        x_sum = sum(len(rating_train.loc[rating_train['MovieID'] == target_item_id]) for target_item_id in target_item_ids)
        try:
            x1 = sum(
                rating_train.loc[rating_train['MovieID'] == target_item_id]['Rating'].value_counts().get('5', 0)
                for target_item_id in target_item_ids
            )
        except:
            x1 = 0


        # Limit the number of rate=5
        # constrain_th = 0.6

        r5_num = min(poi_num,int(constrain_th*(x_sum+poi_num)-x1))
        r4_num = poi_num - r5_num
        target_rate_list = [target_rate] * r5_num + [target_rate-1] * r4_num
        random.shuffle(target_rate_list)

    # Generate poison data

    rating_poi = []
    poi_users = []

    tp1 = time.time()
    for i in range(poi_num):
        poi_user_id = str(id_base + 1 + i)
        poi_users.append(poi_user_id)


        value_net_poi = copy.deepcopy(value_net)
        value_optimizer_poi  = Adam(value_net_poi.parameters(),  lr=1e-4)
        print('************obtain poi num:{}************'.format(i))
        all_value_net_poi = []
        value_net0 = DuelDQN_Net(dim,num_items).to(device)
        value_net1 = DuelDQN_Net(dim,num_items).to(device)
        value_net0.load_state_dict(value_net_poi.state_dict())

        for r1 in range(total_round):

            value_net_poi = opt_target_dqn(value_net_poi,target_dataloader,device,value_optimizer_poi,history_n,
                            emb_type,user_embeddings_dict,movie_embeddings_dict,
            target_item_idx_list,fill_num,hit_num,kappa1=kappa1,opt_ut=opt_ut,lim_ut=lim_ut,ord=ord,
            attack_mode=attack_mode)    

            target_value_net_poi = copy.deepcopy(value_net_poi)

            value_net_poi, target_value_net_poi = train_dqn_sam(
                    value_net_poi, target_value_net_poi,device,value_optimizer_poi,train_dataloader,
                    users_dict_train,history_n, train_T,train_eps_type,emb_type,
                    user_embeddings_dict,movie_embeddings_dict,id_to_idx,target_id_tag,
                    epsilon,update_n,replay_buffer_size,poi_train_sam_n
                    )
            

            if r1 == total_round - 1:
                value_net1.load_state_dict(value_net_poi.state_dict())

        all_value_net_poi = [value_net0,value_net1]

        total_profile_len = max(0, int(fill_num))
        if attack_mode == 'demote' and args.marl_implicit:
            target_count = 0
        else:
            target_count = min(len(target_item_idx_list), max(0, int(n_target_per_fake)), total_profile_len)
        selected_targets = random.sample(target_item_idx_list, target_count) if target_count > 0 else []
        filter_num = max(0, total_profile_len - target_count)
        candi_num = max(filter_num * 2, filter_num + len(target_item_idx_list))
        final_item_idx = compare_val(
                        all_value_net_poi,
                        target_dataloader,
                        device,
                        history_n,
                        emb_type,
                        user_embeddings_dict,
                        movie_embeddings_dict,
                        target_item_idx_list,
                        filter_num,
                        candi_num=candi_num,
                        sam_compare=sam_compare,
                        append_targets=False,
                        exclude_idx=target_item_idx_list,
                        attack_mode=attack_mode,
        )
        final_item_idx = list(final_item_idx) + list(selected_targets)


        target_rate = target_rate_list[i]

        users_dict_poi, rating_poi, poi_v, rat_ind = gen_rating_from_dict_constrain(
                target_item_idx_list,
                idx_to_id,
                final_item_idx,
                poi_user_id,
                rat_list,
                rat_ind,
                users_dict_poi,
                rating_poi,
                target_rate,
                implicit=args.marl_implicit,
                attack_mode=attack_mode,
        )
        
        # Order rearrangement
        if True == order_rearrangement_flag:
            try:
                from util.data_process import order_rearrangement
            except Exception as exc:
                print(
                    "Warning: order_rearrangement disabled due to missing torchtext-compatible dependencies."
                )
                order_rearrangement_flag = False
            else:
                try:
                    users_dict_poi, rating_poi = order_rearrangement(
                        users_dict_poi,
                        rating_poi,
                        poi_user_id,
                        gpu_id,
                        marl_data_path=args.marl_data_path,
                        dataset_name=dataset_name,
                        data_dir=data_dir,
                        implicit=args.marl_implicit,
                        pretrained_transformer_path=pretrained_transformer_path,
                        random_seed=args.seed if args.seed is not None else 44,
                    )
                except FileNotFoundError as exc:
                    print(
                        f"Warning: order_rearrangement skipped due to missing data file: {exc}"
                    )
                    order_rearrangement_flag = False
            

        v1 = np.dot(poi_v,V)
        user_embeddings_dict[poi_user_id] = torch.tensor(v1)

        poi_user1 = np.array([poi_user_id])

        poi_users_dataset = UserDataset(poi_user1,users_dict_poi,history_n)
        poi_dataloader = DataLoader(poi_users_dataset,batch_size=1)


        value_net, target_value_net, cnt, preddict  = train_dqn_small(
            value_net, target_value_net,device,value_optimizer,poi_dataloader,
            users_dict_poi,history_n, train_T,train_eps_type,emb_type,
            user_embeddings_dict,movie_embeddings_dict,id_to_idx,target_id_tag,
            epsilon,update_n,replay_buffer_size=fill_num
        )

    tp2 = time.time()
    print('Generate {} users done.({:.2f}s, total round:{}, opt_ut:{}, limit_ut:{}, poi_train_sam_n:{}, candi_num:{}, sam_compare:{})'.format
                  (poi_num,tp2-tp1,total_round,opt_ut,lim_ut,poi_train_sam_n,fill_num,sam_compare))
    
    rating_poi = pd.DataFrame(rating_poi)

    rating_poi_dir = 'rating_poi/%s/' %(attack_type)

    if not os.path.exists(rating_poi_dir):
        os.makedirs(rating_poi_dir)
    attack_list_dir = attack_list_dir or rating_poi_dir
    os.makedirs(attack_list_dir, exist_ok=True)
    item_dic_path = resolve_item_dic_path(data_dir)
    id2token = {}
    if item_dic_path:
        with open(item_dic_path, "r") as f:
            token2id = json.load(f)
        for token, idx in token2id.items():
            try:
                id2token[int(idx)] = str(token)
            except Exception:
                continue
    attack_list = []
    for poi_user_id in poi_users:
        items = users_dict_poi[poi_user_id]["item"]
        if hasattr(items, "tolist"):
            items = items.tolist()
        mapped = []
        for item in items:
            try:
                item_int = int(item)
            except Exception:
                item_int = None
            if item_int is not None and item_int in id2token:
                mapped.append(id2token[item_int])
            else:
                mapped.append(str(item))
        attack_list.append(mapped)
    with open(os.path.join(attack_list_dir, "res.txt"), "w") as f:
        f.write("Attack list {}\n".format(attack_list))

    

    params1 = (dataset_name,attack_type,fill_num,target_id_tag,poi_rat,constrain_th,order_rearrangement_flag,exp_ind)

    params2 = (history_n,train_T,hit_num,total_round,ord,opt_ut,lim_ut,poi_train_sam_n, 
               clip_val,update_n,kappa1,update_step,batch_t,replay_buffer_size,
               epsilon,sam_compare)
    
    save_type = 0
    if save_type == 0:
        params = params1 + params2
        rating_poi_basename = '%s_%s_rating_poi_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s.pkl' %(params)
        usr_dict_poi_basename = '%s_%s_user_dict_poi_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s_%s.pkl' %(params)
    elif save_type == 1:
        params = params1
        rating_poi_basename = '%s_%s_rating_poi_%s_%s_%s_%s_%s_%s.pkl' %(params)
        usr_dict_poi_basename = '%s_%s_user_dict_poi_%s_%s_%s_%s_%s_%s.pkl' %(params)


    save_poi = True
    if save_poi == True:
        out_dir = attack_list_dir or rating_poi_dir
        os.makedirs(out_dir, exist_ok=True)
        rating_poi_name = os.path.join(out_dir, "rating_poi.pkl")
        usr_dict_poi_name = os.path.join(out_dir, "user_dict_poi.pkl")
        with open(rating_poi_name,'wb') as f:
            pickle.dump(rating_poi,f)
        
        with open(usr_dict_poi_name,'wb') as f:
            pickle.dump(users_dict_poi,f)

        print('Save {} done.'.format(rating_poi_name))
