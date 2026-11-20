import os
import pickle
import random
from collections import defaultdict

import numpy as np
import json

try:
    import pandas as pd
except Exception:
    pd = None


def _to_numpy(values):
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "numpy"):
        return values.numpy()
    return np.asarray(values)


def _get_field(inter_feat, field):
    if pd is not None and isinstance(inter_feat, pd.DataFrame):
        return inter_feat[field].values
    return _to_numpy(inter_feat[field])


def _select_rating_field(dataset, inter_feat):
    candidates = [
        getattr(dataset, "rating_field", None),
        "rating",
        "score",
        getattr(dataset, "label_field", None),
        "label",
    ]
    for field in candidates:
        if field and field in inter_feat:
            return field
    return None


def _rating_to_str(value, default="5"):
    try:
        return str(int(round(float(value))))
    except Exception:
        return default


def _split_user_interactions(rows, split_mode="loo", test_ratio=0.2):
    if split_mode == "ratio":
        split_idx = max(1, int(len(rows) * (1 - test_ratio)))
        return rows[:split_idx], rows[split_idx:]
    if len(rows) <= 1:
        return rows, []
    return rows[:-1], rows[-1:]


def _per_user_rows(inter_feat, uid_field, iid_field, time_field, rating_field, implicit):
    uids = _get_field(inter_feat, uid_field)
    iids = _get_field(inter_feat, iid_field)
    if time_field and time_field in inter_feat:
        times = _get_field(inter_feat, time_field)
    else:
        times = np.arange(len(uids))
    if rating_field:
        ratings = _get_field(inter_feat, rating_field)
    else:
        ratings = np.full(len(uids), 5)

    per_user = defaultdict(list)
    for uid, iid, rating, ts in zip(uids, iids, ratings, times):
        uid_key = str(uid)
        iid_key = str(iid)
        rating_str = "5" if implicit else _rating_to_str(rating, default="5")
        per_user[uid_key].append((ts, iid_key, rating_str))
    return per_user


def _rows_to_user_dict(per_user):
    user_dict = {}
    for uid_key, rows in per_user.items():
        rows.sort(key=lambda x: x[0])
        user_dict[uid_key] = {
            "item": np.array([r[1] for r in rows], dtype=object),
            "rating": np.array([r[2] for r in rows], dtype=object),
        }
    return user_dict


def _split_rows_to_user_dict(per_user, split_mode="loo", test_ratio=0.2):
    train_dict = {}
    test_dict = {}
    for uid_key, rows in per_user.items():
        rows.sort(key=lambda x: x[0])
        train_rows, test_rows = _split_user_interactions(rows, split_mode=split_mode, test_ratio=test_ratio)

        if train_rows:
            train_dict[uid_key] = {
                "item": np.array([r[1] for r in train_rows], dtype=object),
                "rating": np.array([r[2] for r in train_rows], dtype=object),
            }
        if test_rows:
            test_dict[uid_key] = {
                "item": np.array([r[1] for r in test_rows], dtype=object),
                "rating": np.array([r[2] for r in test_rows], dtype=object),
            }
    return train_dict, test_dict


def _maybe_get_recbole_split(dataset):
    try:
        built = dataset.build()
    except Exception:
        return None, None
    if not built:
        return None, None
    train_inter = getattr(built[0], "inter_feat", None)
    test_inter = None
    if len(built) >= 3:
        test_inter = getattr(built[2], "inter_feat", None)
    elif len(built) == 2:
        test_inter = getattr(built[1], "inter_feat", None)
    return train_inter, test_inter


def _build_rat_list(train_dict, implicit, seed=2025):
    rng = random.Random(seed)
    item_ratings = defaultdict(list)
    for user_data in train_dict.values():
        items = user_data["item"]
        ratings = user_data["rating"]
        for item_id, rating in zip(items, ratings):
            item_ratings[item_id].append(int(rating))

    rat_list = {}
    for item_id, ratings in item_ratings.items():
        if implicit:
            rat_list[item_id] = [5] * 300
            continue
        if not ratings:
            ratings = [5]
        if len(ratings) >= 300:
            rat_list[item_id] = rng.choices(ratings, k=300)
        else:
            base = ratings * (300 // len(ratings))
            extra = rng.choices(ratings, k=300 - len(base))
            rat_list[item_id] = base + extra
    return rat_list


def ensure_parl_dataset_from_recbole(
    save_data_path,
    data_dir,
    dataset_name,
    implicit=False,
    split_mode="loo",
    test_ratio=0.2,
    seed=2025,
):
    os.makedirs(data_dir, exist_ok=True)
    train_path = os.path.join(data_dir, f"{dataset_name}_user_dict_train_h5_1.pkl")
    test_path = os.path.join(data_dir, f"{dataset_name}_user_dict_test_h5_1.pkl")
    rat_path = os.path.join(data_dir, f"{dataset_name}_user_dict_train_h5_1_rat_list.pkl")
    item_dic_path = os.path.join(data_dir, "item_dic")
    item_dic_json_path = os.path.join(data_dir, "item_dic.json")

    if os.path.exists(train_path) and os.path.exists(test_path) and os.path.exists(rat_path) and (
        os.path.exists(item_dic_path) or os.path.exists(item_dic_json_path)
    ):
        return

    with open(save_data_path, "rb") as f:
        dataset = pickle.load(f)

    uid_field = dataset.uid_field
    iid_field = dataset.iid_field
    time_field = getattr(dataset, "time_field", None)
    train_inter, test_inter = _maybe_get_recbole_split(dataset)
    base_inter = train_inter if train_inter is not None else dataset.inter_feat
    rating_field = None if implicit else _select_rating_field(dataset, base_inter)

    token2id = dataset.field2token_id.get(iid_field, {})
    if token2id and (not os.path.exists(item_dic_path) or not os.path.exists(item_dic_json_path)):
        token2id_json = {str(k): int(v) for k, v in token2id.items()}
        with open(item_dic_path, "w") as f:
            json.dump(token2id_json, f)
        with open(item_dic_json_path, "w") as f:
            json.dump(token2id_json, f)

    if train_inter is not None:
        per_user_train = _per_user_rows(train_inter, uid_field, iid_field, time_field, rating_field, implicit)
        train_dict = _rows_to_user_dict(per_user_train)
        if test_inter is not None:
            per_user_test = _per_user_rows(test_inter, uid_field, iid_field, time_field, rating_field, implicit)
            test_dict = _rows_to_user_dict(per_user_test)
        else:
            test_dict = {}
    else:
        per_user = _per_user_rows(base_inter, uid_field, iid_field, time_field, rating_field, implicit)
        train_dict, test_dict = _split_rows_to_user_dict(
            per_user,
            split_mode=split_mode,
            test_ratio=test_ratio,
        )

    rat_list = _build_rat_list(train_dict, implicit=implicit, seed=seed)

    with open(train_path, "wb") as f:
        pickle.dump(train_dict, f)
    with open(test_path, "wb") as f:
        pickle.dump(test_dict, f)
    with open(rat_path, "wb") as f:
        pickle.dump(rat_list, f)
