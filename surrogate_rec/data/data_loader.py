import os
import pandas as pd
from scipy import sparse
import numpy as np


class DataLoader(object):

  def __init__(self, path, item_dic=None, user_dic=None, id2token_old=None, uid2token_old=None):
    self.path = path
    self.item_dic = item_dic
    self.user_dic = user_dic
    self.id2token_old = id2token_old
    self.uid2token_old = uid2token_old
    self.user2id, self.item2id = self._load_mappings()
    self.n_users = len(self.user2id)
    self.n_items = len(self.item2id)

    self.train_data = None
    self.test_data = None

  def load_train_data(self, use_rating=0):
    if self.train_data is None:
      path = os.path.join(self.path, 'train.csv')

      tp = pd.read_csv(path)
      required = {'uid', 'sid'} | ({'rating'} if use_rating else set())
      if not required.issubset(tp.columns):
        raise ValueError("train.csv is missing columns: {}".format(sorted(required - set(tp.columns))))
      if tp.empty:
        raise ValueError("train.csv must contain genuine training interactions")
      for column, size in [('uid', self.n_users), ('sid', self.n_items)]:
        values = pd.to_numeric(tp[column], errors='raise')
        if not np.isfinite(values).all() or (values != np.floor(values)).any():
          raise ValueError("{} must contain integer matrix IDs".format(column))
        if (values < 0).any() or (values >= size).any():
          raise ValueError("{} IDs must be zero based and within the corresponding mapping".format(column))
        tp[column] = values.astype('int64')
      rows, cols = tp['uid'], tp['sid']
      if self.user_dic is not None and self.item_dic is not None:
        rows = rows.apply(lambda x: self.user_dic[self.uid2token_old[x + 1]] - 1)
        cols = cols.apply(lambda x: self.item_dic[self.id2token_old[x + 1]] - 1)
      if use_rating:
        rating = pd.to_numeric(tp['rating'], errors='raise')
        if not np.isfinite(rating).all() or (rating < 1).any() or (rating > 5).any():
          raise ValueError("Explicit training ratings must be finite values in [1, 5]")
        self.train_data = sparse.csr_matrix(
        (list(rating.values), (list(rows.values), list(cols.values))), dtype='float64',
        shape=(self.n_users, self.n_items))
      else:
        self.train_data = sparse.csr_matrix(
          (np.ones_like(rows), (rows, cols)), dtype='float64',
          shape=(self.n_users, self.n_items))
    return self.train_data

  def _load_mappings(self):
    if self.user_dic is not None and self.item_dic is not None:
      user2id = dict()
      for k in self.user_dic:
        if k == '[PAD]':
          continue
        user2id[k] = self.user_dic[k] - 1

      item2id = dict()
      for k in self.item_dic:
        if k == '[PAD]':
          continue
        item2id[k] = self.item_dic[k] - 1
    else:
      def read_mapping(filename):
        with open(os.path.join(self.path, filename)) as handle:
          tokens = [line.strip() for line in handle]
        if not tokens or any(not token for token in tokens) or len(set(tokens)) != len(tokens):
          raise ValueError("{} must contain one unique, nonempty raw token per line".format(filename))
        return {token: idx for idx, token in enumerate(tokens)}
      user2id = read_mapping('user2id.txt')
      item2id = read_mapping('item2id.txt')

    return user2id, item2id
