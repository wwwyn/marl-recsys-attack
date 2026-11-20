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
      rows, cols = tp['uid'], tp['sid']
      if self.user_dic is not None and self.item_dic is not None:
        rows = rows.apply(lambda x: self.user_dic[self.uid2token_old[x + 1]] - 1)
        cols = cols.apply(lambda x: self.item_dic[self.id2token_old[x + 1]] - 1)
      if use_rating:
        rating = tp['rating']
        self.train_data = sparse.csr_matrix(
        (list(rating.values), (list(rows.values), list(cols.values))), dtype='float64',
        shape=(self.n_users, self.n_items))
      else:
        self.train_data = sparse.csr_matrix(
          (np.ones_like(rows), (rows, cols)), dtype='float64',
          shape=(self.n_users, self.n_items))
    return self.train_data

  def load_test_data(self, use_rating):
    if self.test_data is None:
      path = os.path.join(self.path, 'test.csv')

      tp = pd.read_csv(path)
      rows, cols = tp['uid'], tp['sid']
      if self.user_dic is not None and self.item_dic is not None:
        rows = rows.apply(lambda x: self.user_dic[self.uid2token_old[x + 1]] - 1)
        cols = cols.apply(lambda x: self.item_dic[self.id2token_old[x + 1]] - 1)
      if use_rating:
        rating = tp['rating']
        self.test_data = sparse.csr_matrix(
        (list(rating.values), (list(rows.values), list(cols.values))), dtype='float64',
        shape=(self.n_users, self.n_items))
      else:
        self.test_data = sparse.csr_matrix(
          (np.ones_like(rows), (rows, cols)), dtype='float64',
          shape=(self.n_users, self.n_items))
    return self.test_data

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
      path = os.path.join(self.path, 'user2id.txt')
      user2id = dict()
      id = 0
      with open(path, 'r') as f:
        for line in f:
          user2id[line] = id
          id += 1

      path = os.path.join(self.path, 'item2id.txt')
      item2id = dict()
      id = 0
      with open(path, 'r') as f:
        for line in f:
          item2id[line] = id
          id += 1

    return user2id, item2id
