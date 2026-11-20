# import torch
# import torch.nn as nn
# from torch.nn.init import normal_
#
# from recbole.model.abstract_recommender import GeneralRecommender
# from recbole.model.layers import MLPLayers
# from recbole.utils import InputType
# from recbole.model.loss import EmbLoss
# from recbole.model.init import xavier_uniform_initialization
#
#
# class MF(GeneralRecommender):
#     r"""
#     check user number
#     """
#     input_type = InputType.POINTWISE
#
#     def __init__(self, config, dataset):
#         super(MF, self).__init__(config, dataset)
#
#         # load dataset info
#         self.LABEL = config['LABEL_FIELD']
#         self.RATING = config['RATING_FIELD']
#         # load parameters info
#         self.mf_embedding_size = config['mf_embedding_size']
#         self.mlp_embedding_size = config['mlp_embedding_size']
#         self.reg_weight = config['reg_weight']
#         # define layers and loss
#         self.user_embedding = nn.Embedding(self.n_users, self.mf_embedding_size)
#         self.item_embedding = nn.Embedding(self.n_items, self.mf_embedding_size)
#         self.user_bias = torch.nn.Embedding(self.n_users, 1)
#         self.item_bias = torch.nn.Embedding(self.n_items, 1)
#         self.mse_loss = nn.MSELoss()
#         self.reg_loss = EmbLoss()
#         # parameters initialization
#         self.apply(self._init_weights)
#
#     def _init_weights(self, module):
#         if isinstance(module, nn.Embedding):
#             normal_(module.weight.data, mean=0.0, std=0.01)
#             #torch.nn.init.xavier_normal_(module.weight)
#
#     def forward(self, user, item):
#         user_mf_e = self.user_embedding(user)
#         item_mf_e = self.item_embedding(item)
#         mf_output = torch.mul(user_mf_e, item_mf_e)  # [batch_size, embedding_size]
#         #return mf_output.sum(dim=1)
#         return mf_output.sum(dim=1) + self.user_bias(user).reshape(-1) + self.item_bias(item).reshape(-1)
#
#     def calculate_loss(self, interaction):
#         user = interaction[self.USER_ID]
#         item = interaction[self.ITEM_ID]
#         #label = interaction[self.RATING] * 4 + 1
#         label = interaction[self.RATING]
#
#         output = self.forward(user, item)
#         if len(output.shape) < 1:
#             output = output.unsqueeze(-1)
#         u_bias = self.user_bias(user)
#         i_bias = self.item_bias(item)
#         # reg_loss = self.reg_loss(self.user_embedding(user), self.item_embedding(item))
#         reg_loss = self.reg_loss(self.user_embedding(user), self.item_embedding(item), u_bias, i_bias)
#         #return self.mse_loss(output, label) + self.reg_weight * reg_loss
#         return self.mse_loss(output, label) + self.reg_weight * reg_loss
#         #return self.mse_loss(output, label)
#
#     def predict(self, interaction):
#         user = interaction[self.USER_ID]
#         item = interaction[self.ITEM_ID]
#         return self.forward(user, item)
#
#     # def full_sort_predict(self, interaction):
#     #     user = interaction[self.USER_ID]
#     #     u_embedding = self.user_embedding(user)
#     #
#     #     all_item_e = self.item_embedding.weight
#     #     score = torch.matmul(u_embedding, all_item_e.transpose(0, 1))
#     #     return score
#
# _*_ coding: utf-8 _*_
# @Time : 2020/8/21
# @Author : Kaizhou Zhang
# @Email  : kaizhou361@163.com

# UPDATE
# @Time   : 2020/08/31  2020/09/18
# @Author : Kaiyuan Li  Zihan Lin
# @email  : tsotfsk@outlook.com  linzihan.super@foxmail.con

r"""
DMF
################################################
Reference:
    Hong-Jian Xue et al. "Deep Matrix Factorization Models for Recommender Systems." in IJCAI 2017.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.nn.init import normal_

from recbole.model.abstract_recommender import GeneralRecommender
from recbole.model.layers import MLPLayers
from recbole.utils import InputType


class MF(GeneralRecommender):
    r"""DMF is an neural network enhanced matrix factorization model.
    The original interaction matrix of :math:`n_{users} \times n_{items}` is set as model input,
    we carefully design the data interface and use sparse tensor to train and test efficiently.
    We just implement the model following the original author with a pointwise training mode.
    """
    input_type = InputType.POINTWISE

    def __init__(self, config, dataset):
        super(MF, self).__init__(config, dataset)

        # load dataset info
        self.LABEL = config['LABEL_FIELD']
        self.RATING = config['RATING_FIELD']

        # load parameters info
        self.user_embedding_size = config['user_embedding_size']
        self.item_embedding_size = config['item_embedding_size']

        self.inter_matrix_type = config['inter_matrix_type']

        # generate intermediate data
        if self.inter_matrix_type == '01':
            self.history_user_id, self.history_user_value, _ = dataset.history_user_matrix()
            self.history_item_id, self.history_item_value, _ = dataset.history_item_matrix()
            self.interaction_matrix = dataset.inter_matrix(form='csr').astype(np.float32)
        elif self.inter_matrix_type == 'rating':
            self.history_user_id, self.history_user_value, _ = dataset.history_user_matrix(value_field=self.RATING)
            self.history_item_id, self.history_item_value, _ = dataset.history_item_matrix(value_field=self.RATING)
            self.interaction_matrix = dataset.inter_matrix(form='csr', value_field=self.RATING).astype(np.float32)
            #self.history_item_id, self.history_item_value, _ = dataset.history_item_matrix(value_field=self.RATING)
            # print(self.history_item_id[1])
            # his_u_items = self.history_item_id[1].cpu().numpy().astype(int)
            # for i in range(len(his_u_items)):
            #     if his_u_items[i]:
            #         print('yes', his_u_items[i])
        else:
            raise ValueError("The inter_matrix_type must in ['01', 'rating'] but get {}".format(self.inter_matrix_type))
        self.max_rating = self.history_user_value.max()
        # tensor of shape [n_items, H] where H is max length of history interaction.
        self.history_user_id = self.history_user_id.to(self.device)
        self.history_user_value = self.history_user_value.to(self.device)
        self.history_item_id = self.history_item_id.to(self.device)
        self.history_item_value = self.history_item_value.to(self.device)

        # define layers
        self.user_linear = nn.Linear(in_features=self.n_items, out_features=self.user_embedding_size, bias=False)
        self.item_linear = nn.Linear(in_features=self.n_users, out_features=self.item_embedding_size, bias=False)
        self.sigmoid = nn.Sigmoid()
        self.bce_loss = nn.BCELoss()
        self.mse_loss = nn.MSELoss()

        # Save the item embedding before dot product layer to speed up evaluation
        self.i_embedding = None

        # parameters initialization
        self.apply(self._init_weights)
        self.other_parameter_name = ['i_embedding']

    def _init_weights(self, module):
        # We just initialize the module with normal distribution as the paper said
        if isinstance(module, nn.Linear):
            normal_(module.weight.data, 0, 0.01)
            if module.bias is not None:
                module.bias.data.fill_(0.0)
        elif isinstance(module, nn.Embedding):
            normal_(module.weight.data, 0, 0.01)

    def forward(self, user, item):

        user = self.get_user_embedding(user)

        # Following lines construct tensor of shape [B,n_users] using the tensor of shape [B,H]
        col_indices = self.history_user_id[item].flatten()
        row_indices = torch.arange(item.shape[0]).to(self.device). \
            repeat_interleave(self.history_user_id.shape[1], dim=0)
        matrix_01 = torch.zeros(1).to(self.device).repeat(item.shape[0], self.n_users)
        matrix_01.index_put_((row_indices, col_indices), self.history_user_value[item].flatten())
        item = self.item_linear(matrix_01)

        # cosine distance is replaced by dot product according the result of our experiments.
        vector = torch.mul(user, item).sum(dim=1)
        #vector = self.sigmoid(vector)

        return vector

    def calculate_loss(self, interaction):
        # when starting a new epoch, the item embedding we saved must be cleared.
        if self.training:
            self.i_embedding = None

        user = interaction[self.USER_ID]
        item = interaction[self.ITEM_ID]
        if self.inter_matrix_type == '01':
            label = interaction[self.LABEL]
        elif self.inter_matrix_type == 'rating':
            #label = interaction[self.RATING] * 4 + 1
            label = interaction[self.RATING]
        output = self.forward(user, item)

        #label = label / self.max_rating  # normalize the label to calculate BCE loss.
        #loss = self.bce_loss(output, label)
        loss = self.mse_loss(output, label)
        return loss

    def predict(self, interaction):
        user = interaction[self.USER_ID]
        item = interaction[self.ITEM_ID]
        return self.forward(user, item)

    def get_user_embedding(self, user):
        r"""Get a batch of user's embedding with the user's id and history interaction matrix.

        Args:
            user (torch.LongTensor): The input tensor that contains user's id, shape: [batch_size, ]

        Returns:
            torch.FloatTensor: The embedding tensor of a batch of user, shape: [batch_size, embedding_size]
        """
        # Following lines construct tensor of shape [B,n_items] using the tensor of shape [B,H]
        col_indices = self.history_item_id[user].flatten()
        row_indices = torch.arange(user.shape[0]).to(self.device)
        row_indices = row_indices.repeat_interleave(self.history_item_id.shape[1], dim=0)
        matrix_01 = torch.zeros(1).to(self.device).repeat(user.shape[0], self.n_items)
        matrix_01.index_put_((row_indices, col_indices), self.history_item_value[user].flatten())
        user = self.user_linear(matrix_01)

        return user

    def get_item_embedding(self):
        r"""Get all item's embedding with history interaction matrix.

        Considering the RAM of device, we use matrix multiply on sparse tensor for generalization.

        Returns:
            torch.FloatTensor: The embedding tensor of all item, shape: [n_items, embedding_size]
        """
        interaction_matrix = self.interaction_matrix.tocoo()
        row = interaction_matrix.row
        col = interaction_matrix.col
        i = torch.LongTensor([row, col])
        data = torch.FloatTensor(interaction_matrix.data)
        item_matrix = torch.sparse.FloatTensor(i, data, torch.Size(interaction_matrix.shape)).to(self.device). \
            transpose(0, 1)
        item = torch.sparse.mm(item_matrix, self.item_linear.weight.t())

        return item

    def full_sort_predict(self, interaction):
        user = interaction[self.USER_ID]
        u_embedding = self.get_user_embedding(user)

        if self.i_embedding is None:
            self.i_embedding = self.get_item_embedding()

        similarity = torch.mm(u_embedding, self.i_embedding.t())
        similarity = self.sigmoid(similarity)
        return similarity.view(-1)
