import torch
import torch.nn as nn
from torch.nn.init import normal_

from recbole.model.abstract_recommender import GeneralRecommender
from recbole.model.layers import MLPLayers
from recbole.utils import InputType
from recbole.model.loss import EmbLoss
from recbole.model.init import xavier_uniform_initialization


class MFImplicit(GeneralRecommender):
    r"""
    check user number
    """
    input_type = InputType.POINTWISE

    def __init__(self, config, dataset):
        super(MFImplicit, self).__init__(config, dataset)

        # load dataset info
        self.LABEL = config['LABEL_FIELD']
        self.RATING = config['RATING_FIELD']
        # load parameters info
        self.mf_embedding_size = config['mf_embedding_size']
        self.mlp_embedding_size = config['mlp_embedding_size']
        self.reg_weight = config['reg_weight']
        # define layers and loss
        self.user_embedding = nn.Embedding(self.n_users, self.mf_embedding_size)
        self.item_embedding = nn.Embedding(self.n_items, self.mf_embedding_size)
        self.user_bias = torch.nn.Embedding(self.n_users, 1)
        self.item_bias = torch.nn.Embedding(self.n_items, 1)
        self.mse_loss = nn.MSELoss()
        self.reg_loss = EmbLoss()
        # parameters initialization
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Embedding):
            normal_(module.weight.data, mean=0.0, std=0.01)

    def forward(self, user, item):
        user_mf_e = self.user_embedding(user)
        item_mf_e = self.item_embedding(item)
        mf_output = torch.mul(user_mf_e, item_mf_e)  # [batch_size, embedding_size]
        #return mf_output.sum(dim=1)
        return mf_output.sum(dim=1) + self.user_bias(user).reshape(-1) + self.item_bias(item).reshape(-1)

    def calculate_loss(self, interaction):
        user = interaction[self.USER_ID]
        item = interaction[self.ITEM_ID]
        label = interaction[self.LABEL]

        output = self.forward(user, item)
        if len(output.shape) < 1:
            output = output.unsqueeze(-1)
        u_bias = self.user_bias(user)
        i_bias = self.item_bias(item)
        # reg_loss = self.reg_loss(self.user_embedding(user), self.item_embedding(item))
        reg_loss = self.reg_loss(self.user_embedding(user), self.item_embedding(item), u_bias, i_bias)
        return self.mse_loss(output, label) + self.reg_weight * reg_loss

    def predict(self, interaction):
        user = interaction[self.USER_ID]
        item = interaction[self.ITEM_ID]
        return self.forward(user, item)

    # def full_sort_predict(self, interaction):
    #     user = interaction[self.USER_ID]
    #     u_embedding = self.user_embedding(user)
    #
    #     all_item_e = self.item_embedding.weight
    #     score = torch.matmul(u_embedding, all_item_e.transpose(0, 1))
    #     return score
