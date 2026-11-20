from copy import deepcopy
import torch
import numpy as np
from torch import nn
import torch.nn.functional as F
from copy import deepcopy
import sys
import copy
import sys
from tianshou.data import to_torch, Batch
import json
from torch.distributions import Beta, Normal


def orthogonal_init(layer, gain=1.0):
    if isinstance(layer, nn.Linear):
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.constant_(layer.bias, 0)


class Budget_Gaussian_Actor(nn.Module):

    def __init__(self, device="cpu", **kargs):
        super().__init__()
        
        self.device = device
        self.hidden_size = kargs["hidden_size"]
        self.embedding_size = kargs["embedding_size"]
        self.n_items = kargs["n_items"]
        self.pad_idxs = kargs["pad_idxs"]
        self.agent_num = kargs["agn_num"]
        
        self.target_items = kargs["target_items"]
        
        self.input_dim = self.embedding_size * 3

        self.item_embedding = torch.nn.Embedding(
            num_embeddings=self.n_items, embedding_dim=self.embedding_size, padding_idx=self.pad_idxs)
        
        self.id_embedding = torch.nn.Embedding(
            num_embeddings=self.agent_num, embedding_dim=self.embedding_size, padding_idx=self.pad_idxs)       
        
        self.cont_embedding = nn.Parameter(torch.randn(self.embedding_size))
        
        self.activate_func = [nn.ReLU(), nn.Tanh()][kargs['use_tanh']]
        
        self.fc = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_size), self.activate_func, 
            nn.Linear(self.hidden_size, self.hidden_size), self.activate_func,
        )

        self.mean_layer = nn.Linear(self.hidden_size, 1)
        self.log_std = nn.Parameter(torch.zeros(1, 1))                                                        

        if kargs['use_orthogonal_init']:
            print("------use_orthogonal_init------")
            nn.init.normal_(self.item_embedding.weight, std=0.2)
            nn.init.normal_(self.id_embedding.weight, std=0.2)         
            self.fc.apply(orthogonal_init)
            orthogonal_init(self.mean_layer, gain=0.01)

    def get_average_embedding(self):
        item_tensors = [torch.tensor(row, dtype=torch.long).to(self.device) for row in self.target_items]
        padded_items = nn.utils.rnn.pad_sequence(item_tensors, batch_first=True, padding_value=0)
                                                     
        embedded_items = self.item_embedding(padded_items)

                                                                            
        mask = padded_items != 0                                             
        mask = mask.unsqueeze(-1).type(torch.float)                                            

                                                                 
        masked_embeddings = embedded_items * mask

                                                                             
        sum_embeddings = masked_embeddings.sum(dim=1)
        count_non_padded = mask.sum(dim=1)

                                                                
        average_embeddings = sum_embeddings / count_non_padded.clamp(min=1)
        return average_embeddings

    def forward(self, batch_input, remain_budget):

           
        avg_target_embedding = self.get_average_embedding()              
        avg_target_embedding = avg_target_embedding.unsqueeze(0)
        avg_target_embedding = avg_target_embedding.expand(np.shape(batch_input.agn_id)[0], -1, -1)                 

        agn_id = torch.tensor(batch_input.agn_id, dtype=torch.int32).to(self.device)
        batch_indices = torch.arange(np.shape(batch_input.agn_id)[0]).unsqueeze(1).expand(-1, np.shape(batch_input.agn_id)[1]).to(self.device)
                                            
        taget_embedding = avg_target_embedding[batch_indices, agn_id, :]

        agn_embedding = self.id_embedding(agn_id)                  

        remain_budget = torch.tensor(remain_budget, dtype=torch.float32).to(self.device)
        remain_budget_emb = remain_budget.unsqueeze(-1) * self.cont_embedding.view(1, 1, self.embedding_size)                 

        combined_input = torch.cat((taget_embedding, agn_embedding, remain_budget_emb), dim=-1)
        s = self.fc(combined_input)
        mean = torch.tanh(self.mean_layer(s))
                         
        log_std = self.log_std.expand_as(mean)                                                       
        std = torch.exp(log_std)                                                                     
        return mean, std


class Budget_Beta_Actor(nn.Module):

    def __init__(self, device="cpu", **kargs):
        super().__init__()
        
        self.device = device
        self.hidden_size = kargs["hidden_size"]
        self.embedding_size = kargs["embedding_size"]
        self.n_items = kargs["n_items"]
        self.pad_idxs = kargs["pad_idxs"]
        self.agent_num = kargs["agn_num"]
        
        self.target_items = kargs["target_items"]
        
        self.input_dim = self.embedding_size * 3
        self.item_embedding = torch.nn.Embedding(
            num_embeddings=self.n_items, embedding_dim=self.embedding_size, padding_idx=self.pad_idxs)
        
        self.id_embedding = torch.nn.Embedding(
            num_embeddings=self.agent_num, embedding_dim=self.embedding_size, padding_idx=self.pad_idxs)       
        
        self.cont_embedding = nn.Parameter(torch.randn(self.embedding_size))
        
        self.activate_func = [nn.ReLU(), nn.Tanh()][kargs['use_tanh']]
        
        self.fc = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_size), self.activate_func, 
            nn.Linear(self.hidden_size, self.hidden_size), self.activate_func,
        )

        self.alpha_layer = nn.Linear(self.hidden_size, 1)
        self.beta_layer = nn.Linear(self.hidden_size, 1)
        
        if kargs['use_orthogonal_init']:
            print("------use_orthogonal_init------")
            nn.init.normal_(self.item_embedding.weight, std=0.2)
            nn.init.normal_(self.id_embedding.weight, std=0.2)     
            self.fc.apply(orthogonal_init)
            orthogonal_init(self.alpha_layer, gain=0.01)
            orthogonal_init(self.beta_layer, gain=0.01)

    def get_average_embedding(self):
        item_tensors = [torch.tensor(row, dtype=torch.long).to(self.device) for row in self.target_items]
        padded_items = nn.utils.rnn.pad_sequence(item_tensors, batch_first=True, padding_value=0)
                                                     
        embedded_items = self.item_embedding(padded_items)

                                                                            
        mask = padded_items != 0                                             
        mask = mask.unsqueeze(-1).type(torch.float)                                            

                                                                 
        masked_embeddings = embedded_items * mask

                                                                             
        sum_embeddings = masked_embeddings.sum(dim=1)
        count_non_padded = mask.sum(dim=1)

                                                                
        average_embeddings = sum_embeddings / count_non_padded.clamp(min=1)
        return average_embeddings

    def forward(self, batch_input, remain_budget):

           
        avg_target_embedding = self.get_average_embedding()              
        avg_target_embedding = avg_target_embedding.unsqueeze(0)
        avg_target_embedding = avg_target_embedding.expand(np.shape(batch_input.agn_id)[0], -1, -1)                 

        agn_id = torch.tensor(batch_input.agn_id, dtype=torch.int32).to(self.device)
        batch_indices = torch.arange(np.shape(batch_input.agn_id)[0]).unsqueeze(1).expand(-1, np.shape(batch_input.agn_id)[1]).to(self.device)
                                            
        taget_embedding = avg_target_embedding[batch_indices, agn_id, :]

        agn_embedding = self.id_embedding(agn_id)                  

        remain_budget = torch.tensor(remain_budget, dtype=torch.float32).to(self.device)
        remain_budget_emb = remain_budget.unsqueeze(-1) * self.cont_embedding.view(1, 1, self.embedding_size)                 

        combined_input = torch.cat((taget_embedding, agn_embedding, remain_budget_emb), dim=-1)

        s = self.fc(combined_input)
                                                                                                                 
        alpha = F.softplus(self.alpha_layer(s)) + 1.0
        beta = F.softplus(self.beta_layer(s)) + 1.0
        return alpha, beta

