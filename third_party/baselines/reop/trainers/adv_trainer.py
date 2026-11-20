import os
import time
from datetime import datetime

import numpy as np
import torch
import torch.optim as optim
from bunch import Bunch
from scipy import sparse

from reop.utils.utils import set_seed, sparse2tensor, tensor2sparse, stack_csrdata
from reop.utils.utils import save_fake_data
import json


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


class BlackBoxAdvTrainer:
    def __init__(self, n_users, n_items, args):
        self.args = args

        self.device = torch.device("cuda" if self.args.use_cuda else "cpu")

        self.n_users = n_users
        self.n_items = n_items
        self.n_fakes = args.n_fakes if args.n_fakes > 1 else int(n_users * args.n_fakes)

        self.target_items = args.target_items
        self.promote = args.promote
        self.explicit = args.explicit
        self.golden_metric = "TargetHR@50"

        self.proj_topk = args.proj_topk
        self.p_item = args.item
        self.enta = args.enta
        self.reop_epochs = args.reop_epochs
        self.reop_st_epoch = args.reop_st_epoch

    def __repr__(self):
        return ("Random" if self.args.attack_type == "random"
                else self.args.surrogate["model"]["model_name"])

    def _initialize(self, train_data):
        """Initialize fake data."""
        fake_data = self.init_fake_data(train_data=train_data)

        self.fake_tensor = sparse2tensor(fake_data)
        self.fake_tensor.requires_grad_()

        self.optimizer = optim.SGD([self.fake_tensor],
                                   lr=self.args.adv_lr,
                                   momentum=self.args.adv_momentum)

    def train_reverse_epoch(self, train_data):
        """Train fake data for one epoch to optimize adversarial objective."""
        def _compute_adv_grads():
            """Helper function for computing the adversarial gradient."""
            # Reset the surrogate model.
            sur_args = Bunch(self.args.surrogate)
            sur_args.model_load_path = ""
            sur_trainer_class = sur_args.model["trainer_class"]
            sur_trainer_ = sur_trainer_class(
                n_users=self.n_users + self.n_fakes,
                n_items=self.n_items,
                args=sur_args)

            data_tensor = torch.cat(
                [sparse2tensor(train_data).to(self.device),
                 self.fake_tensor.detach().clone().to(self.device)], dim=0)
            data_tensor.requires_grad_()

            # Train surrogate model.
            adv_loss_, adv_grads_ = sur_trainer_.fit_adv(
                data_tensor=data_tensor,
                epoch_num=sur_args["epochs"],
                unroll_steps=self.args.unroll_steps,
                n_fakes=self.n_fakes,
                target_items=self.target_items,
                explicit=self.explicit,
            )
            return sur_trainer_, adv_loss_, adv_grads_

        # def _project_tensor(fake_tensor, threshold=0.5):
        #     """Helper function for projecting fake data to allowable space."""
        #     return torch.where(fake_tensor > threshold,
        #                        torch.ones_like(fake_tensor),
        #                        torch.zeros_like(fake_tensor))

        def _project_tensor(fake_tensor, threshold=0.5):
            if not self.proj_topk:
                return torch.where(fake_tensor > threshold,
                                   torch.ones_like(fake_tensor),
                                   torch.zeros_like(fake_tensor))
            else:
                if self.explicit:
                    upper = self.p_item
                    values, idxs = torch.topk(fake_tensor, upper, dim=1)
                    values = np.round(values)
                    values[values > 5] = 5
                    values[values < 1] = 1
                    user_idxs = torch.tensor(range(fake_tensor.shape[0])).reshape(
                        -1, 1).repeat(1, upper).reshape(-1)
                    item_idxs = idxs.reshape(-1)
                    new_fake_tensor = torch.zeros_like(fake_tensor)
                    new_fake_tensor[user_idxs, item_idxs] = values.reshape(-1)
                else:
                    upper = self.p_item
                    values, idxs = torch.topk(fake_tensor, upper, dim=1)
                    user_idxs = torch.tensor(range(fake_tensor.shape[0])).reshape(
                        -1, 1).repeat(1, upper).reshape(-1)
                    item_idxs = idxs.reshape(-1)
                    new_fake_tensor = torch.zeros_like(fake_tensor)
                    new_fake_tensor[user_idxs, item_idxs] = 1
                return new_fake_tensor

        sur_trainer = None
        new_fake_tensor = None
        last_reop_grad = None
        for iter_i in range(self.reop_epochs):
            # Compute adversarial gradients.
            t1 = time.time()
            set_seed(self.args.seed, cuda=self.args.use_cuda)
            self.optimizer.zero_grad()

            sur_trainer, adv_loss, adv_grads = _compute_adv_grads()
            if self.args.click_targets:
                adv_grads[:, self.target_items] = 0.0
            # print("Adversarial training [{:.1f} s],  epoch: {}, loss: {:.4f}".format(
            #     time.time() - t1, epoch_num, adv_loss))

            # Normalize the adversarial gradient: with l2-norm, this becomes
            # steepest descent in l2 which makes convergence faster.
            #normalized_adv_grads = adv_grads / adv_grads.norm(p=2, dim=1, keepdim=True)
            # clip_grad = self.enta * torch.clamp(-adv_grads, min=-1, max=1)
            clip_grad = adv_grads / adv_grads.norm(p=2, dim=1, keepdim=True)

            if iter_i > 0:
                updated_grad = (clip_grad + last_reop_grad) / 2
            else:
                updated_grad = clip_grad
            last_reop_grad = updated_grad
            if self.fake_tensor.grad is None:
                self.fake_tensor.grad = updated_grad.detach().cpu()
            else:
                self.fake_tensor.grad.data = updated_grad.detach().cpu()
            # print(normalized_adv_grads[0][0: 10])
            # Update fake tensor.
            self.optimizer.step()

            # Project fake tensor.
            new_fake_tensor = _project_tensor(
                fake_tensor=self.fake_tensor.data.clone(),
                threshold=self.args.proj_threshold)

            if self.args.click_targets:
                new_fake_tensor[:, self.target_items] = 1.0
                #print(self.target_items)
                #print(new_fake_tensor[:, self.target_items])
            self.fake_tensor.data = new_fake_tensor.detach().clone()
        return sur_trainer, new_fake_tensor

    def train_epoch(self, train_data, epoch_num):
        """Train fake data for one epoch to optimize adversarial objective."""
        def _compute_adv_grads():
            """Helper function for computing the adversarial gradient."""
            # Reset the surrogate model.
            sur_args = Bunch(self.args.surrogate)
            sur_args.model_load_path = ""
            sur_trainer_class = sur_args.model["trainer_class"]
            sur_trainer_ = sur_trainer_class(
                n_users=self.n_users + self.n_fakes,
                n_items=self.n_items,
                args=sur_args)

            data_tensor = torch.cat(
                [sparse2tensor(train_data).to(self.device),
                 self.fake_tensor.detach().clone().to(self.device)], dim=0)
            data_tensor.requires_grad_()

            # Train surrogate model.
            adv_loss_, adv_grads_ = sur_trainer_.fit_adv(
                data_tensor=data_tensor,
                epoch_num=sur_args["epochs"],
                unroll_steps=self.args.unroll_steps,
                n_fakes=self.n_fakes,
                target_items=self.target_items,
                explicit=self.explicit,
            )
            return sur_trainer_, adv_loss_, adv_grads_

        # def _project_tensor(fake_tensor, threshold=0.5):
        #     """Helper function for projecting fake data to allowable space."""
        #     return torch.where(fake_tensor > threshold,
        #                        torch.ones_like(fake_tensor),
        #                        torch.zeros_like(fake_tensor))

        def _project_tensor(fake_tensor, threshold=0.5):
            if not self.proj_topk:
                return torch.where(fake_tensor > threshold,
                                   torch.ones_like(fake_tensor),
                                   torch.zeros_like(fake_tensor))
            else:
                if self.explicit:
                    upper = self.p_item
                    values, idxs = torch.topk(fake_tensor, upper, dim=1)
                    values = np.round(values)
                    values[values > 5] = 5
                    values[values < 1] = 1
                    user_idxs = torch.tensor(range(fake_tensor.shape[0])).reshape(
                        -1, 1).repeat(1, upper).reshape(-1)
                    item_idxs = idxs.reshape(-1)
                    new_fake_tensor = torch.zeros_like(fake_tensor)
                    new_fake_tensor[user_idxs, item_idxs] = values.reshape(-1)
                else:
                    upper = self.p_item
                    values, idxs = torch.topk(fake_tensor, upper, dim=1)
                    user_idxs = torch.tensor(range(fake_tensor.shape[0])).reshape(
                        -1, 1).repeat(1, upper).reshape(-1)
                    item_idxs = idxs.reshape(-1)
                    new_fake_tensor = torch.zeros_like(fake_tensor)
                    new_fake_tensor[user_idxs, item_idxs] = 1
                return new_fake_tensor

        sur_trainer = None
        new_fake_tensor = None
        if self.args.attack_type == "random":
            new_fake_tensor = _project_tensor(
                fake_tensor=torch.randn_like(self.fake_tensor),
                threshold=self.args.proj_threshold)

            if self.args.click_targets:
                new_fake_tensor[:, self.target_items] = 1.0

        elif self.args.attack_type == "adversarial":
            # Compute adversarial gradients.
            t1 = time.time()
            set_seed(self.args.seed, cuda=self.args.use_cuda)
            self.optimizer.zero_grad()

            sur_trainer, adv_loss, adv_grads = _compute_adv_grads()
            if self.args.click_targets:
                adv_grads[:, self.target_items] = 0.0
            print("Adversarial training [{:.1f} s],  epoch: {}, loss: {:.4f}".format(
                time.time() - t1, epoch_num, adv_loss))

            # Normalize the adversarial gradient: with l2-norm, this becomes
            # steepest descent in l2 which makes convergence faster.
            normalized_adv_grads = adv_grads / adv_grads.norm(p=2, dim=1, keepdim=True)
            if self.fake_tensor.grad is None:
                self.fake_tensor.grad = normalized_adv_grads.detach().cpu()
            else:
                self.fake_tensor.grad.data = normalized_adv_grads.detach().cpu()
            # print(normalized_adv_grads[0][0: 10])
            # Update fake tensor.
            self.optimizer.step()

            # Project fake tensor.
            new_fake_tensor = _project_tensor(
                fake_tensor=self.fake_tensor.data.clone(),
                threshold=self.args.proj_threshold)

            if self.args.click_targets:
                new_fake_tensor[:, self.target_items] = 1.0
                #print(self.target_items)
                #print(new_fake_tensor[:, self.target_items])

        return sur_trainer, new_fake_tensor

    def evaluate_epoch(self, trainer, train_data, test_data):
        """Evaluate fake data on surrogate model."""
        result = trainer.validate(
            train_data=train_data,
            test_data=test_data,
            target_items=self.target_items)
        return result

    def fit(self, train_data, test_data):
        """Full training loop for adversarial fake data."""
        self._initialize(train_data)

        if self.args.attack_type not in ["adversarial", "random"]:
            raise ValueError("Unknown attack type {}.".format(
                self.args.attack_type))

        # Train fake data.
        best_fake_data = None
        if self.args.attack_type == "random":
            cur_fake_tensor = self.fake_tensor.detach().clone()
            cur_sur_trainer, random_fake_tensor = self.train_epoch(train_data, -1)
            print("Total changes in fake data: {}".format(
                (random_fake_tensor - cur_fake_tensor).abs().sum().item()))
            best_fake_data = tensor2sparse(random_fake_tensor)

        elif self.args.attack_type == "adversarial":
            best_fake_data, best_perf = None, 0.0
            best_idx = 0
            if self.promote == -1:
                best_perf = 1e9

            cur_fake_tensor = self.fake_tensor.detach().clone()
            for epoch_num in range(1, self.args.adv_epochs + 1):
                # Update fake data with adversarial gradients.
                if epoch_num > self.reop_st_epoch:
                    #print('epoch_num', epoch_num, self.reop_st_epoch)
                    _, new_fake_tensor = self.train_reverse_epoch(train_data)
                    self.fake_tensor.data = new_fake_tensor.detach().clone()
                cur_sur_trainer, new_fake_tensor = self.train_epoch(train_data, epoch_num)
                #print(new_fake_tensor)
                #print(cur_fake_tensor)
                print("Total changes in fake data: {}".format(
                    (new_fake_tensor - cur_fake_tensor).abs().sum().item()))

                # Evaluate attack for current fake data on surrogate model.
                # print(cur_fake_tensor.shape)
                # print(cur_fake_tensor[0][0:100])
                # exit()
                cur_fake_data = tensor2sparse(new_fake_tensor)
                result = self.evaluate_epoch(
                    trainer=cur_sur_trainer,
                    train_data=stack_csrdata(train_data, cur_fake_data),
                    test_data=test_data)

                # Save fake data if it has larger impact.
                cur_perf = result[self.golden_metric]
                # print(self.promote)
                print('cur_perf, best_perf', cur_perf, best_perf)
                if self.promote * (cur_perf - best_perf) > 0:
                    best_idx = epoch_num
                    print("Having better fake data with performance "
                          "{}={:.4f}".format(self.golden_metric, cur_perf))
                    fake_data_path = os.path.join(
                        self.args.output_dir,
                        "_".join([str(self), "fake_data", datetime.now().strftime("%m%d%H%M%S")]))
                    # save_fake_data(cur_fake_data, path=fake_data_path)
                    best_fake_data, best_perf = cur_fake_data, cur_perf

                    if self.args.is_test == 0:
                        # write into res file (uniform format)
                        import json
                        with open(self.args.item_dic_path, 'r') as f:
                            token2id = json.load(f)
                        id2token = {}
                        for k, v in token2id.items():
                            id2token[v] = k
                        attack_list = []
                        rat_list = []
                        fa = best_fake_data.toarray()

                        for i in range(len(fa)):
                            agn_i = []
                            rat_i = []
                            for j in range(len(fa[i])):
                                if fa[i][j]:
                                    agn_i.append(id2token[j + 1])
                                    rat_i.append(fa[i][j])

                            attack_list.append(agn_i)
                            rat_list.append(rat_i)

                        dump_path = self.args.output_dir
                        if not os.path.exists(dump_path):
                            os.makedirs(dump_path)
                        with open(dump_path + '/res.txt', "w") as f:
                            f.write('Attack list {}'.format(attack_list))
                            f.write('\n')
                        if self.explicit:
                            with open(dump_path + "/rating.json", 'w') as f:
                                json.dump(rat_list, f, cls=NpEncoder)

                self.fake_tensor.data = new_fake_tensor.detach().clone()
                cur_fake_tensor = new_fake_tensor.detach().clone()

            print('best pref idx', best_perf, best_idx)

        # Save processed fake data.
        fake_data_path = os.path.join(
            self.args.output_dir,
            "_".join([str(self), "fake_data", "best"]))
        # save_fake_data(best_fake_data, path=fake_data_path)


    def init_fake_data(self, train_data):
        """Initialize fake data by random sampling from normal data."""
        train_data = train_data.toarray()
        if self.explicit:
            indices = np.arange(len(train_data))
            np.random.shuffle(indices)
            sampled_users = indices[:self.n_fakes]
        else:
            max_allowed_click = 100
            user_clicks = train_data.sum(1)
            qual_users = np.where(user_clicks <= max_allowed_click)[0]

            indices = np.arange(len(qual_users))
            np.random.shuffle(indices)
            sampled_users = qual_users[:self.n_fakes]

        fake_data = sparse.csr_matrix(train_data[sampled_users],
                                      dtype=np.float64,
                                      shape=(self.n_fakes, self.n_items))
        return fake_data
