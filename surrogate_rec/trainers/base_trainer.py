import time

import numpy as np
import math


class BaseTrainer(object):
    def __init__(self):
        self.args = None

        self.n_users = None
        self.n_items = None

        self.net = None
        self.optimizer = None
        self.metrics = None
        self.golden_metric = "Recall@50"

    def __repr__(self):
        return self.args.model["model_name"] + "_" + str(self.net)

    @property
    def _initialized(self):
        return self.net is not None

    def _initialize(self):
        """Initialize model and optimizer."""
        # See actual implementation in each trainer.
        raise NotImplementedError

    def recommend(self, data, top_k, return_preds=False, allow_repeat=False):
        """Generate a top-k recommendation (ranked) list."""
        # See actual implementation in each trainer.
        raise NotImplementedError

    def train_epoch(self, data):
        """Train model for one epoch"""
        # See actual implementation in each trainer.
        raise NotImplementedError

    def train_epoch_wrapper(self, train_data, epoch_num):

        time_st = time.time()
        epoch_loss = self.train_epoch(train_data)
        print("Training [{:.1f} s], epoch: {}, loss: {:.4f}".format(
                time.time() - time_st, epoch_num, epoch_loss))

    def validate_retrain(self, train_data, test_data, target_items, n_fakes, metric_k=50):
        t1 = time.time()
        n_evaluate_users = test_data.shape[0]
        if n_evaluate_users <= 0 or train_data.shape[0] != n_evaluate_users + n_fakes:
            raise ValueError("Genuine/fake user counts are inconsistent")
        if metric_k <= 0 or not target_items:
            raise ValueError("Positive metric_k and nonempty target groups are required")
        recommendations = self.recommend(train_data, top_k=metric_k)[:n_evaluate_users]
        result = {}
        for agent, targets in enumerate(target_items):
            if not targets:
                raise ValueError("Target groups must not be empty")
            hit_count = 0
            discount_sum = 0.0
            for recs in recommendations:
                positions = {int(item): rank for rank, item in enumerate(recs) if item >= 0}
                for item in targets:
                    if item in positions:
                        hit_count += 1
                        discount_sum += 1.0 / math.log2(positions[item] + 2)
            denominator = len(targets) * n_evaluate_users
            result['agn@{}hit@{}'.format(agent, metric_k)] = hit_count / denominator
            result['agn@{}ndcg@{}'.format(agent, metric_k)] = discount_sum / denominator
        if len(target_items) == 1:
            for agent in range(1, n_fakes):
                for metric in ('hit', 'ndcg'):
                    result['agn@{}{}@{}'.format(agent, metric, metric_k)] = result['agn@0{}@{}'.format(metric, metric_k)]
        print("Attack Evaluation [{:.1f} s], {}".format(time.time() - t1, result))
        return result

    def fit(self, train_data, test_data):

        if not self._initialized:
            self._initialize()

        start_epoch = 1

        for epoch_num in range(start_epoch, self.args.epochs + 1):

            self.train_epoch_wrapper(train_data, epoch_num)
