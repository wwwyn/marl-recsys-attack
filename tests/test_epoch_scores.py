import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import multi_trainer


class EpochScoreTests(unittest.TestCase):
    def setUp(self):
        self.groups = [[11], [21, 22, 23]]
        self.metrics = {
            'agn@0hit@50': 0.8,
            'agn@0ndcg@50': 0.2,
            'agn@1hit@50': 0.2,
            'agn@1ndcg@50': 0.1,
        }

    def test_weights_follow_target_counts_with_a_non_paper_total(self):
        record = multi_trainer.compute_epoch_score(self.groups, self.metrics)

        self.assertEqual(record['target_count'], 4)
        self.assertAlmostEqual(record['epoch_score'], 0.475)
        self.assertNotAlmostEqual(record['epoch_score'], 0.65)
        self.assertEqual([agent['agent'] for agent in record['agents']], [0, 1])
        self.assertEqual([agent['target_count'] for agent in record['agents']], [1, 3])
        self.assertEqual([agent['weight'] for agent in record['agents']], [0.25, 0.75])
        self.assertEqual([agent['hr@50'] for agent in record['agents']], [0.8, 0.2])
        self.assertEqual([agent['ndcg@50'] for agent in record['agents']], [0.2, 0.1])
        self.assertAlmostEqual(record['agents'][0]['reward'], 1.0)
        self.assertAlmostEqual(record['agents'][1]['reward'], 0.3)

    def test_raw_metric_boundaries_are_not_rescaled(self):
        for metric, expected in ((0.0, 0.0), (1.0, 2.0)):
            with self.subTest(metric=metric):
                record = multi_trainer.compute_epoch_score(
                    [[7, 8]], {'agn@0hit@50': metric, 'agn@0ndcg@50': metric})
                self.assertEqual(record['target_count'], 2)
                self.assertEqual(record['agents'][0]['weight'], 1.0)
                self.assertEqual(record['epoch_score'], expected)

    def test_empty_target_groups_are_rejected(self):
        for groups in ([], [[]], [[11], []]):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                multi_trainer.compute_epoch_score(groups, self.metrics)

    def test_each_agent_requires_both_metrics(self):
        for key in self.metrics:
            metrics = dict(self.metrics)
            del metrics[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                multi_trainer.compute_epoch_score(self.groups, metrics)

    def test_invalid_metrics_are_rejected(self):
        invalid_values = (None, 'not a number', '0.5', True, False,
                          float('nan'), float('inf'), -float('inf'), -0.01, 1.01)
        for key in self.metrics:
            for value in invalid_values:
                metrics = dict(self.metrics, **{key: value})
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    multi_trainer.compute_epoch_score(self.groups, metrics)


class EpochRecordingTests(unittest.TestCase):
    def make_recording_trainer(self, directory, promote=1):
        trainer = multi_trainer.Train.__new__(multi_trainer.Train)
        trainer.log_dir = directory
        trainer.target_item_list = [[11], [21, 22, 23]]
        trainer.seed = 1001
        trainer.env_conf = {'promote': promote, 'hr_scale': 100, 'ndcg_scale': 100}
        trainer.writer = Mock()
        trainer.evaluate_epoch_attack = Mock(return_value={
            'metrics': {
                'agn@0hit@50': 0.8, 'agn@0ndcg@50': 0.2,
                'agn@1hit@50': 0.2, 'agn@1ndcg@50': 0.1,
            },
            'attack_file': 'epoch_0002/attack/res.txt',
            'rating_file': 'epoch_0002/attack/rating.txt',
            'result_file': 'epoch_0002/surrogate/saved/res.txt',
            'provenance_file': 'epoch_0002/surrogate/saved/run.json',
            'console_log': 'epoch_0002/console.log',
        })
        return trainer

    def test_record_preserves_generated_profiles_ratings_and_artifact_references(self):
        attacks, ratings, budgets = [['item-a'], ['item-b', 'item-c']], [[5], [1, 3]], [1, 2]
        with tempfile.TemporaryDirectory() as directory:
            trainer = self.make_recording_trainer(directory)
            trainer.use_rating = True
            record = trainer.record_epoch_score(2, budgets, attacks, ratings)
            saved = [json.loads(line) for line in
                     (Path(directory) / 'epoch_scores.jsonl').read_text().splitlines()]

        trainer.evaluate_epoch_attack.assert_called_once_with(2, attacks, ratings)
        self.assertEqual(saved, [record])
        self.assertEqual(record['epoch'], 2)
        self.assertEqual(record['seed'], 1001)
        self.assertEqual(record['budgets'], budgets)
        self.assertEqual(record['metric_k'], 50)
        self.assertEqual(record['metric_scale'], 1)
        self.assertEqual(record['attack_file'], 'epoch_0002/attack/res.txt')
        self.assertEqual(record['rating_file'], 'epoch_0002/attack/rating.txt')
        self.assertEqual(record['result_file'], 'epoch_0002/surrogate/saved/res.txt')
        self.assertEqual(record['provenance_file'], 'epoch_0002/surrogate/saved/run.json')
        self.assertEqual(record['console_log'], 'epoch_0002/console.log')
        trainer.writer.add_scalar.assert_called_once_with('epoch_score', record['epoch_score'], 2)
        trainer.writer.flush.assert_called_once_with()

    def test_demotion_score_remains_raw_despite_training_sign_and_scale(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = self.make_recording_trainer(directory, promote=-1)
            record = trainer.record_epoch_score(2, [1, 2], [['a'], ['b', 'c']])

        self.assertEqual(record['promote'], -1)
        self.assertAlmostEqual(record['epoch_score'], 0.475)
        self.assertAlmostEqual(record['agents'][0]['reward'], 1.0)
        self.assertAlmostEqual(record['agents'][1]['reward'], 0.3)

    def test_budget_or_agent_mismatch_is_rejected_before_evaluation(self):
        invalid = [
            ([2, 1], [['a'], ['b', 'c']]),
            ([1], [['a'], ['b', 'c']]),
            ([1], [['a']]),
        ]
        for budgets, attacks in invalid:
            with self.subTest(budgets=budgets, attacks=attacks), \
                    tempfile.TemporaryDirectory() as directory:
                trainer = self.make_recording_trainer(directory)
                with self.assertRaises(ValueError):
                    trainer.record_epoch_score(2, budgets, attacks)
                trainer.evaluate_epoch_attack.assert_not_called()
                trainer.writer.add_scalar.assert_not_called()
                self.assertFalse((Path(directory) / 'epoch_scores.jsonl').exists())

    def test_train_scores_each_generated_attack_without_saving_checkpoints(self):
        trainer = multi_trainer.Train.__new__(multi_trainer.Train)
        trainer.optim = object()
        trainer.lr = 0.001
        training_result = {'training': 'result'}
        trainer.train_round = Mock(return_value=(training_result, {}, {}, None, {}))
        generations = [
            ({'rews': [0, 0]}, [1, 2], [['a'], ['b', 'c']], None),
            ({'rews': [0, 0]}, [2, 1], [['d', 'e'], ['f']], [[2, 5], [3]]),
        ]
        trainer.get_generations = Mock(side_effect=generations)
        recorded = []

        def record_epoch_score(epoch, budgets, attacks, ratings=None):
            recorded.append((epoch, budgets, attacks, ratings))
            return {'epoch': epoch, 'epoch_score': 0.5}

        trainer.record_epoch_score = Mock(side_effect=record_epoch_score)
        with tempfile.TemporaryDirectory() as directory:
            trainer.log_dir = directory
            with patch.object(multi_trainer, 'update_lr', return_value=trainer.lr), \
                    patch.object(multi_trainer.torch, 'save',
                                 side_effect=AssertionError('Attacker checkpoints must not be saved')):
                result = trainer.train(
                    max_epoch=2, step_per_epoch=100, repeat_per_collect=1,
                    episode_per_test=1, collect_per_step=1, batch_size=1,
                    use_lr_decay=0)

        self.assertIs(result, training_result)
        self.assertEqual(len(recorded), 2)
        for epoch, (generation, record) in enumerate(zip(generations, recorded), 1):
            self.assertEqual(record[0], epoch)
            self.assertIs(record[1], generation[1])
            self.assertIs(record[2], generation[2])
            self.assertIs(record[3], generation[3])


if __name__ == '__main__':
    unittest.main()
