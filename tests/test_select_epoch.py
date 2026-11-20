import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import select_epoch


def write_run(directory, scores, promote=1):
    run = Path(directory)
    with (run / 'epoch_scores.jsonl').open('w') as handle:
        for epoch, score in enumerate(scores, 1):
            handle.write(json.dumps({'epoch': epoch, 'promote': promote, 'epoch_score': score}) + '\n')
    (run / 'res.txt').write_text(''.join(
        "Epoch {} Attack list [['{}'], ['{}', '{}']]\n".format(epoch, epoch, epoch, epoch + 100)
        for epoch in range(1, len(scores) + 1)))
    return run


class SelectEpochTests(unittest.TestCase):
    def selected(self, scores, promote=1):
        with tempfile.TemporaryDirectory() as directory:
            rows = select_epoch.read_scores(write_run(directory, scores, promote))
        return select_epoch.select_epoch(rows)['epoch']

    def test_promotion_selects_the_highest_score(self):
        self.assertEqual(self.selected([0.2, 0.5, 0.3]), 2)

    def test_demotion_selects_the_lowest_unsigned_score(self):
        self.assertEqual(self.selected([0.2, 0.5, 0.1, 0.3], promote=-1), 3)

    def test_ties_go_to_the_earliest_epoch(self):
        self.assertEqual(self.selected([0.1, 0.4, 0.4, 0.2]), 2)
        self.assertEqual(self.selected([0.3, 0.1, 0.1], promote=-1), 2)

    def test_incomplete_or_inconsistent_scores_are_rejected(self):
        cases = [
            [],
            [{'epoch': 1, 'promote': 1, 'epoch_score': 0.1}, {'epoch': 3, 'promote': 1, 'epoch_score': 0.2}],
            [{'epoch': 2, 'promote': 1, 'epoch_score': 0.1}, {'epoch': 1, 'promote': 1, 'epoch_score': 0.2}],
            [{'epoch': 1, 'promote': 1, 'epoch_score': 0.1}, {'epoch': 2, 'promote': -1, 'epoch_score': 0.2}],
            [{'epoch': 1, 'promote': 0, 'epoch_score': 0.1}],
            [{'epoch': 1, 'promote': 1, 'epoch_score': float('nan')}],
            [{'epoch': 1, 'promote': 1, 'epoch_score': None}],
            [{'epoch': 1, 'promote': 1}],
        ]
        for rows in cases:
            with self.subTest(rows=rows), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'epoch_scores.jsonl'
                path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
                with self.assertRaises(ValueError):
                    select_epoch.read_scores(Path(directory))

    def test_command_writes_the_selected_epochs_attack_list(self):
        with tempfile.TemporaryDirectory() as directory:
            run = write_run(directory, [0.2, 0.5, 0.3])
            output = run / 'selected' / 'attack_list.txt'
            result = subprocess.run(
                [sys.executable, str(ROOT / 'scripts/select_epoch.py'), '--run-dir', str(run),
                 '--output', str(output)],
                capture_output=True, text=True, check=True)
            summary = json.loads(result.stdout)
            text = output.read_text()

        self.assertEqual(text, "Epoch 2 Attack list [['2'], ['2', '102']]\n")
        self.assertEqual(summary['selected_epoch'], 2)
        self.assertEqual(summary['epoch_score'], 0.5)
        self.assertEqual(summary['goal'], 'promotion')
        self.assertEqual(summary['epochs'], 3)

    def test_missing_attack_list_for_the_selected_epoch_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            run = write_run(directory, [0.2, 0.5])
            (run / 'res.txt').write_text("Epoch 1 Attack list [['1'], ['1', '101']]\n")
            result = subprocess.run(
                [sys.executable, str(ROOT / 'scripts/select_epoch.py'), '--run-dir', str(run),
                 '--output', str(run / 'attack_list.txt')],
                capture_output=True, text=True)

            self.assertNotEqual(result.returncode, 0)
            self.assertIn('epoch 2', result.stderr)
            self.assertFalse((run / 'attack_list.txt').exists())


if __name__ == '__main__':
    unittest.main()
