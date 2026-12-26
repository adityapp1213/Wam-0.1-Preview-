import unittest

import torch

from scripts.training.evaluate_world_model import metrics_table
from training.diagnostics import prediction_metrics, action_metrics


class DiagnosticsTest(unittest.TestCase):
    def setUp(self):
        x = torch.arange(3.).reshape(3, 1, 1)
        self.start = x, x.reshape(3, 1, 1, 1, 1)
        self.target = tuple(t + 1 for t in self.start)

    def scores(self, prediction):
        data = prediction_metrics(self.start, prediction, self.target)
        return metrics_table({k: (v.sum().item(), len(v)) for k, v in data.items()})

    def test_copy(self):
        scores = self.scores(self.start)
        self.assertEqual(scores["persistence_ratio"]["mean"], 1)
        self.assertEqual(scores["residual_ratio"]["mean"], 0)
        self.assertEqual(scores["variance_ratio"]["mean"], 1)

    def test_constant(self):
        zeros = tuple(t * 0 for t in self.start)
        self.assertEqual(self.scores(zeros)["variance_ratio"]["mean"], 0)

    def test_perfect(self):
        scores = self.scores(self.target)
        self.assertEqual(scores["persistence_ratio"]["mean"], 0)
        self.assertEqual(scores["residual_ratio"]["mean"], 1)

    def test_static_singleton(self):
        one = tuple(t[:1] for t in self.start)
        self.start = self.target = one
        scores = self.scores(one)
        for key in ["persistence_ratio", "variance_ratio", "residual_ratio"]:
            self.assertNotIn(key, scores)

    def test_actions(self):
        mask = torch.tensor([True, False, True])
        for name in ["shuffled", "reversed"]:
            for alt in [self.start, self.target]:
                results = action_metrics(name, self.start, alt, self.target, mask)
                delta = results[name + "_sensitivity"]
                self.assertEqual(len(delta), 2)
                self.assertEqual(bool(delta.gt(0).all()), alt is self.target)
