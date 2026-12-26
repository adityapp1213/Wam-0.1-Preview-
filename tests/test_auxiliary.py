import unittest

import torch

from models.state_head import StateHead
from training.state_mapping import joint_target, joints
from training.state_loss import state_loss
from training.consistency_loss import consistency_loss, rollout_endpoint


class AuxiliaryTests(unittest.TestCase):
    def test_layout(self):
        self.assertEqual(joints(torch.arange(30), "robocasa").tolist(), [0,1,2,3,4,5,6,14,15])
        self.assertEqual(joints(torch.arange(23), "Door").tolist(), list(range(1, 10)))
        with self.assertRaises(ValueError):
            joints(torch.arange(30), "Door")

    def test_endpoint(self):
        data = {"input_state": torch.zeros(10, 32),
                "observation_state": torch.arange(10.)[:, None].expand(-1, 32)}
        for end in [2, 9]:
            target = joint_target(data, "Lift", 1, end)
            self.assertTrue((target["joint_delta"] == end - 1).all())

    def test_mask(self):
        x = torch.zeros(1, 15)
        data = {"input_state": x, "observation_state": x}
        t = joint_target(data, "Wipe", 0, 1)
        pred = torch.ones(1, 9, requires_grad=True)
        state_loss(pred, t["joint_delta"][None], t["joint_mask"][None]).backward()
        self.assertTrue((pred.grad[:, :7] != 0).all())
        self.assertTrue((pred.grad[:, 7:] == 0).all())

    def test_head(self):
        features = torch.randn(3, 196, 16, requires_grad=True)
        head = StateHead(16)
        result = head(features)
        self.assertEqual(result.shape, (3, 9))
        result.square().mean().backward()
        self.assertGreater(features.grad.abs().sum(), 0)
        self.assertEqual(features.grad[:, -1].abs().sum(), 0)

    def test_gate(self):
        def pair(x):
            return x[:, None, None], x[:, None, None, None, None]
        student = torch.tensor([2., 1.], requires_grad=True)
        teacher = torch.tensor([1., 2.], requires_grad=True)
        loss = consistency_loss(pair(student), pair(teacher), pair(torch.zeros(2)))
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertGreater(student.grad[0], 0)
        self.assertEqual(student.grad[1], 0)

    def test_rollout(self):
        def step(x, y, action):
            return 10*x + action[:, 0], y
        actions = torch.arange(8.).reshape(1, 8, 1).expand(-1, -1, 7)
        start = torch.zeros(1, requires_grad=True), torch.zeros(1)
        output, _ = rollout_endpoint(step, start, actions, ())
        self.assertEqual(output.item(), 1234567)
        self.assertFalse(output.requires_grad)
        with self.assertRaises(ValueError):
            rollout_endpoint(step, start, actions[:, :-1], ())
