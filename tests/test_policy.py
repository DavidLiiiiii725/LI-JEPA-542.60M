"""Offline tests. Set LI_JEPA_CHECKPOINT for the full release test."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from li_jepa import Controller, Policy, Prediction, WideLI, libero_observation
from li_jepa.model import PARAMETERS
from li_jepa.policy import _history, checkpoint_path


def observation():
    return {
        "agentview_image": np.zeros((128, 128, 3), np.uint8),
        "robot0_eye_in_hand_image": np.ones((128, 128, 3), np.uint8),
        "robot0_eef_pos": np.arange(3),
        "robot0_gripper_qpos": np.arange(3, 5),
        "robot0_joint_pos": np.arange(5, 12),
    }


class FakePolicy:
    def __init__(self):
        self.inputs = []

    def predict(self, rgb, state, language, history=None):
        self.inputs.append(history)
        plan = np.zeros((10, 7), dtype=np.float32)
        plan[:, 0] = np.arange(10) / 10
        plan[:, 6] = 1
        return Prediction(plan, np.zeros(128))


class PolicyTests(unittest.TestCase):
    def test_architecture(self):
        with torch.device("meta"):
            model = WideLI(16)
            actions, z = model(
                torch.empty(2, 2, 128, 128, 3),
                torch.empty(2, 12),
                torch.empty(2, 5, 7),
                torch.empty(2, 768),
            )
        self.assertEqual(sum(p.numel() for p in model.parameters()), PARAMETERS)
        self.assertEqual(actions.shape, (2, 10, 7))
        self.assertEqual(z.shape, (2, 128))

    def test_order_and_padding(self):
        rgb, state = libero_observation(observation())
        np.testing.assert_array_equal(state, np.arange(12))
        self.assertEqual(rgb[:, 0, 0, 0].tolist(), [0, 1])
        values = np.arange(56).reshape(8, 7)
        np.testing.assert_array_equal(_history(values), values[-5:])
        np.testing.assert_array_equal(_history(values[:2])[-2:], values[:2])
        self.assertFalse(_history(values[:2])[:3].any())
        self.assertFalse(_history(None).any())
        with self.assertRaises(ValueError):
            _history(np.zeros((7, 5)))

    def test_replan_and_reset(self):
        fake = FakePolicy()
        ctrl = Controller(fake, np.ones(768))
        actions = [ctrl.act(observation()) for _ in range(7)]
        self.assertEqual(len(fake.inputs), 2)
        self.assertIsNone(fake.inputs[0])
        np.testing.assert_array_equal(fake.inputs[1], actions[:5])
        np.testing.assert_array_equal(actions[5], actions[0])
        ctrl.reset()
        ctrl.act(observation())
        self.assertIsNone(fake.inputs[-1])

    def test_wrong_checkpoint(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "policy.pt"
            path.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                checkpoint_path(path)

    @unittest.skipUnless(os.getenv("LI_JEPA_CHECKPOINT"), "set LI_JEPA_CHECKPOINT to policy.pt")
    def test_release(self):
        policy = Policy(os.environ["LI_JEPA_CHECKPOINT"])
        rgb, state = libero_observation(observation())
        lang = np.zeros(768, dtype=np.float32)
        lang[0] = 1
        result = policy.predict(rgb, state, lang)
        self.assertEqual(result.actions.shape, (10, 7))
        self.assertEqual(result.intent.shape, (128,))
        self.assertTrue(np.isfinite(result.intent).all())
        self.assertTrue((np.abs(result.actions[:, :6]) <= 1).all())
        self.assertTrue(np.isin(result.actions[:, 6], [-1, 1]).all())
        with self.assertRaises(ValueError):
            policy.predict(rgb.astype(float), state, lang)
        with self.assertRaises(ValueError):
            policy.predict(rgb, state, lang * 0)


if __name__ == "__main__":
    unittest.main()
