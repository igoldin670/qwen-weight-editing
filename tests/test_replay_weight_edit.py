import unittest

from replay_weight_edit import effects, repeat_window
from resume_loops import continuation_measures


class ReplayEditTests(unittest.TestCase):
    def test_continuation_distinguishes_initial_departure_from_loop_return(self):
        block = list(range(6))
        tokens = [1, 90] + block * 4
        case = {"block": block, "expected": "42"}
        row = {
            "tokens": tokens,
            "text": "thinking",
            "stop": "limit",
            "n_tokens": len(tokens),
        }
        scores = continuation_measures(row, case)
        self.assertEqual(scores["initial_copy_tokens"], 0)
        self.assertTrue(scores["same_loop_returned"])
        self.assertEqual(scores["longest_repeat_tokens"], 24)
        self.assertFalse(scores["left_thinking"])
        self.assertFalse(scores["finished"])

    def test_replay_pairs_the_same_tokens_and_requires_a_sustained_loop(self):
        block = [90, 43, 12, 33, 78, 34, 29, 58]
        prefix = [170, 171, 172]
        self.assertIsNone(repeat_window(prefix + block * 4))
        self.assertEqual(
            repeat_window(prefix + block * 64),
            {"first": 3, "repeat": 11, "count": 8},
        )
        self.assertEqual(
            repeat_window(block * 4 + prefix + block * 64),
            {"first": 35, "repeat": 43, "count": 8},
        )

    def test_repeat_drop_cannot_pass_with_a_large_clean_loss(self):
        baseline = [[-0.5, -0.1]] * 4 + [[-0.6]]
        edited = [[-0.5, -0.4]] * 4 + [[-0.6]]
        self.assertTrue(effects(baseline, edited)["passed"])
        edited[-1] = [-0.85]
        self.assertFalse(effects(baseline, edited)["passed"])
