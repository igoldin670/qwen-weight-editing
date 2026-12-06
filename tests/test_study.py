import json
import tempfile
import unittest
from pathlib import Path

from study import nonmath_case, repeat_block, score
from summarize import evaluate

CASE = {"id": "math-1", "kind": "math", "expected": "1,200"}


class StudyTests(unittest.TestCase):
    def test_repetition_and_short_legitimate_sequence(self):
        block = [1, 2, 3, 4, 5, 6]
        self.assertEqual(repeat_block([9] + block * 4), {"start": 1, "width": 6})
        self.assertIsNone(repeat_block(block * 3))
        self.assertIsNone(repeat_block([9] * 5))

    def test_line_repetition_and_unfinished_thinking(self):
        text = "Now subtract nine from twenty.\n" * 3
        result = score(CASE, text + r"The answer is \boxed{1200}.", [])
        self.assertTrue(result["repeated"])
        self.assertFalse(result["correct"])
        self.assertTrue(
            score(CASE, r"</think>The answer is \boxed{1200}.", [])["correct"]
        )

    def test_answers_are_checked_in_final_response(self):
        self.assertTrue(score(CASE, r"\boxed{1,200}", [], thinking=False)["correct"])
        self.assertFalse(score(CASE, r"</think>\boxed{1,,200}", [])["correct"])
        self.assertFalse(
            score(CASE, r"\boxed{1200}</think>\boxed{1201}", [])["correct"]
        )
        task = nonmath_case("eval", 0)
        text = json.dumps(task["expected"])
        self.assertTrue(score(task, "</think>" + text, [])["correct"])
        self.assertFalse(score(task, "[]" + text, [])["correct"])

    def test_pairing_drops_missing_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.jsonl"
            second = Path(directory) / "second.jsonl"
            row = {
                "id": "math-1",
                "seed": 42,
                "text": r"</think>\boxed{1200}",
                "tokens": [3, 4, 5],
                "stop": "eos",
            }
            first.write_text(
                json.dumps(row) + "\n" + json.dumps(dict(row, seed=123)) + "\n"
            )
            second.write_text(json.dumps(dict(row, stop="limit")) + "\n")
            result = evaluate([CASE], {"original": first, "sol": second})
            self.assertEqual(result["paired"], 1)
            self.assertEqual(result["arms"]["original"]["math_correct"], 1)
            self.assertEqual(result["arms"]["sol"]["capped"], 1)
            self.assertEqual(result["changes"]["sol"]["ended_lost"], [["math-1", 42]])


if __name__ == "__main__":
    unittest.main()
