import io
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from study import generate, nonmath_case, read_jsonl, repeat_block, score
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
            score(CASE, r"</think>\boxed{1200} then \boxed{wrong}", [])["correct"]
        )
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

    def test_resume_skips_completed_pairs_and_refuses_changed_policy(self):
        with tempfile.TemporaryDirectory() as folder:
            cases = Path(folder) / "cases.json"
            output = Path(folder) / "outputs.jsonl"
            cases.write_text(json.dumps([dict(CASE, question="What is 12 × 100?")]))
            args = Namespace(
                tokenizer=cases.parent,
                cases=cases,
                output=output,
                url="http://localhost",
                arm="original",
                alias="original",
                tokens=2048,
                greedy=False,
                limit=None,
                seed=None,
                artifact_sha="original-test",
                chunk=1,
                jobs=1,
            )
            fake = {
                "tokens": [1, 2],
                "content": r"</think>\boxed{1200}",
                "stop_type": "eos",
            }
            with (
                patch("transformers.AutoTokenizer.from_pretrained") as tokenizer,
                patch(
                    "study.urlopen",
                    side_effect=lambda *_a, **_k: io.BytesIO(
                        b'{"model_alias":"original"}'
                    ),
                ),
                patch("study.post", return_value=fake) as inference,
            ):
                tokenizer.return_value.apply_chat_template.return_value = (
                    "question<think>\n"
                )
                generate(args)
                generate(args)
                generate(args)
                self.assertEqual(inference.call_count, 2)
                self.assertEqual([row["seed"] for row in read_jsonl(output)], [42, 123])
                args.tokens = 1024
                with self.assertRaisesRegex(ValueError, "Run design changed"):
                    generate(args)


if __name__ == "__main__":
    unittest.main()
