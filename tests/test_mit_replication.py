import json
import unittest
from argparse import Namespace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mit_replication import (
    SLOT_CONTEXT,
    grade,
    last_boxed,
    longest_repeat_tokens,
    run,
    score_at,
    stream_reply,
)


def event(**values):
    return b"data: " + json.dumps(values).encode() + b"\n"


class MITReplicationTests(unittest.TestCase):
    def test_longest_repeat_counts_complete_contiguous_copies(self):
        short = list(range(6))
        long = list(range(10, 17))
        self.assertEqual(longest_repeat_tokens(short * 3), 0)
        self.assertEqual(
            longest_repeat_tokens(short * 4 + [99] + long * 5 + long[:4]), 35
        )
        self.assertEqual(longest_repeat_tokens(list(range(160)) * 4), 0)

    def test_mit_box_extraction(self):
        self.assertEqual(
            last_boxed(r"\boxed{12}</think> \boxed{\frac{2}{4}}"), r"\frac{2}{4}"
        )
        self.assertEqual(last_boxed(r"\fbox{12}"), "12")
        self.assertEqual(last_boxed(r"\boxed 12$"), "12")
        self.assertIsNone(last_boxed(r"\boxed{12} then \boxed{9"))

    def test_symbolic_equivalence(self):
        self.assertTrue(grade(r"\frac{1}{2}", r"\frac{2}{4}"))
        self.assertTrue(grade("90", r"\$90"))
        self.assertFalse(grade("2", None))

    def test_stream_collects_tokens_and_rejects_truncation(self):
        first = event(content="One", tokens=[1], stop=False)
        last = event(
            content=" two", tokens=[2], stop=True, tokens_predicted=2, stop_type="limit"
        )
        response = stream_reply([first, last], 2)
        self.assertEqual((response["text"], response["tokens"]), ("One two", [1, 2]))
        with self.assertRaisesRegex(ValueError, "before a final stop"):
            stream_reply([first], 2)
        with self.assertRaisesRegex(ValueError, "Incomplete response"):
            stream_reply(
                [
                    event(
                        stop=True, tokens_predicted=1, stop_type="limit", truncated=True
                    )
                ],
                2,
            )
        with self.assertRaisesRegex(ValueError, "Unexpected generated token count"):
            stream_reply([event(stop=True, tokens_predicted=1, stop_type="limit")], 2)

    def test_short_cap_scores_only_prefix_and_changes_stop(self):
        row = {
            "tokens": [1, 2, 3],
            "n_tokens": 3,
            "text": r"</think>\boxed{5}",
            "stop": "eos",
        }
        seen = []

        def decode(ids):
            seen.extend(ids)
            return r"consider \boxed{"

        short = score_at(row, "5", 2, decode)
        full = score_at(row, "5", 3, decode)
        self.assertEqual(seen, [1, 2])
        self.assertTrue(short["capped"])
        self.assertFalse(short["correct"])
        self.assertTrue(full["natural_end"])
        self.assertTrue(full["correct"])

    def test_resumes_one_pending_case_and_rejects_changed_checkpoint(self):
        with TemporaryDirectory() as tmp:
            cases, output = Path(tmp) / "cases.json", Path(tmp) / "output.jsonl"
            cases.write_text(
                json.dumps(
                    [
                        {
                            "id": str(i),
                            "dataset": "gsm8k",
                            "question": f"What is {i}+1?",
                        }
                        for i in (1, 2)
                    ]
                )
            )
            args = Namespace(
                alias="original",
                arm="original",
                cases=cases,
                url="http://localhost",
                artifact_sha="first",
                output=output,
                jobs=1,
                tokenizer=tmp,
                limit=1,
                smoke=True,
                loop_resume=False,
                early_edit_check=False,
                seed=42,
            )
            props = json.dumps(
                {
                    "model_alias": "original",
                    "default_generation_settings": {"n_ctx": SLOT_CONTEXT},
                }
            ).encode()
            completed = event(
                content="text",
                tokens=[1],
                stop=True,
                tokens_predicted=1,
                stop_type="eos",
            )

            def request(target, **_ignored):
                return BytesIO(props if isinstance(target, str) else completed)

            with (
                patch("mit_replication.urlopen", side_effect=request),
                patch("mit_replication.post", return_value={"tokens": [1, 2]}),
                patch("transformers.AutoTokenizer.from_pretrained") as tokenizer,
            ):
                tokenizer.return_value.apply_chat_template.return_value = (
                    "question<think>\n"
                )
                run(args)
                run(args)
                run(args)
                self.assertEqual(
                    [
                        json.loads(line)["id"]
                        for line in output.read_text().splitlines()
                    ],
                    ["1", "2"],
                )
                rows = [json.loads(line) for line in output.read_text().splitlines()]
                self.assertEqual([row["seed"] for row in rows], [42, 42])
                args.seed = 0
                with self.assertRaisesRegex(ValueError, "Run settings changed"):
                    run(args)
                args.seed = 42
                args.artifact_sha = "different"
                with self.assertRaisesRegex(ValueError, "Run settings changed"):
                    run(args)


if __name__ == "__main__":
    unittest.main()
