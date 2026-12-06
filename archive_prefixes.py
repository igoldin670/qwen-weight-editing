"""Extract development-only forced prefixes from the older distillation study."""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from study import repeat_block


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    development = {
        row["id"] for row in json.loads(Path("data/development.json").read_text())
    }
    samples = []
    for file in ("mixed_step12_greedy.json", "sft03_greedy.json"):
        rows = json.loads((args.archive / file).read_text())["rows"]
        for row in rows:
            if row["example_id"] not in development:
                continue
            tokens = tokenizer.encode(row["response_text"], add_special_tokens=False)
            block = repeat_block(tokens)
            if file == "mixed_step12_greedy.json":
                if not block:
                    continue
            elif block or not row["ended_with_eos"]:
                continue
            prompt = tokenizer.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": row["question"]
                        + "\nPlease reason step by step, and put your final answer within \\boxed{}.",
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            samples.append(
                {
                    "id": row["example_id"],
                    "prompt": prompt,
                    "tokens": tokens,
                    "stop": "limit" if row["hit_token_limit"] else "eos",
                    "repeat_block": block,
                    "repeated": bool(block),
                    "archive": file,
                }
            )
    args.output.write_text("".join(json.dumps(row) + "\n" for row in samples))


if __name__ == "__main__":
    main()
