"""Map repeated 16-token windows in the first long-budget replication."""

import argparse
import json
import re
from itertools import groupby
from pathlib import Path

from tokenizers import Tokenizer

DATA = Path(__file__).resolve().parents[1] / "data"
EXAMPLE = "math500/test/algebra/2735.json"


def run_lengths(tokens):
    # The union of later occurrences counts overlapping windows only once.
    seen = set()
    mask = bytearray(len(tokens))
    for start in range(len(tokens) - 15):
        window = tuple(tokens[start : start + 16])
        if window in seen:
            mask[start : start + 16] = b"\x01" * 16
        seen.add(window)
    return [sum(1 for _ in run) for _, run in groupby(mask)]


def excerpts(tokenizer, original, patched, fraction):
    ids = original["tokens"]
    text = original["text"]
    expression = r"\frac{4+6a}{5}-\frac{1+3a}{4}"
    doubt = "Wait, let me double check the arithmetic."
    line = "Wait, $4+6a$ is $4+6a$."
    ending = patched["text"].strip().splitlines()[-4:]
    if (
        tokenizer.decode(ids) != text
        or original["prompt_sha256"] != patched["prompt_sha256"]
        or not text.index(expression) < text.index(fraction) < text.index(doubt) < text.index(line)
        or ending[-1] != rf"\boxed{{{fraction}}}"
    ):
        raise ValueError("Check the algebra excerpts")
    # Find the first decoded prefix containing the complete fraction.
    low, high = 0, len(ids)
    while high - low > 1:
        mid = (low + high) // 2
        if fraction in tokenizer.decode(ids[:mid]):
            high = mid
        else:
            low = mid
    return {
        "id": EXAMPLE,
        "expression": expression,
        "fraction": fraction,
        "fraction_complete_at_token": high,
        "doubt": doubt,
        "line": line,
        "occurrences": text.count(line),
        "ending": ending,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("original", type=Path)
    args = parser.parse_args()
    scores = json.loads((DATA / "mit-replication-results.json").read_text())
    pairs = {row["id"]: row["32768"] for row in scores["pairs"]}
    runs = {key: {} for key in pairs}
    example = {}
    for arm in ("original", "mit"):
        with (args.runs / f"{arm}.jsonl").open() as stream:
            for row in map(json.loads, stream):
                key = row["id"]
                score = pairs[key][arm]
                if (
                    arm in runs[key]
                    or row["seed"] != 0
                    or len(row["tokens"]) != score["n_tokens"]
                    or (row["stop"] == "eos") != score["natural_end"]
                ):
                    raise ValueError(f"Unexpected replication stream for {arm}, {key}")
                runs[key][arm] = run_lengths(row["tokens"])
                if key == EXAMPLE:
                    example[arm] = row
    if any(len(pair) != 2 for pair in runs.values()) or len(pairs) != 16:
        raise ValueError("Expected 16 matched pairs")
    tokenizer = Tokenizer.from_file(str(args.original / "tokenizer.json"))
    case = excerpts(tokenizer, example["original"], example["mit"], pairs[EXAMPLE]["mit"]["boxed"])
    result = {"window": 16, "example": case, "alternating_new_repeat_lengths": runs}
    # Keep each sequence on one line so the 16 pairs are easy to find.
    data = re.sub(r"\[[\d,\s]+\]", lambda m: " ".join(m[0].split()), json.dumps(result, indent=2))
    (DATA / "repeat-map.json").write_text(data + "\n")


if __name__ == "__main__":
    main()
