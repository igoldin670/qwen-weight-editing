"""Freeze and score matched continuations from four established Qwen loops."""

import argparse
import json
from pathlib import Path

from mit_replication import (
    LOOP_RESUME_CAP,
    POLICY,
    check_sampler,
    dump,
    grade,
    last_boxed,
    longest_repeat_tokens,
    sha,
    thinking_prompt,
)
from study import read_jsonl

ARMS = ("original", "manual-v2", "mit")
COPIES = 4


def freeze(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    end_thinking = tokenizer.convert_tokens_to_ids("</think>")
    replay = json.loads(Path("data/manual-loop-edit-v2-results.json").read_text())
    checksums = {
        name: digest
        for digest, name in map(
            str.split, Path("data/gguf-sha256.txt").read_text().splitlines()
        )
    }
    cases = []
    for saved in replay["cases"]["verify"]:
        if "repeat" not in saved:
            continue
        archive = args.runs / saved["archive"]
        raw_cases = (archive.parent / "cases.json").read_bytes()
        (source,) = [
            case for case in json.loads(raw_cases) if case["id"] == saved["id"]
        ]
        (row,) = [
            row
            for row in read_jsonl(archive / "original.jsonl")
            if row["id"] == saved["id"]
        ]
        receipt = json.loads((archive / "original.design.json").read_text())
        if (
            receipt["cases_sha256"] != sha(raw_cases)
            or receipt["artifact_sha256"] != checksums["original-f16.gguf"]
        ):
            raise ValueError(f"Wrong archive provenance for {row['id']}")
        check_sampler(row, saved["seed"])
        prompt = thinking_prompt(tokenizer, source)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if (
            sha(prompt.encode()) != row["prompt_sha256"]
            or len(prompt_ids) != row["prompt_tokens"]
        ):
            raise ValueError(f"Prompt token alignment failed for {row['id']}")
        start, stop = saved["first"], saved["repeat"]
        block = row["tokens"][start:stop]
        cut = start + COPIES * len(block)
        if not 6 <= len(block) <= 128 or row["tokens"][start:cut] != block * COPIES:
            raise ValueError(f"Archived loop does not match {row['id']}")
        if end_thinking in row["tokens"][:cut]:
            raise ValueError(f"Archived prefix already ended thinking for {row['id']}")
        cases.append(
            {
                "id": row["id"],
                "dataset": source["dataset"],
                "expected": source["expected"],
                "prefix_ids": prompt_ids + row["tokens"][:cut],
                "block": block,
            }
        )
    if len(cases) != 4 or len({case["id"] for case in cases}) != 4:
        raise ValueError("Expected four distinct saved loop cases")
    payload = json.dumps(cases, indent=2, ensure_ascii=False) + "\n"
    if args.cases.exists() and args.cases.read_text() != payload:
        raise ValueError("Saved loop cases changed")
    args.cases.parent.mkdir(parents=True, exist_ok=True)
    args.cases.write_text(payload)
    dump(
        args.design,
        {
            "prefixes_sha256": sha(payload.encode()),
            "arm_sha256": {
                "original": checksums["original-f16.gguf"],
                "manual-v2": args.manual_sha,
                "mit": checksums["mit-f16.gguf"],
            },
            "settings": {**POLICY, "n_predict": LOOP_RESUME_CAP},
            "copied_blocks_in_prefix": COPIES,
            "frozen_cases": [
                {
                    "id": case["id"],
                    "prefix_tokens": len(case["prefix_ids"]),
                    "block_tokens": len(case["block"]),
                }
                for case in cases
            ],
        },
    )


def continuation_measures(row, case):
    tokens, block = row["tokens"], case["block"]
    leading = next(
        (i for i, token in enumerate(tokens) if token != block[i % len(block)]),
        len(tokens),
    )
    repeated = block * COPIES
    same_loop = any(
        tokens[i : i + len(repeated)] == repeated
        for i in range(len(tokens) - len(repeated) + 1)
    )
    left_thinking = "</think>" in row["text"]
    answer = last_boxed(row["text"]) if left_thinking else None
    return {
        "initial_copy_tokens": leading,
        "same_loop_returned": same_loop,
        "longest_repeat_tokens": longest_repeat_tokens(tokens),
        "left_thinking": left_thinking,
        "finished": row["stop"] == "eos",
        "correct_boxed_answer": grade(case["expected"], answer),
        "generated_tokens": row["n_tokens"],
    }


def summarize(args):
    data = args.cases.read_bytes()
    design = json.loads(args.design.read_text())
    settings = {**POLICY, "n_predict": LOOP_RESUME_CAP}
    if design["prefixes_sha256"] != sha(data) or design["settings"] != settings:
        raise ValueError("Saved loop design does not match this run")
    cases = {case["id"]: case for case in json.loads(data)}
    scores, receipts, original_tokens = {}, {}, {}
    for arm in ARMS:
        run = args.output.parent / f"{arm}.jsonl"
        rows = read_jsonl(run)
        if len(rows) != 4 or {row["id"] for row in rows} != cases.keys():
            raise ValueError(f"Expected four completed continuations for {arm}")
        receipt = json.loads(run.with_suffix(".design.json").read_text())
        if (
            receipt["cases_sha256"],
            receipt["artifact_sha256"],
            receipt["arm"],
            receipt["settings"],
        ) != (sha(data), design["arm_sha256"][arm], arm, settings):
            raise ValueError(f"Wrong generation receipt for {arm}")
        receipts[arm] = receipt
        scores[arm] = {}
        for row in rows:
            case = cases[row["id"]]
            check_sampler(row, cap=LOOP_RESUME_CAP)
            if row["prompt_sha256"] != sha(
                json.dumps(case["prefix_ids"]).encode()
            ) or row["prompt_tokens"] != len(case["prefix_ids"]):
                raise ValueError(f"Wrong prefix for {row['id']} on {arm}")
            measures = continuation_measures(row, case)
            if arm == "original":
                original_tokens[row["id"]] = row["tokens"]
            else:
                measures["same_tokens_as_original"] = (
                    row["tokens"] == original_tokens[row["id"]]
                )
            scores[arm][row["id"]] = measures
    if (
        len(
            {
                (row["jobs"], row["slot_context"], row["gpu_layers"])
                for row in receipts.values()
            }
        )
        != 1
    ):
        raise ValueError("Runtime layout differed across checkpoints")
    dump(
        args.output,
        {"cases": design["frozen_cases"], "scores": scores, "receipts": receipts},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("freeze", "summarize"):
        sub = commands.add_parser(command)
        for name in ("cases", "design"):
            sub.add_argument(f"--{name}", type=Path, required=True)
        if command == "freeze":
            sub.add_argument("--runs", type=Path, required=True)
            sub.add_argument("--tokenizer", type=Path, required=True)
            sub.add_argument("--manual-sha", required=True)
        else:
            sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"freeze": freeze, "summarize": summarize}[args.command](args)
