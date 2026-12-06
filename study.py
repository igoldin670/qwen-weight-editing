"""Freeze prompts and run resumable, paired Qwen generations on llama.cpp."""

import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal
from pathlib import Path
from urllib.request import Request, urlopen

MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
POLICY = {
    "n_predict": 2048,
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "presence_penalty": 1.5,
    "repeat_penalty": 1.0,
    "min_p": 0.0,
    "return_tokens": True,
}
SEEDS = (42, 123)
ARMS = ("original", "sol", "mit", "thinking-off")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def normalized(text):
    return " ".join(text.lower().split())


def math_case(identifier, row):
    return {
        "id": identifier,
        "kind": "math",
        "question": row["question"],
        "expected": row["answer"].split("####")[-1].strip(),
    }


def nonmath_case(split, index):
    roots = ("alder", "birch", "cedar", "fir", "maple", "pine", "spruce", "willow")
    words = [f"{roots[(index + i) % 8]}{i:02}" for i in range(24)]
    random.Random(7300 + index + (100 if split == "eval" else 0)).shuffle(words)
    if split == "eval":
        words = ["oak-" + word for word in words]
    if index < 4:
        question = "Sort these labels alphabetically and return every label exactly once as a JSON array: "
        expected = sorted(words)
    else:
        question = "Return every label whose numeric suffix ends in 1 or 4, in the given order, as a JSON array: "
        expected = [word for word in words if word[-1] in "14"]
    return {
        "id": f"{split}-labels-{index}",
        "kind": "labels",
        "question": question + ", ".join(words),
        "expected": expected,
    }


def freeze(args):
    archive = Path("results/nov28_decoding_amarel_64659832/run")
    project = args.opd
    original = json.loads((project / archive / "design.json").read_text())
    ids = set(original["validation_groups"]["nov28_newly_capped"])
    rows = json.loads((project / archive / "mixed_step12_greedy.json").read_text())[
        "rows"
    ]
    legacy = [
        {
            "id": row["example_id"],
            "kind": "math",
            "question": row["question"],
            "expected": str(row["expected_answer"]),
        }
        for row in rows
        if row["example_id"] in ids
    ]
    assert len(legacy) == 14
    train = read_jsonl(args.sources / "gsm8k-train.jsonl")
    test = read_jsonl(args.sources / "gsm8k-test.jsonl")
    reserved_path = (
        "notebooks/assets/02_baseline_evaluation/recorded_run/responses.jsonl"
    )
    reserved = read_jsonl(project / reserved_path)
    excluded = {normalized(r["question"]) for r in legacy + reserved}
    pool = sorted(
        enumerate(train), key=lambda item: (-len(item[1]["answer"]), item[0])
    )[:200]
    training = [
        math_case(f"gsm8k/train/{i}", r)
        for i, r in pool
        if normalized(r["question"]) not in excluded
    ]
    development = legacy + random.Random(42).sample(training, 8)
    excluded.update(normalized(row["question"]) for row in development)
    test_pool = [
        math_case(f"gsm8k/test/{i}", row)
        for i, row in enumerate(test)
        if normalized(row["question"]) not in excluded
    ]
    evaluation = random.Random(42).sample(test_pool, 24)
    development += [nonmath_case("dev", i) for i in range(8)]
    evaluation += [nonmath_case("eval", i) for i in range(8)]
    assert len({normalized(row["question"]) for row in development + evaluation}) == 62
    args.out.mkdir(parents=True, exist_ok=True)
    for split, values in (("development", development), ("evaluation", evaluation)):
        output = args.out / f"{split}.json"
        content = json.dumps(values, indent=2) + "\n"
        if output.exists():
            if output.read_text() != content:
                raise ValueError(f"Frozen split mismatch: {output}")
        else:
            output.write_text(content)
        print(
            split, len(values), hashlib.sha256(content.encode()).hexdigest(), flush=True
        )


def repeat_block(tokens):
    for start in range(len(tokens)):
        for width in range(6, min(128, (len(tokens) - start) // 4) + 1):
            if tokens[start] != tokens[start + width]:
                continue
            if tokens[start : start + width] * 4 == tokens[start : start + width * 4]:
                return {"start": start, "width": width}
    return None


def score(case, text, tokens, *, thinking=True):
    phrases = [normalized(s) for s in re.split(r"\n+|(?<=[.!?])\s+", text)]
    counts = Counter(s for s in phrases if len(s.split()) >= 5)
    repeated_line = next(
        (phrase for phrase, count in counts.most_common(1) if count >= 3), None
    )
    block = repeat_block(tokens)
    final = text.rsplit("</think>", 1)[-1].strip()
    if thinking and "</think>" not in text:
        correct = False
    elif case["kind"] == "math":
        boxed = final.rsplit(r"\boxed{", 1)
        match = (
            re.match(
                r"\s*(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*\}",
                boxed[-1],
            )
            if len(boxed) == 2
            else None
        )
        correct = match is not None and Decimal(match[1].replace(",", "")) == Decimal(
            case["expected"].replace(",", "")
        )
    else:
        arrays = re.findall(r"\[[^\[\]]*\]", final)
        try:
            correct = bool(arrays) and json.loads(arrays[-1]) == case["expected"]
        except json.JSONDecodeError:
            correct = False
    return {
        "repeated": bool(block or repeated_line),
        "repeat_block": block,
        "repeated_line": repeated_line,
        "correct": correct,
    }


def post(url, data):
    request = Request(
        url,
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=900) as response:
        return json.load(response)


def generate(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    cases = json.loads(args.cases.read_text())[: args.limit]
    policy = dict(POLICY, n_predict=args.tokens)
    if args.greedy:
        policy.update(temperature=0.0, presence_penalty=0.0)
    seeds = tuple(args.seed) if args.seed else SEEDS
    with urlopen(args.url + "/props", timeout=10) as response:
        server = json.load(response)
    if server.get("model_alias") != args.alias:
        raise ValueError(
            f"Expected server alias {args.alias}, got {server.get('model_alias')}"
        )
    if args.arm == "thinking-off" and args.alias != "original":
        raise ValueError("The thinking-off comparison uses the original artifact")
    if args.arm not in ("thinking-off", args.alias):
        raise ValueError("The server alias must identify the requested weights")
    design = {
        "cases_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
        "policy": policy,
        "arm": args.arm,
        "artifact": args.artifact_sha,
        "server_alias": args.alias,
        "seeds": seeds,
        "limit": args.limit,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sidecar = args.output.with_suffix(".design.json")
    manifest = json.dumps(design, indent=2) + "\n"
    if sidecar.exists() and sidecar.read_text() != manifest:
        raise ValueError(f"Run design changed: {sidecar}")
    if args.output.exists() and not sidecar.exists():
        raise ValueError("Existing responses have no run design")
    sidecar.write_text(manifest)
    completed = read_jsonl(args.output) if args.output.exists() else []
    done = {(row["id"], row["seed"]) for row in completed}
    if len(done) != len(completed):
        raise ValueError("Duplicate prompts in output")

    def answer(task):
        case, seed = task
        suffix = (
            "Please reason step by step, and put your final answer within \\boxed{}."
            if case["kind"] == "math"
            else "Give the requested array in your final answer."
        )
        thinking = args.arm != "thinking-off"
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": case["question"] + "\n" + suffix}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        assert prompt.endswith("<think>\n" if thinking else "<think>\n\n</think>\n\n")
        start = time.monotonic()
        response = post(
            args.url + "/completion",
            dict(policy, prompt=prompt, seed=seed, cache_prompt=False),
        )
        tokens, text = response["tokens"], response["content"]
        stop = response["stop_type"]
        if response.get("truncated") or stop not in ("eos", "limit"):
            raise ValueError(
                f"Invalid or incomplete generation: {case['id']} {seed} {stop}"
            )
        return {
            "id": case["id"],
            "seed": seed,
            "kind": case["kind"],
            "prompt": prompt,
            "text": text,
            "tokens": tokens,
            "stop": stop,
            "seconds": round(time.monotonic() - start, 3),
            **score(case, text, tokens, thinking=thinking),
        }

    tasks = [
        (case, seed)
        for case in cases
        for seed in seeds
        if (case["id"], seed) not in done
    ]
    if args.chunk is not None:
        tasks = tasks[: args.chunk]
    failures = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        pending = {pool.submit(answer, task): task for task in tasks}
        for future in as_completed(pending):
            try:
                result = future.result()
            except (OSError, ValueError, KeyError) as error:
                case, seed = pending[future]
                failures.append({"id": case["id"], "seed": seed, "error": str(error)})
                continue
            with args.output.open("a") as stream:
                stream.write(json.dumps(result) + "\n")
            print(
                result["id"],
                result["seed"],
                result["stop"],
                "repeat" if result["repeated"] else "",
                "correct" if result["correct"] else "",
                flush=True,
            )
    if failures:
        args.output.with_suffix(".errors.json").write_text(
            json.dumps(failures, indent=2) + "\n"
        )
        raise SystemExit(
            f"{len(failures)} responses failed. See the error file before resuming."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser("freeze")
    split.add_argument("--opd", type=Path, required=True)
    split.add_argument("--sources", type=Path, required=True)
    split.add_argument("--out", type=Path, required=True)
    run = commands.add_parser("run")
    run.add_argument("--url", default="http://127.0.0.1:8099")
    run.add_argument("--tokenizer", type=Path, required=True)
    run.add_argument("--cases", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--arm", choices=ARMS, required=True)
    run.add_argument("--alias", choices=ARMS[:3], required=True)
    run.add_argument("--artifact-sha", required=True)
    run.add_argument("--limit", type=int)
    run.add_argument("--tokens", type=int, default=POLICY["n_predict"])
    run.add_argument("--seed", type=int, action="append")
    run.add_argument("--jobs", type=int, default=1)
    run.add_argument(
        "--chunk", type=int, help="Resume up to this many pending generations"
    )
    run.add_argument(
        "--greedy", action="store_true", help="Development-only loop stress test"
    )
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args)
    else:
        generate(args)


if __name__ == "__main__":
    main()
