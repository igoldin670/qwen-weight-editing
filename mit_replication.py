"""Freeze, run, and score the long-budget replication of MIT's published edit."""

import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import isclose
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from study import normalized, post, read_jsonl, repeat_block

ARMS = ("original", "mit")
CAPS = (2048, 32768)
SLOT_CONTEXT = 34816
SEED = 0
QWEN_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
SOURCES = {
    "gsm8k": "3101c7d5072418e28b9008a6636bde82a006892c",
    "math500": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
}
POLICY = {
    "seed": SEED,
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "presence_penalty": 1.5,
    "repeat_last_n": SLOT_CONTEXT,
    "repeat_penalty": 1.0,
    "min_p": 0.0,
    "return_tokens": True,
    "cache_prompt": False,
}
PROMPT_SUFFIX = (
    "\nPlease reason step by step, and put your final answer within \\boxed{}."
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def freeze(args):
    old = [
        *json.loads(Path("data/development.json").read_text()),
        *json.loads(Path("data/evaluation.json").read_text()),
        *read_jsonl(args.reserved),
    ]
    excluded = {normalized(item["question"]) for item in old}
    sources, questions = {}, []
    for dataset, revision in SOURCES.items():
        path = args.sources / f"{dataset}-test.jsonl"
        sources[dataset] = {"revision": revision, "sha256": sha(path.read_bytes())}
        rows = read_jsonl(path)
        candidates = []
        for index, row in enumerate(rows):
            question = row["question"] if dataset == "gsm8k" else row["problem"]
            if normalized(question) in excluded:
                continue
            pair_id = (
                f"gsm8k/test/{index}"
                if dataset == "gsm8k"
                else f"math500/{row['unique_id']}"
            )
            expected = row["answer"].rsplit("####", 1)[-1].strip()
            if dataset == "gsm8k":
                expected = expected.replace(",", "")
            candidates.append(
                {
                    "id": pair_id,
                    "dataset": dataset,
                    "index": index,
                    "question": question,
                    "expected": expected,
                }
            )
        candidates.sort(key=lambda case: sha(f"mit-mini-v1:{case['id']}".encode()))
        selected = []
        for case in candidates:
            key = normalized(case["question"])
            if key in excluded:
                continue
            excluded.add(key)
            selected.append(case)
            if len(selected) == 8:
                break
        if len(selected) != 8:
            raise ValueError(f"Too few eligible questions for {dataset}")
        questions.extend(selected)
    # Keep each two-question batch balanced across benchmarks.
    questions = [
        item for pair in zip(questions[:8], questions[8:], strict=True) for item in pair
    ]
    payload = json.dumps(questions, indent=2, ensure_ascii=False) + "\n"
    args.cases.parent.mkdir(parents=True, exist_ok=True)
    if args.cases.exists() and args.cases.read_text() != payload:
        raise ValueError("Refusing to change the frozen cases")
    args.cases.write_text(payload)
    dump(
        args.manifest,
        {
            "selection": "Eight per benchmark, ordered by SHA-256 of mit-mini-v1 plus case ID, excluding previously used question text",
            "sources": sources,
            "qwen_revision": QWEN_REVISION,
            "cases_sha256": sha(payload.encode()),
            "settings": {**POLICY, "n_predict": CAPS[-1]},
            "cases": [
                {key: row[key] for key in ("id", "index", "dataset")}
                for row in questions
            ],
        },
    )


def stream_reply(events, expected_cap, label=None):
    tokens, chunks = [], []
    milestone = 4096
    for line in events:
        if not line.startswith(b"data:"):
            continue
        message = line[5:].strip()
        if message == b"[DONE]":
            break
        event = json.loads(message)
        if event.get("error"):
            raise RuntimeError(event["error"])
        tokens.extend(event.get("tokens", []))
        chunks.append(event.get("content", ""))
        if label and len(tokens) >= milestone:
            print(f"{label}: {len(tokens)}/{expected_cap} tokens", flush=True)
            milestone += 4096
        if event.get("stop"):
            count = event["tokens_predicted"]
            reason = event["stop_type"]
            if reason not in ("eos", "limit") or event.get("truncated"):
                raise ValueError(f"Incomplete response, stop_type={reason}")
            if (reason == "limit" and count != expected_cap) or count > expected_cap:
                raise ValueError(f"Unexpected generated token count: {count}")
            # EOS can be counted by llama.cpp without contributing printable content.
            if len(tokens) != count and not (
                reason == "eos" and len(tokens) == count - 1
            ):
                raise ValueError(f"Stream lost token IDs: {len(tokens)} of {count}")
            return {
                "text": "".join(chunks),
                "tokens": tokens,
                "n_tokens": count,
                "stop": reason,
                "timings": event.get("timings", {}),
                "sampler": event.get("generation_settings", {}),
            }
    raise ValueError("Stream ended before a final stop event")


def run(args):
    from transformers import AutoTokenizer

    if args.alias != args.arm:
        raise ValueError("Expected an explicit alias matching the checkpoint")
    cases = json.loads(args.cases.read_text())
    with urlopen(args.url + "/props", timeout=10) as response:
        props = json.load(response)
    slot_ctx = props["default_generation_settings"]["n_ctx"]
    if props["model_alias"] != args.arm or slot_ctx < SLOT_CONTEXT:
        raise ValueError(
            f"Wrong model alias or context size: {props['model_alias']}, {slot_ctx}"
        )
    cap = 96 if args.smoke else CAPS[-1]
    manifest = {
        "cases_sha256": sha(args.cases.read_bytes()),
        "arm": args.arm,
        "artifact_sha256": args.artifact_sha,
        "slot_context": slot_ctx,
        "jobs": args.jobs,
        "gpu_layers": os.environ.get("STUDY_RUNTIME_GPU_LAYERS"),
        "settings": {**POLICY, "n_predict": cap},
    }
    sidecar = args.output.with_suffix(".design.json")
    if sidecar.exists() and json.loads(sidecar.read_text()) != manifest:
        raise ValueError("Run settings changed")
    if args.output.exists() and not sidecar.exists():
        raise ValueError("Existing responses have no design receipt")
    dump(sidecar, manifest)
    old = read_jsonl(args.output) if args.output.is_file() else []
    done = {row["id"] for row in old}
    if len(done) != len(old) or not done <= {row["id"] for row in cases}:
        raise ValueError("Duplicate or unexpected case IDs in the run")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)

    def complete(case):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": case["question"] + PROMPT_SUFFIX}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        if not prompt.endswith("<think>\n"):
            raise ValueError("Thinking-mode prompt was not enabled")
        encoded = post(
            args.url + "/tokenize",
            {"content": prompt, "add_special": True, "parse_special": True},
        )["tokens"]
        if len(encoded) + CAPS[-1] > slot_ctx:
            raise ValueError("Prompt plus full answer budget exceeds the slot context")
        payload = dict(POLICY, prompt=encoded, stream=True, n_predict=cap)
        request = Request(
            args.url + "/completion",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=180) as stream:
                result = stream_reply(stream, cap, label=f"{args.arm} {case['id']}")
        except HTTPError as error:
            raise RuntimeError(error.read().decode()) from error
        result.update(
            id=case["id"],
            dataset=case["dataset"],
            seed=SEED,
            prompt_sha256=sha(prompt.encode()),
            prompt_tokens=len(encoded),
        )
        return result

    todo = [case for case in cases if case["id"] not in done]
    if args.limit is not None:
        todo = todo[: args.limit]
    failures = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        operations = {pool.submit(complete, case): case["id"] for case in todo}
        for operation in as_completed(operations):
            try:
                row = operation.result()
            except (ValueError, OSError, RuntimeError, KeyError) as error:
                failures.append({"id": operations[operation], "error": str(error)})
                continue
            with args.output.open("a") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(row["id"], row["stop"], row["n_tokens"], flush=True)
    if failures:
        dump(args.output.with_suffix(".errors.json"), failures)
        raise RuntimeError(
            f"{len(failures)} incomplete responses. Resume after checking the error log."
        )


def last_boxed(text):
    final = text.rsplit("</think>", 1)[-1]
    index = final.rfind(r"\boxed")
    if index == -1:
        index = final.rfind(r"\fbox")
    if index == -1:
        return None
    content = final[index + (6 if final[index:].startswith(r"\boxed") else 5) :]
    stripped = content.lstrip()
    if stripped.startswith("{"):
        depth = 0
        for end, character in enumerate(stripped):
            depth += (character == "{") - (character == "}")
            if depth == 0:
                return stripped[1:end].strip() or None
    elif content.startswith(" ") and final[index:].startswith(r"\boxed"):
        return stripped.split("$", 1)[0].split("\n", 1)[0].strip() or None
    return None


def grade(gold, prediction):
    from math_verify import parse, verify

    if prediction is None:
        return False
    expected = parse(r"\boxed{" + gold + "}", parsing_timeout=5)
    actual = parse(r"\boxed{" + prediction + "}", parsing_timeout=5)
    return bool(expected and actual and verify(expected, actual, timeout_seconds=5))


def check_sampler(row):
    recorded = row["sampler"]
    for key in (
        "seed",
        "temperature",
        "top_p",
        "top_k",
        "repeat_last_n",
        "presence_penalty",
        "repeat_penalty",
        "min_p",
    ):
        if not isclose(recorded[key], POLICY[key], rel_tol=1e-6, abs_tol=1e-7):
            raise ValueError(f"Server changed {key} for {row['id']}")
    if (
        recorded["n_predict"] != CAPS[-1]
        or row["prompt_tokens"] + CAPS[-1] > SLOT_CONTEXT
    ):
        raise ValueError(f"Server changed the answer budget or context for {row['id']}")
    if row["stop"] not in {"eos", "limit"} or not 0 < row["n_tokens"] <= CAPS[-1]:
        raise ValueError(f"Unexpected stop record for {row['id']}")
    if row["stop"] == "limit" and row["n_tokens"] != CAPS[-1]:
        raise ValueError(f"Early token limit for {row['id']}")


def score_at(row, expected, cap, decode):
    shorter = row["n_tokens"] > cap
    tokens = row["tokens"][:cap]
    text = decode(tokens) if shorter else row["text"]
    prediction = last_boxed(text)
    # Keep exact repetition independent of whether a response hit the token cap.
    phrases = {}
    for phrase in re.split(r"\n+|(?<=[.!?])\s+", text):
        phrase = normalized(phrase)
        if len(phrase.split()) >= 5:
            phrases[phrase] = phrases.get(phrase, 0) + 1
    repeated = max(phrases.values(), default=0) >= 3 or repeat_block(tokens) is not None
    correct = grade(expected, prediction)
    return {
        "correct": correct,
        "capped": shorter or row["stop"] == "limit",
        "repeated": repeated,
        "n_tokens": min(cap, row["n_tokens"]),
        "boxed": prediction,
        "natural_end": not shorter and row["stop"] == "eos",
    }


def summarize(args):
    from transformers import AutoTokenizer

    cases = {row["id"]: row for row in json.loads(args.cases.read_text())}
    if len(cases) != 16:
        raise ValueError("Expected all 16 frozen questions")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    answers, manifests = {}, {}
    artifacts = {
        filename: digest
        for digest, filename in (
            line.split()
            for line in Path("data/gguf-sha256.txt").read_text().splitlines()
        )
    }
    for arm in ARMS:
        path = args.runs / f"{arm}.jsonl"
        rows = read_jsonl(path)
        answers[arm] = {row["id"]: row for row in rows}
        meta = json.loads(path.with_suffix(".design.json").read_text())
        if set(answers[arm]) != set(cases) or len(rows) != len(cases):
            raise ValueError(f"Expected exactly 16 completed responses for {arm}")
        for row in rows:
            check_sampler(row)
        if (
            meta["arm"] != arm
            or meta["artifact_sha256"] != artifacts[f"{arm}-f16.gguf"]
            or meta["cases_sha256"] != sha(args.cases.read_bytes())
            or meta["settings"] != {**POLICY, "n_predict": CAPS[-1]}
        ):
            raise ValueError(f"Run receipt differs from the study protocol: {arm}")
        manifests[arm] = meta
    for key in ("jobs", "slot_context", "gpu_layers", "settings"):
        if manifests["original"][key] != manifests["mit"][key]:
            raise ValueError(f"Run configuration is not matched: {key}")
    output = {"pairs": [], "counts": {}, "manifests": manifests}
    for case_id, case in cases.items():
        before, after = (answers[arm][case_id] for arm in ARMS)
        if (
            before["prompt_sha256"] != after["prompt_sha256"]
            or before["seed"] != after["seed"]
        ):
            raise ValueError(f"Prompt or seed differs for {case_id}")
        row = {"id": case_id, "dataset": case["dataset"]}
        for cap in CAPS:
            row[str(cap)] = {
                arm: score_at(
                    answers[arm][case_id],
                    case["expected"],
                    cap,
                    lambda tokens: tokenizer.decode(tokens, skip_special_tokens=False),
                )
                for arm in ARMS
            }
        output["pairs"].append(row)
    for cap in map(str, CAPS):
        output["counts"][cap] = {}
        for dataset in ("all", *SOURCES):
            subset = [
                r
                for r in output["pairs"]
                if dataset == "all" or r["dataset"] == dataset
            ]
            output["counts"][cap][dataset] = {
                arm: {
                    metric: sum(row[cap][arm][metric] for row in subset)
                    for metric in ("correct", "capped", "repeated", "natural_end")
                }
                | {"n": len(subset)}
                for arm in ARMS
            }
    dump(args.output, output)
    print(json.dumps(output["counts"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze_cmd = commands.add_parser("freeze")
    for name in ("sources", "reserved", "cases", "manifest"):
        freeze_cmd.add_argument(f"--{name}", type=Path, required=True)
    run_cmd = commands.add_parser("run")
    for name in ("cases", "tokenizer", "output"):
        run_cmd.add_argument(f"--{name}", type=Path, required=True)
    for name in ("arm", "alias"):
        run_cmd.add_argument(f"--{name}", choices=ARMS, required=True)
    run_cmd.add_argument("--url", default="http://127.0.0.1:8099")
    run_cmd.add_argument("--artifact-sha", required=True)
    run_cmd.add_argument("--jobs", type=int, default=1)
    run_cmd.add_argument("--limit", type=int)
    run_cmd.add_argument("--smoke", action="store_true")
    score_cmd = commands.add_parser("summarize")
    for name in ("runs", "cases", "tokenizer", "output"):
        score_cmd.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    {"freeze": freeze, "run": run, "summarize": summarize}[args.command](args)


if __name__ == "__main__":
    main()
