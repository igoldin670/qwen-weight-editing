"""Freeze, run, and score the long-budget replication of MIT's published edit."""

import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import isclose
from pathlib import Path
from statistics import median
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from study import normalized, post, read_jsonl, repeat_block

ARMS = ("original", "mit")
LAYER_ARMS = ("mit-layer15", "mit-layer19")
LAYER_CHECK_ARMS = ("mit", "mit-layer19")
LOOP_RESUME_CAP = 1024
EARLY_EDIT_CHECK_CAP = 8192
EARLY_EDIT_CHECK_ARMS = (*ARMS, "mit-direction-merged")
EARLY_EDIT_ARMS = (
    "early15",
    "early19",
    "early-both",
    "early-strength6",
    "early-phase6",
    "mit-strength1",
    "mit-strength6",
    "mit-columns-only",
    "mit-direction-only",
)
CAPS = (2048, 32768)
HYBRID_CAPS = (EARLY_EDIT_CHECK_CAP, CAPS[-1])
HYBRID_DESIGN = Path("data/hybrid-confirmation-design.json")
HYBRID_PILOT = Path("data/early-loop-edit-results.json")
SLOT_CONTEXT = 34816
SEED = 0
CONFIRMATION_SEEDS = (0, 42)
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
    two_seeds = args.confirmation or args.hybrid_confirmation
    per_dataset = 2 if args.early_edit_check else 4 if two_seeds else 8
    salt = "mit-confirmation-v1" if args.confirmation else "mit-mini-v1"
    selection = "Eight per benchmark, ordered by SHA-256 of mit-mini-v1 plus case ID, excluding previously used question text"
    sources, questions = {}, []
    source_rows = {}
    for dataset, revision in SOURCES.items():
        path = args.sources / f"{dataset}-test.jsonl"
        sources[dataset] = {"revision": revision, "sha256": sha(path.read_bytes())}
        source_rows[dataset] = read_jsonl(path)
    prior_designs = []
    if two_seeds or args.layer_check or args.early_edit_check:
        prior_designs.append("mit-replication-design.json")
        selection = "Four per benchmark, ordered by SHA-256 of mit-confirmation-v1 plus case ID, excluding all previously used question text"
    if args.layer_check or args.early_edit_check or args.hybrid_confirmation:
        prior_designs.append("mit-confirmation-design.json")
        salt = "mit-layer-check-v1"
        selection = "Eight per benchmark, ordered by SHA-256 of mit-layer-check-v1 plus case ID, excluding all previously used question text"
    if args.early_edit_check or args.hybrid_confirmation:
        prior_designs.append("mit-layer-check-design.json")
        salt = "mit-direction-check-v1"
        selection = "Two per benchmark, ordered by SHA-256 of mit-direction-check-v1 plus case ID, excluding all previously used question text"
    prior_runs = [
        json.loads((Path("data") / name).read_text()) for name in prior_designs
    ]
    if args.hybrid_confirmation:
        prior_runs.append(
            json.loads(HYBRID_PILOT.read_text())["fresh_comparison"]["design"]
        )
        salt = "mit-direction-confirmation-v1"
        selection = "Four per benchmark, ordered by SHA-256 of mit-direction-confirmation-v1 plus case ID, excluding all previously used question text"
    for prior in prior_runs:
        if sources != prior["sources"]:
            raise ValueError("Follow-ups require the same pinned test splits")
        for case in prior["cases"]:
            dataset = case["dataset"]
            row = source_rows[dataset][case["index"]]
            excluded.add(
                normalized(row["question" if dataset == "gsm8k" else "problem"])
            )
    for dataset, rows in source_rows.items():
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
        candidates.sort(key=lambda case: sha(f"{salt}:{case['id']}".encode()))
        selected = []
        for case in candidates:
            key = normalized(case["question"])
            if key in excluded:
                continue
            excluded.add(key)
            selected.append(case)
            if len(selected) == per_dataset:
                break
        if len(selected) != per_dataset:
            raise ValueError(f"Too few eligible questions for {dataset}")
        questions.extend(selected)
    # Keep each two-question batch balanced across benchmarks.
    questions = [
        item
        for pair in zip(questions[:per_dataset], questions[per_dataset:], strict=True)
        for item in pair
    ]
    payload = json.dumps(questions, indent=2, ensure_ascii=False) + "\n"
    args.cases.parent.mkdir(parents=True, exist_ok=True)
    if args.cases.exists() and args.cases.read_text() != payload:
        raise ValueError("Refusing to change the frozen cases")
    args.cases.write_text(payload)
    dump(
        args.manifest,
        {
            "selection": selection,
            "sources": sources,
            "qwen_revision": QWEN_REVISION,
            "cases_sha256": sha(payload.encode()),
            "settings": {
                **POLICY,
                "n_predict": EARLY_EDIT_CHECK_CAP
                if args.early_edit_check
                else CAPS[-1],
            }
            | ({"seed": list(CONFIRMATION_SEEDS)} if two_seeds else {}),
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


def thinking_prompt(tokenizer, case):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": case["question"] + PROMPT_SUFFIX}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )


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
    cap = LOOP_RESUME_CAP if args.loop_resume else 96 if args.smoke else CAPS[-1]
    if args.early_edit_check:
        cap = EARLY_EDIT_CHECK_CAP
    settings = {**POLICY, "seed": args.seed, "n_predict": cap}
    manifest = {
        "cases_sha256": sha(args.cases.read_bytes()),
        "arm": args.arm,
        "artifact_sha256": args.artifact_sha,
        "slot_context": slot_ctx,
        "jobs": args.jobs,
        "gpu_layers": os.environ.get("STUDY_RUNTIME_GPU_LAYERS"),
        "settings": settings,
    }
    if adapter_sha := os.environ.get("STUDY_RUNTIME_ADAPTER_SHA"):
        with urlopen(args.url + "/lora-adapters", timeout=10) as response:
            adapters = json.load(response)
        if len(adapters) != 1 or adapters[0]["id"] != 0:
            raise ValueError("Expected exactly one usable inference adapter")
        settings["lora"] = [{"id": 0, "scale": 1.0}]
        manifest["adapter_sha256"] = adapter_sha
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
    tokenizer = (
        None
        if args.loop_resume
        else AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    )

    def complete(case):
        if args.loop_resume:
            encoded = case["prefix_ids"]
            prompt = json.dumps(encoded)
        else:
            prompt = thinking_prompt(tokenizer, case)
            if not prompt.endswith("<think>\n"):
                raise ValueError("Thinking-mode prompt was not enabled")
            encoded = post(
                args.url + "/tokenize",
                {"content": prompt, "add_special": True, "parse_special": True},
            )["tokens"]
        if len(encoded) + (cap if args.loop_resume else CAPS[-1]) > slot_ctx:
            raise ValueError("Prompt plus answer budget exceeds the slot context")
        payload = dict(settings, prompt=encoded, stream=True)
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
        if adapter_sha and result["sampler"].get("lora") != settings["lora"]:
            raise ValueError("Server did not report the requested adapter")
        result.update(
            id=case["id"],
            dataset=case["dataset"],
            seed=args.seed,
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


def check_sampler(row, seed=SEED, *, cap=CAPS[-1]):
    recorded = row["sampler"]
    if recorded["seed"] != seed or row["seed"] != seed:
        raise ValueError(f"Wrong sampling seed for {row['id']}")
    for key in (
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
    if recorded["n_predict"] != cap or row["prompt_tokens"] + cap > SLOT_CONTEXT:
        raise ValueError(f"Server changed the answer budget or context for {row['id']}")
    if row["stop"] not in {"eos", "limit"} or not 0 < row["n_tokens"] <= cap:
        raise ValueError(f"Unexpected stop record for {row['id']}")
    if row["stop"] == "limit" and row["n_tokens"] != cap:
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


def longest_repeat_tokens(tokens):
    """Measure the longest contiguous block of at least four identical copies."""
    longest = 0
    for width in range(6, min(128, len(tokens) // 4) + 1):
        span = width
        for earlier, later in zip(tokens, tokens[width:], strict=False):
            if earlier == later:
                span += 1
                if span > longest and span >= 4 * width and span % width == 0:
                    longest = span
            else:
                span = width
    return longest


def score_seed(
    runs,
    cases,
    cases_digest,
    tokenizer,
    seed,
    ablation=None,
    *,
    layer_check=False,
    hybrid_confirmation=False,
):
    answers, manifests = {}, {}
    artifacts = {
        filename: digest
        for digest, filename in (
            line.split()
            for line in Path("data/gguf-sha256.txt").read_text().splitlines()
        )
    }
    arms = ARMS
    caps = HYBRID_CAPS if hybrid_confirmation else CAPS
    if hybrid_confirmation:
        arms = EARLY_EDIT_CHECK_ARMS
        pilot = json.loads(HYBRID_PILOT.read_text())["fresh_comparison"]
        hybrid = arms[-1]
        artifacts[f"{hybrid}-f16.gguf"] = pilot["receipts"][hybrid]["artifact_sha256"]
    if layer_check:
        arms = LAYER_CHECK_ARMS
        audit = json.loads(Path("data/mit-layer-ablation-audit.json").read_text())
        artifacts["mit-layer19-f16.gguf"] = audit["mit-layer19"]["gguf_sha256"]
    if ablation:
        arms += LAYER_ARMS
        layer_artifacts = {
            filename: digest
            for digest, filename in (
                line.split()
                for line in (ablation / "gguf-sha256.txt").read_text().splitlines()
            )
        }
        if layer_artifacts.keys() != {f"{arm}-f16.gguf" for arm in LAYER_ARMS}:
            raise ValueError("Expected one verified GGUF checksum per single-layer arm")
        artifacts.update(layer_artifacts)
    for arm in arms:
        directory = ablation / runs.name if ablation and arm in LAYER_ARMS else runs
        path = directory / f"{arm}.jsonl"
        rows = read_jsonl(path)
        answers[arm] = {row["id"]: row for row in rows}
        meta = json.loads(path.with_suffix(".design.json").read_text())
        if set(answers[arm]) != set(cases) or len(rows) != len(cases):
            raise ValueError(f"Expected exactly {len(cases)} responses for {arm}")
        for row in rows:
            check_sampler(row, seed)
            prompt = thinking_prompt(tokenizer, cases[row["id"]])
            if row["prompt_sha256"] != sha(prompt.encode()):
                raise ValueError(f"Wrong prompt for {row['id']}")
            if hybrid_confirmation and (
                row["sampler"].get("lora")
                or row["prompt_tokens"]
                != len(tokenizer.encode(prompt, add_special_tokens=False))
            ):
                raise ValueError(f"Wrong hybrid generation context for {row['id']}")
        if (
            meta["arm"] != arm
            or meta["artifact_sha256"] != artifacts[f"{arm}-f16.gguf"]
            or meta["cases_sha256"] != cases_digest
            or meta["settings"] != {**POLICY, "seed": seed, "n_predict": CAPS[-1]}
            or (hybrid_confirmation and meta.get("adapter_sha256"))
        ):
            raise ValueError(f"Run receipt differs from the study protocol: {arm}")
        manifests[arm] = meta
    for key in ("jobs", "slot_context", "gpu_layers", "settings"):
        if any(manifests[arms[0]][key] != manifests[arm][key] for arm in arms[1:]):
            raise ValueError(f"Run configuration is not matched: {key}")
    pairs = []
    for case_id, case in cases.items():
        row = {"id": case_id, "dataset": case["dataset"]}
        for cap in caps:
            row[str(cap)] = {
                arm: score_at(
                    answers[arm][case_id],
                    case["expected"],
                    cap,
                    lambda tokens: tokenizer.decode(tokens, skip_special_tokens=False),
                )
                for arm in arms
            }
            if arms != ARMS:
                for arm in arms:
                    tokens = answers[arm][case_id]["tokens"][:cap]
                    row[str(cap)][arm]["longest_repeat_tokens"] = longest_repeat_tokens(
                        tokens
                    )
        pairs.append(row)
    return {
        "pairs": pairs,
        "counts": count_scores(pairs, arms, caps),
        "manifests": manifests,
    }


def count_scores(pairs, arms=ARMS, caps=CAPS):
    counts = {}
    for cap in map(str, caps):
        counts[cap] = {}
        for dataset in ("all", *SOURCES):
            subset = [r for r in pairs if dataset == "all" or r["dataset"] == dataset]
            counts[cap][dataset] = {
                arm: {
                    metric: sum(row[cap][arm][metric] for row in subset)
                    for metric in ("correct", "capped", "repeated", "natural_end")
                }
                | {"n": len(subset)}
                for arm in arms
            }
            if arms != ARMS:
                for arm in arms:
                    counts[cap][dataset][arm]["median_longest_repeat_tokens"] = median(
                        row[cap][arm]["longest_repeat_tokens"] for row in subset
                    )
            if arms == EARLY_EDIT_CHECK_ARMS:
                for arm in arms:
                    counts[cap][dataset][arm]["sustained_loops"] = sum(
                        row[cap][arm]["longest_repeat_tokens"] >= 512 for row in subset
                    )
    return counts


def summarize(args):
    from transformers import AutoTokenizer

    raw_cases = args.cases.read_bytes()
    rows = json.loads(raw_cases)
    cases = {row["id"]: row for row in rows}
    two_seeds = args.confirmation or args.ablation or args.hybrid_confirmation
    expected = 8 if two_seeds else 16
    if (
        len(cases) != expected
        or len(rows) != expected
        or any(
            sum(row["dataset"] == dataset for row in cases.values()) != expected // 2
            for dataset in SOURCES
        )
    ):
        raise ValueError(
            f"Expected {expected} frozen questions across the two datasets"
        )
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    digest = sha(raw_cases)
    if two_seeds:
        design_path = (
            HYBRID_DESIGN
            if args.hybrid_confirmation
            else Path("data/mit-confirmation-design.json")
        )
        design = json.loads(design_path.read_text())
        if digest != design["cases_sha256"]:
            raise ValueError("Questions differ from the frozen confirmation design")
        by_seed = {
            str(seed): score_seed(
                args.runs / f"seed-{seed}",
                cases,
                digest,
                tokenizer,
                seed,
                args.ablation,
                hybrid_confirmation=args.hybrid_confirmation,
            )
            for seed in CONFIRMATION_SEEDS
        }
        receipts = [run["manifests"]["original"] for run in by_seed.values()]
        if any(
            receipts[0][key] != receipts[1][key]
            for key in ("jobs", "slot_context", "gpu_layers")
        ):
            raise ValueError("Run configuration differs across seeds")
        arms = (
            EARLY_EDIT_CHECK_ARMS
            if args.hybrid_confirmation
            else ((*ARMS, *LAYER_ARMS) if args.ablation else ARMS)
        )
        caps = HYBRID_CAPS if args.hybrid_confirmation else CAPS
        output = {
            "by_seed": by_seed,
            "counts": count_scores(
                [row for run in by_seed.values() for row in run["pairs"]],
                arms,
                caps,
            ),
        }
    else:
        if args.layer_check:
            design = json.loads(Path("data/mit-layer-check-design.json").read_text())
            if digest != design["cases_sha256"]:
                raise ValueError("Questions differ from the frozen layer-check design")
        output = score_seed(
            args.runs, cases, digest, tokenizer, SEED, layer_check=args.layer_check
        )
    dump(args.output, output)
    print(json.dumps(output["counts"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze_cmd = commands.add_parser("freeze")
    for name in ("sources", "reserved", "cases", "manifest"):
        freeze_cmd.add_argument(f"--{name}", type=Path, required=True)
    selection = freeze_cmd.add_mutually_exclusive_group()
    selection.add_argument("--confirmation", action="store_true")
    selection.add_argument("--layer-check", action="store_true")
    selection.add_argument("--early-edit-check", action="store_true")
    selection.add_argument("--hybrid-confirmation", action="store_true")
    run_cmd = commands.add_parser("run")
    for name in ("cases", "tokenizer", "output"):
        run_cmd.add_argument(f"--{name}", type=Path, required=True)
    for name in ("arm", "alias"):
        run_cmd.add_argument(
            f"--{name}",
            choices=(
                *EARLY_EDIT_CHECK_ARMS,
                *LAYER_ARMS,
                *EARLY_EDIT_ARMS,
                "manual-v2",
            ),
            required=True,
        )
    run_cmd.add_argument("--url", default="http://127.0.0.1:8099")
    run_cmd.add_argument("--artifact-sha", required=True)
    run_cmd.add_argument("--jobs", type=int, default=1)
    run_cmd.add_argument("--limit", type=int)
    run_cmd.add_argument("--seed", type=int, default=SEED)
    budget = run_cmd.add_mutually_exclusive_group()
    budget.add_argument("--smoke", action="store_true")
    budget.add_argument("--loop-resume", action="store_true")
    budget.add_argument("--early-edit-check", action="store_true")
    score_cmd = commands.add_parser("summarize")
    for name in ("runs", "cases", "tokenizer", "output"):
        score_cmd.add_argument(f"--{name}", type=Path, required=True)
    scoring = score_cmd.add_mutually_exclusive_group()
    scoring.add_argument("--confirmation", action="store_true")
    scoring.add_argument("--ablation", type=Path)
    scoring.add_argument("--layer-check", action="store_true")
    scoring.add_argument("--hybrid-confirmation", action="store_true")
    args = parser.parse_args()
    {"freeze": freeze, "run": run, "summarize": summarize}[args.command](args)


if __name__ == "__main__":
    main()
