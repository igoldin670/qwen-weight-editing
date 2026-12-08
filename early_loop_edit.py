"""Try reversible, untrained rank-one edits in Qwen layers 15 and 19."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from edit import digest, projection, weight_name
from mit_replication import (
    EARLY_EDIT_ARMS,
    EARLY_EDIT_CHECK_ARMS,
    EARLY_EDIT_CHECK_CAP,
    LOOP_RESUME_CAP,
    POLICY,
    check_sampler,
    dump,
    grade,
    last_boxed,
    longest_repeat_tokens,
    score_at,
    sha,
    thinking_prompt,
)
from replay_weight_edit import ARCHIVES, repeat_window
from resume_loops import COPIES, continuation_measures
from study import read_jsonl

LAYERS = {"early15": (15,), "early19": (19,), "early-both": (15, 19)}
COLUMNS = 64
STRENGTH = 1.0


def projection_factors(weight, contrast, count=COLUMNS, strength=STRENGTH):
    columns = np.argsort(np.abs(contrast), kind="stable")[-count:].copy()
    selected = weight[:, columns].float()
    direction = selected @ torch.from_numpy(contrast[columns]).float()
    norm = direction.norm()
    if not torch.isfinite(norm) or norm == 0:
        raise ValueError("No finite direction for the selected columns")
    direction /= norm
    a = torch.zeros((1, weight.shape[1]), dtype=torch.float32)
    a[0, columns] = -strength * (direction @ selected)
    return a, direction[:, None].contiguous()


def write_adapter(folder, factors):
    dump(folder / "adapter_config.json", {"r": 1, "lora_alpha": 1, "peft_type": "LORA"})
    save_file(factors, folder / "adapter_model.safetensors")


def adapter_files(source, output):
    with gzip.open("data/manual-loop-edit-v2-contrast.npy.gz", "rb") as stream:
        contrasts = np.load(stream, allow_pickle=False)
    (shard,) = source.glob("*.safetensors")
    expected = json.loads(Path("data/mit-edit-audit.json").read_text())
    if digest(shard) != expected["source_sha256"]:
        raise ValueError("Wrong original checkpoint")
    factors = {}
    with safe_open(shard, framework="pt") as model:
        for layer in (15, 19):
            key = weight_name(layer)
            weight = model.get_tensor(key)
            a, b = projection_factors(weight, contrasts[layer])
            merged = (weight.float() + b @ a).to(weight.dtype)
            expected_weight = projection(weight, contrasts[layer], COLUMNS, STRENGTH)
            if not torch.equal(merged, expected_weight):
                raise ValueError(
                    f"Adapter did not reproduce the projection in layer {layer}"
                )
            prefix = f"base_model.model.{key.removesuffix('.weight')}"
            factors[layer] = {
                f"{prefix}.lora_A.weight": a,
                f"{prefix}.lora_B.weight": b,
            }
    for arm, layers in LAYERS.items():
        write_adapter(
            output / arm,
            {key: tensor for layer in layers for key, tensor in factors[layer].items()},
        )


def strength_controls(args):
    from safetensors.torch import load_file

    (original,) = args.source.glob("*.safetensors")
    (mit,) = args.mit.glob("*.safetensors")
    expected = json.loads(Path("data/mit-edit-audit.json").read_text())
    if (digest(original), digest(mit)) != (
        expected["source_sha256"],
        expected["edited_file_sha256"],
    ):
        raise ValueError("Wrong input checkpoint for strength controls")
    ours = load_file(args.output / "early-both/adapter_model.safetensors")
    inferred, comparisons = {}, {}
    hybrids = {"mit-columns-only": {}, "mit-direction-only": {}}
    torch.set_num_threads(5)
    with (
        safe_open(original, framework="pt") as base,
        safe_open(mit, framework="pt") as edited,
    ):
        for layer in (15, 19):
            key = weight_name(layer)
            weight = base.get_tensor(key).float()
            delta = edited.get_tensor(key).float() - weight
            columns = delta.ne(0).any(dim=0)
            selected = delta[:, columns]
            u, s, _ = torch.linalg.svd(selected, full_matrices=False)
            direction = u[:, 0].contiguous()
            a = torch.zeros((1, weight.shape[1]))
            a[0, columns] = -(direction @ weight[:, columns])
            one = direction[:, None] @ a[:, columns]
            prefix = f"base_model.model.{key.removesuffix('.weight')}"
            comparisons[str(layer)] = {
                "strength_inferred_from_published_weights": float(
                    (selected * one).sum() / one.square().sum()
                ),
                "relative_error_at_strength_6": float(
                    (6 * one - selected).norm() / selected.norm()
                ),
                "rank_one_energy_fraction": float(s[0].square() / s.square().sum()),
                "column_overlap": int(
                    (ours[f"{prefix}.lora_A.weight"][0].ne(0) & columns).sum()
                ),
                "absolute_direction_cosine": abs(
                    float(ours[f"{prefix}.lora_B.weight"][:, 0] @ direction)
                ),
            }
            if comparisons[str(layer)]["relative_error_at_strength_6"] > 0.01:
                raise ValueError(
                    f"Strength 6 does not reconstruct the projection in layer {layer}"
                )
            inferred[f"{prefix}.lora_A.weight"] = a
            inferred[f"{prefix}.lora_B.weight"] = direction[:, None].contiguous()
            manual_columns = ours[f"{prefix}.lora_A.weight"][0].ne(0)
            manual_direction = ours[f"{prefix}.lora_B.weight"][:, 0]
            for arm, vector, mask in (
                ("mit-columns-only", manual_direction, columns),
                ("mit-direction-only", direction, manual_columns),
            ):
                hybrid_a = torch.zeros_like(a)
                hybrid_a[0, mask] = -6 * (vector @ weight[:, mask])
                hybrids[arm][f"{prefix}.lora_A.weight"] = hybrid_a
                hybrids[arm][f"{prefix}.lora_B.weight"] = vector[:, None].contiguous()
    for arm, factors, multiplier in (
        ("early-strength6", ours, 6),
        ("mit-strength1", inferred, 1),
        ("mit-strength6", inferred, 6),
    ):
        write_adapter(
            args.output / arm,
            {
                key: multiplier * value if ".lora_A." in key else value
                for key, value in factors.items()
            },
        )
    for arm, factors in hybrids.items():
        write_adapter(args.output / arm, factors)
    dump(args.output / "strength-diagnostic.json", comparisons)


def phase_contrast(hidden, width):
    # The position before each repeated token predicts that token.
    start = len(hidden) - COPIES * width - 1
    if start < 0 or width <= 0:
        raise ValueError("Expected a prefix followed by four copies of the block")
    last = start + (COPIES - 1) * width
    return (
        hidden[last : last + width].float() - hidden[start : start + width].float()
    ).mean(dim=0)


def phase_adapter(source, output):
    from transformers import AutoModelForImageTextToText

    (shard,) = source.glob("*.safetensors")
    expected = json.loads(Path("data/mit-edit-audit.json").read_text())
    if digest(shard) != expected["source_sha256"]:
        raise ValueError("Wrong original checkpoint")
    cards = json.loads((output / "development/cases.json").read_text())
    torch.set_num_threads(5)
    model = (
        AutoModelForImageTextToText.from_pretrained(
            source,
            dtype=torch.bfloat16,
            local_files_only=True,
            attn_implementation="sdpa",
        )
        .to("cuda")
        .eval()
    )
    layers = model.model.language_model.layers
    contrasts = {layer: [] for layer in LAYERS["early-both"]}

    def capture(layer, width):
        def hook(_module, inputs):
            contrasts[layer].append(phase_contrast(inputs[0][0], width).cpu())

        return hook

    with torch.inference_mode():
        for case in cards:
            ids, block = case["prefix_ids"], case["block"]
            if ids[-COPIES * len(block) :] != block * COPIES:
                raise ValueError(f"Unexpected repeated tokens on {case['id']}")
            hooks = [
                layers[layer].mlp.down_proj.register_forward_pre_hook(
                    capture(layer, len(block))
                )
                for layer in contrasts
            ]
            try:
                model(
                    input_ids=torch.tensor([ids], device="cuda"),
                    logits_to_keep=1,
                    use_cache=False,
                )
            finally:
                for hook in hooks:
                    hook.remove()
            print(case["id"], flush=True)
    factors = {}
    for layer, captured in contrasts.items():
        key = weight_name(layer).removesuffix(".weight")
        contrast = torch.stack(captured).mean(dim=0).numpy()
        weight = layers[layer].mlp.down_proj.weight.detach().cpu()
        a, b = projection_factors(weight, contrast, strength=6.0)
        factors[f"base_model.model.{key}.lora_A.weight"] = a
        factors[f"base_model.model.{key}.lora_B.weight"] = b
    write_adapter(output / "early-phase6", factors)


def freeze_cases(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.source, local_files_only=True)
    stop_thinking = tokenizer.convert_tokens_to_ids("</think>")
    replay = json.loads(Path("data/manual-loop-edit-v2-results.json").read_text())
    fit = {(item["id"], item["archive"]): item for item in replay["cases"]["fit"]}
    excluded = {item["id"] for group in replay["cases"].values() for item in group}
    known = dict(
        tuple(line.split()[::-1])
        for line in Path("data/gguf-sha256.txt").read_text().splitlines()
    )
    development, candidates = [], []
    for suite, folder, seed in ARCHIVES:
        archive_name = f"{suite}/{folder}"
        run = args.runs / archive_name
        manifest = json.loads((run / "original.design.json").read_text())
        source_json = (args.runs / suite / "cases.json").read_bytes()
        if (
            manifest["cases_sha256"] != sha(source_json)
            or manifest["artifact_sha256"] != known["original-f16.gguf"]
        ):
            raise ValueError(f"Unexpected rollout archive {archive_name}")
        questions = {item["id"]: item for item in json.loads(source_json)}
        for row in read_jsonl(run / "original.jsonl"):
            case_id = row["id"]
            window = fit.get((case_id, archive_name))
            if window is None and case_id in excluded:
                continue
            if window is None:
                window = repeat_window(row["tokens"], context_limit=16_000)
            if window is None:
                continue
            check_sampler(row, seed)
            question = questions[case_id]
            prompt = thinking_prompt(tokenizer, question)
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            if (
                sha(prompt.encode()) != row["prompt_sha256"]
                or len(ids) != row["prompt_tokens"]
            ):
                raise ValueError(f"Wrong prompt on {case_id}")
            start, repeat = window["first"], window["repeat"]
            block = row["tokens"][start:repeat]
            cut = start + COPIES * len(block)
            if (
                row["tokens"][start:cut] != block * COPIES
                or stop_thinking in row["tokens"][:cut]
            ):
                continue
            item = {
                "id": case_id,
                "dataset": question["dataset"],
                "expected": question["expected"],
                "prefix_ids": ids + row["tokens"][:cut],
                "block": block,
                "archive": archive_name,
            }
            (development if (case_id, archive_name) in fit else candidates).append(item)
    holdout = []
    for dataset in ("gsm8k", "math500"):
        unique = {}
        for item in sorted(
            candidates,
            key=lambda item: (len(item["prefix_ids"]), item["id"], item["archive"]),
        ):
            if item["dataset"] == dataset:
                unique.setdefault(item["id"], item)
        holdout.extend(list(unique.values())[:2])
    clean_sources = {
        item["id"]: item
        for item in json.loads(Path("data/evaluation.json").read_text())
    }
    clean = {}
    for row in read_jsonl(Path("data/evaluation-snapshot/eval-thinking-off.jsonl")):
        if (
            row["id"] in excluded
            or row["kind"] != "math"
            or not row["correct"]
            or row["repeated"]
            or row["stop"] != "eos"
        ):
            continue
        clean.setdefault(
            row["id"],
            {
                "id": row["id"],
                "dataset": "gsm8k",
                "expected": clean_sources[row["id"]]["expected"],
                "prefix_ids": tokenizer.encode(row["prompt"], add_special_tokens=False),
            },
        )
    if len(development) != 4 or len(holdout) != 4 or len(clean) < 4:
        raise ValueError(
            f"Expected four cases in each group, found {len(development)}, {len(holdout)}, {len(clean)}"
        )
    groups = (
        ("development", development),
        ("holdout", holdout),
        ("clean", list(clean.values())[:4]),
    )
    if len({case["id"] for _, cards in groups for case in cards}) != 12:
        raise ValueError("A case appears more than once across the three groups")
    for name, cards in groups:
        path = args.output / name / "cases.json"
        payload = json.dumps(cards, indent=2, ensure_ascii=False) + "\n"
        if path.exists() and path.read_text() != payload:
            raise ValueError(f"Frozen {name} cases changed")
        dump(path, cards)


def score(args):
    raw = (args.run / "cases.json").read_bytes()
    cases = {item["id"]: item for item in json.loads(raw)}
    settings = {**POLICY, "n_predict": LOOP_RESUME_CAP}
    hashes = {
        filename: checksum
        for checksum, filename in map(
            str.split, Path("data/gguf-sha256.txt").read_text().splitlines()
        )
    }
    scores, receipts, response_hashes = {}, {}, {}
    for arm in args.arms:
        receipt = json.loads((args.run / f"{arm}.design.json").read_text())
        baseline = "original" if arm in EARLY_EDIT_ARMS else arm
        adapter_sha = (
            digest(args.run.parent / f"{arm}.gguf") if arm in EARLY_EDIT_ARMS else None
        )
        expected = settings | (
            {"lora": [{"id": 0, "scale": 1.0}]} if adapter_sha else {}
        )
        if (
            receipt["cases_sha256"] != sha(raw)
            or receipt["arm"] != arm
            or receipt["settings"] != expected
            or receipt["artifact_sha256"] != hashes[f"{baseline}-f16.gguf"]
            or receipt.get("adapter_sha256") != adapter_sha
        ):
            raise ValueError(f"Wrong experiment receipt for {arm}")
        receipts[arm] = receipt
        result = {}
        path = args.run / f"{arm}.jsonl"
        response_hashes[arm] = digest(path)
        rows = read_jsonl(path)
        if len(rows) != 4 or {row["id"] for row in rows} != cases.keys():
            raise ValueError(f"Expected four matching responses for {arm}")
        for row in rows:
            case = cases[row["id"]]
            check_sampler(row, cap=LOOP_RESUME_CAP)
            if row["sampler"].get("lora", []) != expected.get("lora", []):
                raise ValueError(f"Unverified inference adapter on {row['id']}")
            if row["prompt_sha256"] != sha(
                json.dumps(case["prefix_ids"]).encode()
            ) or row["prompt_tokens"] != len(case["prefix_ids"]):
                raise ValueError(f"Wrong prompt for {row['id']}")
            result[row["id"]] = (
                continuation_measures(row, case)
                if "block" in case
                else {
                    "correct_boxed_answer": grade(
                        case["expected"], last_boxed(row["text"])
                    ),
                    "finished": row["stop"] == "eos",
                    "generated_tokens": row["n_tokens"],
                }
            )
        scores[arm] = result
    if (
        len(
            {(r["jobs"], r["slot_context"], r["gpu_layers"]) for r in receipts.values()}
        )
        != 1
    ):
        raise ValueError("Run layout differed across arms")
    dump(
        args.run / "scores.json",
        {
            "case_ids": list(cases),
            "scores": scores,
            "receipts": receipts,
            "response_sha256": response_hashes,
        },
    )


def score_fresh(args):
    from transformers import AutoTokenizer

    raw = (args.run / "cases.json").read_bytes()
    cases = {case["id"]: case for case in json.loads(raw)}
    design = json.loads((args.run / "design.json").read_text())
    settings = {**POLICY, "n_predict": EARLY_EDIT_CHECK_CAP}
    if design["cases_sha256"] != sha(raw) or design["settings"] != settings:
        raise ValueError(
            "Saved cases or sampling settings differ from the fresh design"
        )
    tokenizer = AutoTokenizer.from_pretrained(args.source, local_files_only=True)
    hashes = {
        filename: checksum
        for checksum, filename in map(
            str.split, Path("data/gguf-sha256.txt").read_text().splitlines()
        )
    }
    hashes["mit-direction-merged-f16.gguf"] = digest(args.merged)
    scores, receipts, response_hashes = {}, {}, {}
    for arm in EARLY_EDIT_CHECK_ARMS:
        receipt = json.loads((args.run / f"{arm}.design.json").read_text())
        if (
            receipt["cases_sha256"] != sha(raw)
            or receipt["arm"] != arm
            or receipt["settings"] != settings
            or receipt["artifact_sha256"] != hashes[f"{arm}-f16.gguf"]
            or receipt.get("adapter_sha256")
        ):
            raise ValueError(f"Wrong fresh generation receipt for {arm}")
        receipts[arm] = receipt
        path = args.run / f"{arm}.jsonl"
        response_hashes[arm] = digest(path)
        rows = read_jsonl(path)
        if len(rows) != 4 or {row["id"] for row in rows} != cases.keys():
            raise ValueError(f"Expected four matching fresh responses for {arm}")
        scores[arm] = {}
        for row in rows:
            case = cases[row["id"]]
            check_sampler(row, cap=EARLY_EDIT_CHECK_CAP)
            prompt = thinking_prompt(tokenizer, case)
            if (
                row["prompt_sha256"] != sha(prompt.encode())
                or row["prompt_tokens"]
                != len(tokenizer.encode(prompt, add_special_tokens=False))
                or row["sampler"].get("lora")
            ):
                raise ValueError(f"Wrong fresh generation context for {row['id']}")
            score = score_at(
                row, case["expected"], EARLY_EDIT_CHECK_CAP, tokenizer.decode
            )
            scores[arm][row["id"]] = {
                **score,
                "longest_repeat_tokens": longest_repeat_tokens(row["tokens"]),
            }
    if (
        len(
            {(r["jobs"], r["slot_context"], r["gpu_layers"]) for r in receipts.values()}
        )
        != 1
    ):
        raise ValueError("Fresh run layout differed across arms")
    dump(
        args.run / "scores.json",
        {
            "design": design,
            "scores": scores,
            "receipts": receipts,
            "response_sha256": response_hashes,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    for key in ("source", "runs", "output"):
        prep.add_argument(f"--{key}", type=Path, required=True)
    strength = commands.add_parser("strength-controls")
    for key in ("source", "mit", "output"):
        strength.add_argument(f"--{key}", type=Path, required=True)
    phase = commands.add_parser("phase-control")
    for key in ("source", "output"):
        phase.add_argument(f"--{key}", type=Path, required=True)
    scoring = commands.add_parser("score")
    scoring.add_argument("--run", type=Path, required=True)
    scoring.add_argument("--arms", nargs="+", required=True)
    fresh = commands.add_parser("score-fresh")
    for key in ("run", "source", "merged"):
        fresh.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        torch.set_num_threads(5)
        adapter_files(args.source, args.output)
        freeze_cases(args)
    elif args.command == "strength-controls":
        strength_controls(args)
    elif args.command == "phase-control":
        phase_adapter(args.source, args.output)
    elif args.command == "score-fresh":
        score_fresh(args)
    else:
        score(args)
