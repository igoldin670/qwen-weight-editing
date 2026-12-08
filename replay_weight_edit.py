"""Propose and test one weight edit by replaying Qwen's saved loop prefixes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from edit import bytes_sha, projection, weight_name
from mit_replication import check_sampler, dump, sha, thinking_prompt
from study import read_jsonl

ARCHIVES = (
    ("mit-replication", "cuda", 0),
    ("mit-confirmation", "seed-0", 0),
    ("mit-confirmation", "seed-42", 42),
)
CONTEXT_LIMIT = 6800
TARGET_TOKENS = 8
COLUMNS = 32
STRENGTH = 0.25


def repeat_window(tokens, *, context_limit=CONTEXT_LIMIT):
    prefix = tokens[: context_limit + 512 + 127]
    starts = []
    for width in range(6, 129):
        required = ((512 + width - 1) // width) * width
        span = width
        for index, (earlier, later) in enumerate(
            zip(prefix, prefix[width:], strict=False)
        ):
            span = span + 1 if earlier == later else width
            if span >= required:
                start = index + width + 1 - span
                if start + width + min(width, TARGET_TOKENS) <= context_limit:
                    starts.append((start, width))
                break
    if not starts:
        return None
    start, width = min(starts)
    return {"first": start, "repeat": start + width, "count": min(width, TARGET_TOKENS)}


def prepare(runs, tokenizer):
    pool, completed = [], []
    end_think = tokenizer.convert_tokens_to_ids("</think>")
    for suite, folder, seed in ARCHIVES:
        archive = runs / suite
        raw_cases = (archive / "cases.json").read_bytes()
        cases = {case["id"]: case for case in json.loads(raw_cases)}
        path = archive / folder / "original.jsonl"
        receipt = json.loads(path.with_suffix(".design.json").read_text())
        if receipt["cases_sha256"] != sha(raw_cases) or receipt["arm"] != "original":
            raise ValueError(f"Wrong archive provenance: {suite}/{folder}")
        for row in read_jsonl(path):
            check_sampler(row, seed)
            case = cases[row["id"]]
            prompt = thinking_prompt(tokenizer, case)
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            if (
                sha(prompt.encode()) != row["prompt_sha256"]
                or len(prompt_ids) != row["prompt_tokens"]
            ):
                raise ValueError(f"Prompt token alignment failed for {row['id']}")
            sample = {
                "id": row["id"],
                "dataset": case["dataset"],
                "archive": f"{suite}/{folder}",
                "seed": seed,
                "prompt_ids": prompt_ids,
            }
            tokens = row["tokens"]
            window = repeat_window(tokens)
            if window:
                pool.append(
                    {
                        **sample,
                        **window,
                        "tokens": tokens[: window["repeat"] + window["count"]],
                    }
                )
            if row["stop"] == "eos" and end_think in tokens:
                final = tokens.index(end_think) + 1
                if final + TARGET_TOKENS <= min(len(tokens), CONTEXT_LIMIT):
                    completed.append(
                        {
                            **sample,
                            "first": final,
                            "count": TARGET_TOKENS,
                            "tokens": tokens[: final + TARGET_TOKENS],
                        }
                    )
    fit, verify = [], []
    for dataset in ("gsm8k", "math500"):
        unique = {}
        for sample in sorted(
            pool, key=lambda row: (row["repeat"], row["id"], row["seed"])
        ):
            if sample["dataset"] == dataset:
                unique.setdefault(sample["id"], sample)
        samples = list(unique.values())[:4]
        if len(samples) != 4:
            raise ValueError(f"Expected four distinct loop starts for {dataset}")
        fit.extend(samples[:2])
        verify.extend(samples[2:])
    if len(completed) != 1:
        raise ValueError(
            "Expected one naturally finished original response in the archives"
        )
    return {"fit": fit, "verify": [*verify, *completed]}


def contrast_hook(layer, captured, first, repeated):
    def hook(_module, inputs):
        hidden = inputs[0][0]
        captured[layer] = (
            (hidden[repeated].float() - hidden[first].float()).cpu().numpy()
        )

    return hook


def replay(model, samples, *, capture=False):
    layers = model.model.language_model.layers
    device = next(model.parameters()).device
    scores, activations = [], []
    for item in samples:
        prompt, tokens = item["prompt_ids"], item["tokens"]
        starts = [item["first"]]
        count = item["count"]
        if "repeat" in item:
            starts.append(item["repeat"])
            if (
                tokens[starts[0] : starts[0] + count]
                != tokens[starts[1] : starts[1] + count]
            ):
                raise ValueError(f"Different comparison targets in {item['id']}")
        offsets = [
            position for start in starts for position in range(start, start + count)
        ]
        causal = torch.tensor(
            [len(prompt) + position - 1 for position in offsets], device=device
        )
        targets = torch.tensor(
            [tokens[position] for position in offsets], device=device
        )
        captured = {}

        hooks = (
            [
                layer.mlp.down_proj.register_forward_pre_hook(
                    contrast_hook(index, captured, causal[0], causal[count])
                )
                for index, layer in enumerate(layers)
            ]
            if capture
            else []
        )
        try:
            with torch.inference_mode():
                outputs = model(
                    input_ids=torch.tensor([prompt + tokens[:-1]], device=device),
                    logits_to_keep=causal,
                    use_cache=False,
                )
                log_probs = outputs.logits[0].float().log_softmax(dim=-1)
                selected = log_probs.gather(1, targets[:, None]).reshape(
                    len(starts), count
                )
        finally:
            for hook in hooks:
                hook.remove()
        if not torch.isfinite(selected).all():
            raise ValueError(f"Nonfinite log probabilities in {item['id']}")
        scores.append(selected.mean(dim=1).tolist())
        if capture:
            activations.append(
                np.stack([captured[index] for index in range(len(layers))])
            )
        print(item["id"], scores[-1], flush=True)
    return scores, activations


def effects(baseline, after):
    deltas = [
        np.array(updated) - previous
        for previous, updated in zip(baseline, after, strict=True)
    ]
    clean = [float(delta[0]) for delta in deltas]
    repeat = [float(delta[1]) for delta in deltas if len(delta) == 2]
    result = {
        "first_copy_or_clean_delta": clean,
        "repeat_delta": repeat,
        "mean_clean_delta": float(np.mean(clean)),
        "mean_repeat_delta": float(np.mean(repeat)),
    }
    result["passed"] = (
        result["mean_repeat_delta"] <= -0.10
        and sum(delta < 0 for delta in repeat) >= 3
        and result["mean_clean_delta"] >= -0.05
        and min(clean) >= -0.20
    )
    return result


def score_edit(model, samples, replacements):
    layers = model.model.language_model.layers
    original = {}
    with torch.inference_mode():
        try:
            for layer, replacement in replacements.items():
                weight = layers[layer].mlp.down_proj.weight
                original[layer] = weight.detach().clone()
                weight.copy_(replacement)
            return replay(model, samples)[0]
        finally:
            for layer, base in original.items():
                layers[layer].mlp.down_proj.weight.copy_(base)


def run(args):
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.source, local_files_only=True)
    cases = prepare(args.runs, tokenizer)
    dump(args.output / "prefixes-local.json", cases)
    print(f"Loading original Qwen on {args.device}", flush=True)
    torch.set_num_threads(5)
    model = (
        AutoModelForImageTextToText.from_pretrained(
            args.source,
            dtype=torch.bfloat16,
            local_files_only=True,
            attn_implementation="sdpa",
        )
        .to(args.device)
        .eval()
    )
    print("Development baseline", flush=True)
    baseline, features = replay(model, cases["fit"], capture=True)
    contrasts = np.stack(features)
    direction = contrasts.mean(axis=0)
    largest = np.argsort(np.abs(direction), axis=1, kind="stable")[:, -COLUMNS:]
    signal = np.abs(direction) / np.sqrt(contrasts.var(axis=0) + 0.01)
    ranking = np.take_along_axis(signal, largest, axis=1).mean(axis=1)
    weights = model.model.language_model.layers
    candidates, replacements = [], {}
    for layer in np.argsort(ranking, kind="stable")[-2:][::-1].tolist():
        print(f"Development candidate, layer {layer}", flush=True)
        replacements[layer] = projection(
            weights[layer].mlp.down_proj.weight.detach().cpu(),
            direction[layer],
            COLUMNS,
            STRENGTH,
        )
        delta = effects(
            baseline, score_edit(model, cases["fit"], {layer: replacements[layer]})
        )
        candidates.append({"layer": layer, **delta})
    selected = min(
        candidates, key=lambda row: (not row["passed"], row["mean_repeat_delta"])
    )
    layer = selected["layer"]
    recipe = {"targets": [{"layer": layer, "columns": COLUMNS, "strength": STRENGTH}]}
    dump(args.output / "recipe.json", recipe)
    np.save(args.output / "contrast.npy", direction)
    print("Held-out replay baseline and selected edit", flush=True)
    before = replay(model, cases["verify"])[0]
    after = score_edit(model, cases["verify"], {layer: replacements[layer]})
    verification = effects(before, after)
    (mit_file,) = args.mit.glob("*.safetensors")
    with safe_open(mit_file, framework="pt") as checkpoint:
        mit = {layer: checkpoint.get_tensor(weight_name(layer)) for layer in (15, 19)}
    print("Held-out replay with MIT positive control", flush=True)
    control = effects(before, score_edit(model, cases["verify"], mit))
    dump(
        args.output / "summary.json",
        {
            "matching": "Same token block at first occurrence and second occurrence, plus one naturally completed answer",
            "replay_limits": {
                "context_limit_response_tokens": CONTEXT_LIMIT,
                "target_tokens_per_window": TARGET_TOKENS,
            },
            "gate": {
                "mean_repeat_at_most": -0.10,
                "repeat_cases_decreased_at_least": 3,
                "mean_clean_at_least": -0.05,
                "each_clean_at_least": -0.20,
            },
            "cases": {
                group: [
                    {
                        key: value
                        for key, value in item.items()
                        if key not in {"tokens", "prompt_ids"}
                    }
                    for item in items
                ]
                for group, items in cases.items()
            },
            "development_candidates": candidates,
            "selected_recipe": recipe,
            "selected_tensor": {
                "changed_entries": int(
                    (
                        weights[layer].mlp.down_proj.weight.detach().cpu()
                        != replacements[layer]
                    ).sum()
                ),
                "edited_sha256": next(bytes_sha(replacements[layer])),
            },
            "held_out_replay": verification,
            "mit_replay_control": control,
            "runtime": {"device": args.device, "torch": torch.__version__},
            "ready_for_generation": selected["passed"] and verification["passed"],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "mit", "runs", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(parser.parse_args())
