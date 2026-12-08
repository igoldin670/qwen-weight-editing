"""Inspect Qwen MLP signals and apply narrow, reversible output-column edits."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from study import read_jsonl

PREFIX = "model.language_model.layers."
SHAPE = (1024, 3584)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def weight_name(layer):
    if not 0 <= layer < 24:
        raise ValueError(f"Layer outside the 24-layer public checkpoint: {layer}")
    return f"{PREFIX}{layer}.mlp.down_proj.weight"


def probe(args):
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.source, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.source, dtype=torch.bfloat16, local_files_only=True
    ).eval()
    torch.set_num_threads(5)
    rows = read_jsonl(args.responses)
    looping = [row for row in rows if row["repeat_block"]][: args.count]
    healthy = [row for row in rows if row["stop"] == "eos" and not row["repeated"]][
        : args.count
    ]
    if not looping or not healthy:
        raise ValueError(
            "Activation contrast needs a repeated token block and a clean completion"
        )
    records, features = [], {"loop": [], "clean": []}
    layers = model.model.language_model.layers
    for group, cases in (("loop", looping), ("clean", healthy)):
        for row in cases:
            prompt_ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
            response = row["tokens"]
            if group == "loop":
                # First opportunity to continue by copying the previous token block.
                block = row["repeat_block"]
                onset = block["start"] + block["width"]
                positions = [onset - 1, onset, onset + block["width"]]
            else:
                onset = max(1, len(response) // 2)
                positions = [onset - 1, onset, min(len(response) - 1, onset + 8)]
            indices = torch.tensor([len(prompt_ids) + p - 1 for p in positions])
            captured = {}

            def capture(layer, captured=captured, indices=indices):
                def read_inputs(module, inputs):
                    captured[layer] = inputs[0][0, indices].float().detach().numpy()

                return read_inputs

            hooks = [
                layer.mlp.down_proj.register_forward_pre_hook(capture(i))
                for i, layer in enumerate(layers)
            ]
            try:
                input_ids = torch.tensor([prompt_ids + response[: max(positions) + 1]])
                with torch.inference_mode():
                    outputs = model(
                        input_ids=input_ids, logits_to_keep=indices, use_cache=False
                    )
                    logp = outputs.logits[0].float().log_softmax(dim=-1)
                    designated = logp[
                        torch.arange(len(positions)),
                        torch.tensor([response[p] for p in positions]),
                    ]
            finally:
                for hook in hooks:
                    hook.remove()
            features[group].append(np.stack([captured[i][1] for i in range(24)]))
            records.append(
                {
                    "id": row["id"],
                    "group": group,
                    "positions": positions,
                    "target_log_probs": designated.tolist(),
                }
            )
            print(group, row["id"], designated.tolist(), flush=True)
    loop = np.stack(features["loop"])
    clean = np.stack(features["clean"])
    contrast = loop.mean(axis=0) - clean.mean(axis=0)
    denominator = np.sqrt(np.var(np.concatenate([loop, clean]), axis=0) + 0.01)
    strength = np.abs(contrast) / denominator
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "contrast.npy", contrast)
    summary = []
    for layer in range(24):
        columns = np.argsort(strength[layer])[-64:][::-1]
        summary.append(
            {
                "layer": layer,
                "score": float(strength[layer, columns].mean()),
                "top_columns": columns[:12].tolist(),
                "top_contrasts": contrast[layer, columns[:12]].round(4).tolist(),
            }
        )
    summary.sort(key=lambda item: -item["score"])
    (args.out / "activation_summary.json").write_text(
        json.dumps({"cases": records, "ranked_layers": summary}, indent=2) + "\n"
    )


def projection(weight, contrast, count, strength):
    if weight.shape != SHAPE or contrast.shape != (SHAPE[1],):
        raise ValueError("Unexpected tensor geometry")
    if not 1 <= count <= 64 or not 0 < strength <= 1:
        raise ValueError("Edit exceeds the declared budget")
    columns = np.argsort(np.abs(contrast), kind="stable")[-count:].copy()
    float_weight = weight[:, columns].float()
    direction = float_weight @ torch.from_numpy(contrast[columns]).float()
    norm = direction.norm()
    if not torch.isfinite(norm) or norm == 0:
        raise ValueError("No finite repeat-associated direction")
    direction /= norm
    updated = weight.clone()
    updated[:, columns] = (
        float_weight - strength * direction[:, None] * (direction @ float_weight)
    ).to(weight.dtype)
    return updated


def bytes_sha(tensor):
    for candidate in (
        tensor.contiguous().view(torch.uint8),
        tensor.float().contiguous().view(torch.uint8),
    ):
        yield hashlib.sha256(candidate.numpy().tobytes()).hexdigest()


def apply(args):
    files = list(args.source.glob("*.safetensors"))
    if len(files) != 1 or args.output.exists():
        raise ValueError("Expected one pinned source shard and a new output directory")
    source_sha = digest(files[0])
    edits = {}
    with safe_open(files[0], framework="pt") as model:
        keys = model.keys()
        if args.adapter:
            expected_source = json.loads(Path("data/mit-edit-audit.json").read_text())
            if source_sha != expected_source["source_sha256"]:
                raise ValueError("Expected the pinned source for the loop adapter")
            with safe_open(args.adapter, framework="pt") as adapter:
                expected_keys = set()
                for layer in (15, 19):
                    key = weight_name(layer)
                    prefix = f"base_model.model.{key.removesuffix('.weight')}"
                    a_key, b_key = f"{prefix}.lora_A.weight", f"{prefix}.lora_B.weight"
                    expected_keys.update((a_key, b_key))
                    a, b = adapter.get_tensor(a_key), adapter.get_tensor(b_key)
                    if a.shape != (1, SHAPE[1]) or b.shape != (SHAPE[0], 1):
                        raise ValueError(f"Unexpected adapter rank or shape in {key}")
                    original = model.get_tensor(key)
                    edits[key] = (original.float() + b.float() @ a.float()).to(
                        original.dtype
                    )
                if set(adapter.keys()) != expected_keys:
                    raise ValueError("Unexpected tensors in the loop adapter")
        elif args.recipe:
            proposal = json.loads(args.recipe.read_text())
            targets = proposal["targets"]
            if not 1 <= len(targets) <= 2 or len({t["layer"] for t in targets}) != len(
                targets
            ):
                raise ValueError("Edit must target one or two distinct layers")
            contrast = np.load(args.contrast, allow_pickle=False)
            for target in targets:
                layer = target["layer"]
                key = weight_name(layer)
                edits[key] = projection(
                    model.get_tensor(key),
                    contrast[layer],
                    target["columns"],
                    target["strength"],
                )
        else:
            manifest = json.loads((args.mit / "manifest.json").read_text())
            with np.load(args.mit / "edit.npz", allow_pickle=False) as patch:
                for index, tensor in enumerate(manifest["tensors"]):
                    key = tensor["name"]
                    layer = int(key.split(".")[3])
                    if key != weight_name(layer):
                        raise ValueError(f"Unexpected published tensor {key}")
                    if args.mit_layer is not None and layer != args.mit_layer:
                        continue
                    original = model.get_tensor(key)
                    if original.dtype != torch.bfloat16 or tensor[
                        "base_sha256"
                    ] not in bytes_sha(original):
                        raise ValueError(
                            f"Published base tensor hash mismatch for {key}"
                        )
                    # MIT stores float values as exact BF16 bits and indexes the flattened matrix.
                    indices, values = patch[f"t{index}_idx"], patch[f"t{index}_val"]
                    if (
                        indices.shape != values.shape
                        or values.dtype != np.uint16
                        or np.any(indices < 0)
                        or np.any(indices >= original.numel())
                    ):
                        raise ValueError(f"Invalid published indices for {key}")
                    raw = original.view(torch.uint16).numpy().copy()
                    raw.reshape(-1)[indices] = values
                    replacement = torch.from_numpy(raw).view(torch.bfloat16)
                    if tensor["edited_sha256"] not in bytes_sha(replacement):
                        raise ValueError(
                            f"Published replacement hash mismatch for {key}"
                        )
                    edits[key] = replacement
            if not edits:
                raise ValueError("Published patch does not contain the requested layer")
        audit = {}
        for key, replacement in edits.items():
            original = model.get_tensor(key)
            if (
                original.shape != SHAPE
                or replacement.shape != SHAPE
                or not torch.isfinite(replacement).all()
            ):
                raise ValueError(f"Invalid replacement geometry or values for {key}")
            unequal = original != replacement
            columns = int(unequal.any(dim=0).sum())
            if not 1 <= columns <= 64:
                raise ValueError(f"Changed-column budget violated in {key}: {columns}")
            audit[key] = {
                "changed_entries": int(unequal.sum()),
                "changed_columns": columns,
                "original_sha256": next(bytes_sha(original)),
                "edited_sha256": next(bytes_sha(replacement)),
            }
        temporary = args.output.with_suffix(".partial")
        temporary.mkdir()
        try:
            for path in args.source.iterdir():
                if path.is_file() and path.suffix != ".safetensors":
                    shutil.copyfile(path, temporary / path.name)
            save_file(
                {
                    key: edits[key] if key in edits else model.get_tensor(key)
                    for key in keys
                },
                temporary / files[0].name,
                metadata={"format": "pt"},
            )
            if digest(files[0]) != source_sha:
                raise ValueError("Source shard changed")
            with safe_open(temporary / files[0].name, framework="pt") as materialized:
                for key in keys:
                    expected = edits[key] if key in edits else model.get_tensor(key)
                    if not torch.equal(materialized.get_tensor(key), expected):
                        raise ValueError(f"Unexpected tensor contents: {key}")
            (temporary / "edit-audit.json").write_text(
                json.dumps(
                    {
                        "source_sha256": source_sha,
                        "edited_file_sha256": digest(temporary / files[0].name),
                        "tensors": audit,
                        **(
                            {"adapter_sha256": digest(args.adapter)}
                            if args.adapter
                            else {}
                        ),
                    },
                    indent=2,
                )
                + "\n"
            )
            temporary.rename(args.output)
        except BaseException:
            shutil.rmtree(temporary)
            raise
    print(json.dumps(audit, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    activation = commands.add_parser("probe")
    activation.add_argument("--source", type=Path, required=True)
    activation.add_argument("--responses", type=Path, required=True)
    activation.add_argument("--out", type=Path, required=True)
    activation.add_argument("--count", type=int, default=2)
    apply_parser = commands.add_parser("apply")
    apply_parser.add_argument("--source", type=Path, required=True)
    apply_parser.add_argument("--output", type=Path, required=True)
    definitions = apply_parser.add_mutually_exclusive_group(required=True)
    definitions.add_argument("--recipe", type=Path)
    definitions.add_argument("--mit", type=Path)
    definitions.add_argument("--adapter", type=Path)
    apply_parser.add_argument("--mit-layer", type=int, choices=(15, 19))
    apply_parser.add_argument("--contrast", type=Path)
    args = parser.parse_args()
    if args.command == "probe":
        probe(args)
    else:
        if args.recipe and not args.contrast:
            parser.error("--recipe requires --contrast")
        if args.mit_layer is not None and not args.mit:
            parser.error("--mit-layer requires --mit")
        apply(args)


if __name__ == "__main__":
    main()
