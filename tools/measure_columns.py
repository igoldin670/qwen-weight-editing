"""Extract changed column indices from the audited local BF16 checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

DATA = Path(__file__).resolve().parents[1] / "data"


def read_matrix(folder, name, expected):
    (path,) = folder.glob("*.safetensors")
    with safe_open(path, framework="pt") as model:
        matrix = model.get_tensor(name)
    digest = hashlib.sha256(matrix.view(torch.uint8).numpy().tobytes()).hexdigest()
    if digest != expected or matrix.shape != (1024, 3584):
        raise ValueError(f"Unexpected weights in {folder} for {name}")
    return matrix.float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study_dir", type=Path)
    root = parser.parse_args().study_dir
    mit = json.loads((DATA / "mit-edit-audit.json").read_text())
    hybrid = json.loads((DATA / "early-loop-edit-results.json").read_text())["hybrid_checkpoint_audit"]
    torch.set_num_threads(2)
    result = {}
    for layer in (15, 19):
        name = f"model.language_model.layers.{layer}.mlp.down_proj.weight"
        base = read_matrix(root / "original", name, mit["tensors"][name]["original_sha256"])
        result[layer] = {}
        for arm, audit, folder in (
            ("mit", mit, root / "mit"),
            ("hybrid", hybrid, root / "runs/early-loop-edit/mit-direction-merged"),
        ):
            record = audit["tensors"][name]
            delta = read_matrix(folder, name, record["edited_sha256"]) - base
            columns = delta.any(dim=0).nonzero().flatten()
            if (
                len(columns) != record["changed_columns"]
                or delta.count_nonzero() != record["changed_entries"]
            ):
                raise ValueError(f"Audit mismatch for {arm}, layer {layer}")
            energy = torch.linalg.svdvals(delta[:, columns].double()).square()
            result[layer][arm] = {
                "columns": columns.tolist(),
                "rank_one_energy_fraction": round((energy[0] / energy.sum()).item(), 9),
            }
    (DATA / "edit-columns.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
