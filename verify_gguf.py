"""Check whether the intended tensor-only edit survived F16 conversion."""

import argparse
from pathlib import Path

import numpy as np
from gguf import GGUFReader


def compare(original, edited, expected):
    base, candidate = GGUFReader(original), GGUFReader(edited)
    start = {tensor.name: tensor for tensor in base.tensors}
    end = {tensor.name: tensor for tensor in candidate.tensors}
    if start.keys() != end.keys():
        raise ValueError("GGUF tensor names differ")
    changed = {}
    for name, tensor in start.items():
        other = end[name]
        if tensor.tensor_type != other.tensor_type or not np.array_equal(
            tensor.shape, other.shape
        ):
            raise ValueError(f"Tensor format differs: {name}")
        if not np.array_equal(tensor.data, other.data):
            changed[name] = int(np.count_nonzero(tensor.data != other.data))
    if set(changed) != set(expected):
        raise ValueError(f"Unexpected changed tensors: {changed}")
    print(changed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("edited", type=Path)
    parser.add_argument("expected", nargs="+")
    args = parser.parse_args()
    compare(args.original, args.edited, args.expected)


if __name__ == "__main__":
    main()
