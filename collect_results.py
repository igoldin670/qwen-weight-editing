"""Export a verified evaluation snapshot from the four laptop run files."""

import argparse
import hashlib
import json
from pathlib import Path

from study import ARMS, POLICY, SEEDS
from summarize import conclusion, evaluate


def collect(cases_path, runs, output):
    cases = json.loads(cases_path.read_text())
    ids = {case["id"] for case in cases}
    expected = {(case_id, seed) for case_id in ids for seed in SEEDS}
    if len(ids) != 32 or len(cases) != 32:
        raise ValueError("Expected the frozen 32-question evaluation set")
    artifact_receipts = {
        filename: digest
        for digest, filename in (
            line.split()
            for line in Path("data/gguf-sha256.txt").read_text().splitlines()
        )
    }
    paths = {}
    output.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        source = runs / f"eval-{arm}.jsonl"
        if not source.exists():
            continue
        design = json.loads(source.with_suffix(".design.json").read_text())
        expected_alias = "original" if arm == "thinking-off" else arm
        if design != {
            "cases_sha256": hashlib.sha256(cases_path.read_bytes()).hexdigest(),
            "policy": POLICY,
            "arm": arm,
            "artifact": artifact_receipts[f"{expected_alias}-f16.gguf"],
            "server_alias": expected_alias,
            "seeds": list(SEEDS),
            "limit": None,
        }:
            raise ValueError(f"Run settings differ from the frozen protocol: {arm}")
        captured = source.read_bytes()
        # An active writer can end the snapshot in the middle of a pending record.
        if not captured.endswith(b"\n"):
            captured = b"".join(captured.splitlines(keepends=True)[:-1])
        rows = [json.loads(line) for line in captured.splitlines()]
        keys = {(r["id"], r["seed"]) for r in rows}
        if len(keys) != len(rows) or not keys <= expected:
            raise ValueError(f"Conflicting response keys in {arm}")
        target = output / source.name
        target.write_bytes(captured)
        target.with_suffix(".design.json").write_bytes(
            source.with_suffix(".design.json").read_bytes()
        )
        paths[arm] = target
    if not paths:
        raise ValueError("No completed evaluation responses")
    report = evaluate(cases, paths)
    report["planned_pairs"] = len(expected)
    report["conclusion"] = conclusion(report)
    (output / "evaluation-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: report[key]
                for key in ("observed", "paired", "planned_pairs", "conclusion")
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path("data/evaluation.json"))
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    collect(args.cases, args.runs, args.output)


if __name__ == "__main__":
    main()
