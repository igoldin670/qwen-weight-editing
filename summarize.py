"""Re-score archived responses and summarize only prompt/seed pairs present in every arm."""

import argparse
import json
from pathlib import Path

from study import ARMS, read_jsonl, score


def evaluate(cases, results):
    cases = {case["id"]: case for case in cases}
    aligned = {}
    for arm, path in results.items():
        rows = read_jsonl(path)
        scores = {}
        for row in rows:
            case_id = row["id"]
            key = (case_id, row["seed"])
            if (
                key in scores
                or case_id not in cases
                or row["stop"] not in {"eos", "limit"}
            ):
                raise ValueError(f"Invalid row for {arm}: {key}")
            case = cases[case_id]
            metric = score(
                case, row["text"], row["tokens"], thinking=arm != "thinking-off"
            )
            scores[key] = {
                "kind": case["kind"],
                "repeat": metric["repeated"],
                "ended": row["stop"] == "eos",
                "correct": metric["correct"],
            }
        aligned[arm] = scores
    pairs = sorted(set.intersection(*(set(scores) for scores in aligned.values())))
    per_arm = {}
    for arm, scores in aligned.items():
        rows = [scores[key] for key in pairs]
        math = [row for row in rows if row["kind"] == "math"]
        labels = [row for row in rows if row["kind"] == "labels"]
        per_arm[arm] = {
            "total": len(rows),
            "repeat": sum(row["repeat"] for row in rows),
            "ended": sum(row["ended"] for row in rows),
            "capped": sum(not row["ended"] for row in rows),
            "math": len(math),
            "math_correct": sum(row["correct"] for row in math),
            "labels": len(labels),
            "labels_correct": sum(row["correct"] for row in labels),
        }
    report = {
        "paired": len(pairs),
        "observed": {arm: len(rows) for arm, rows in aligned.items()},
        "arms": per_arm,
        "changes": {},
    }
    if "original" in aligned:
        for arm, scores in aligned.items():
            if arm == "original":
                continue
            changes = [(key, aligned["original"][key], scores[key]) for key in pairs]
            report["changes"][arm] = {
                f"{metric}_{change}": [
                    list(key)
                    for key, before, after in changes
                    if before[metric] == previous and after[metric] != previous
                ]
                for metric in ("repeat", "ended", "correct")
                for change, previous in (("gained", False), ("lost", True))
            }
    return report


def conclusion(report):
    arms = report["arms"]
    if set(arms) != set(ARMS) or report["paired"] != 64:
        return "The four-arm evaluation is incomplete."
    original, edited = arms["original"], arms["sol"]
    if original["repeat"] < 3:
        return "The repetition test is inconclusive because the unedited model looped fewer than three times."
    if (
        original["repeat"] - edited["repeat"] >= 3
        and edited["ended"] >= original["ended"]
        and edited["math_correct"] >= original["math_correct"]
    ):
        return "The Sol edit met the predefined criteria on these evaluation prompts."
    return "The Sol edit fell short of the predefined criteria on these evaluation prompts."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True, metavar="ARM=JSONL")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = dict(entry.split("=", 1) for entry in args.run)
    if unknown := set(paths) - set(ARMS):
        parser.error(f"Unknown arms: {unknown}")
    report = evaluate(json.loads(args.cases.read_text()), paths)
    contents = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(contents)
    print(contents, end="")


if __name__ == "__main__":
    main()
