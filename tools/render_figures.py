"""Redraw the six README figures from the saved scores and two measurements."""

import json
import math
from pathlib import Path
from statistics import median

from svgkit import render

ROOT = Path(__file__).resolve().parents[1]
CAP = 32768
ARMS = ("original", "mit", "mit-direction-merged")
REPLAY_ARMS = ("original", "early-phase6", "mit-direction-only", "mit")


def load(name):
    return json.loads((ROOT / "data" / f"{name}.json").read_text())


FINAL = load("hybrid-confirmation-results")
CASES = sorted(load("hybrid-confirmation-design")["cases"], key=lambda c: c["dataset"])
EARLY = load("early-loop-edit-results")
COLUMNS = load("edit-columns")
REPLICATION = load("mit-replication-results")
SCORES = {pair["id"]: pair["32768"] for pair in REPLICATION["pairs"]}
MAP = load("repeat-map")
RUNS = MAP["alternating_new_repeat_lengths"]
CASE = MAP["example"]
EXAMPLE = CASE["id"]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def benchmark():
    seeds = FINAL["by_seed"]
    check(
        set(seeds) == {"0", "42"} and [c["dataset"] for c in CASES] == ["gsm8k"] * 4 + ["math500"] * 4,
        "Expected four questions from each dataset at both seeds",
    )
    check(len({c["id"] for c in CASES}) == 8, "Expected eight distinct questions")
    rows = []
    for seed in ("0", "42"):
        pairs = {p["id"]: p["32768"] for p in seeds[seed]["pairs"]}
        check(len(pairs) == len(seeds[seed]["pairs"]) == 8, "Missing matched questions")
        rows.append([pairs[c["id"]] for c in CASES])
    return [item for question in zip(*rows) for item in question]


def replay(arm):
    holdout, clean = (EARLY["groups"][key] for key in ("holdout", "clean"))
    runs = [holdout["scores"][arm][key] for key in holdout["case_ids"]]
    return (
        [not r["same_loop_returned"] and r["longest_repeat_tokens"] < 512 for r in runs],
        [r["finished"] for r in runs],
        [clean["scores"][arm][key]["correct_boxed_answer"] for key in clean["case_ids"]],
    )


def verify():
    pairs = benchmark()
    for arm, expected in zip(ARMS, [(1, 1, 9), (10, 13, 1), (10, 10, 4)]):
        rows = [p[arm] for p in pairs]
        counts = FINAL["counts"]["32768"]["all"][arm]
        check(
            all(r["capped"] == (r["n_tokens"] == CAP) and r["natural_end"] != r["capped"] for r in rows),
            "Revisit how to draw natural stops",
        )
        check(
            all(not r["correct"] and r["capped"] for r in rows if r["longest_repeat_tokens"] >= 512),
            "Update the loop symbol for a correct or uncapped response",
        )
        actual = (
            sum(r["correct"] for r in rows),
            sum(r["natural_end"] for r in rows),
            sum(r["longest_repeat_tokens"] >= 512 for r in rows),
        )
        check(
            actual == expected == (counts["correct"], counts["natural_end"], counts["sustained_loops"])
            and counts["n"] == len(rows) == 16,
            f"Benchmark counts changed for {arm}",
        )
    check(
        all(
            r["generated_tokens"] == 1024 and not r["correct_boxed_answer"]
            for arm in REPLAY_ARMS
            for r in EARLY["groups"]["holdout"]["scores"][arm].values()
        ),
        "Replay outcomes changed",
    )
    check(
        [sum(p["mit-direction-merged"]["correct"] for p in pairs[i::2]) for i in (0, 1)] == [5, 5],
        "Hybrid seed totals changed",
    )
    pilot = EARLY["fresh_comparison"]["scores"]
    check(
        all(len(pilot[arm]) == 4 for arm in ARMS)
        and [sum(r["correct"] for r in pilot[arm].values()) for arm in ARMS] == [0, 0, 1],
        "Pilot counts changed",
    )
    for arm, expected in zip(REPLAY_ARMS, [(1, 0, 2), (4, 0, 1), (4, 0, 4), (4, 0, 4)]):
        groups = replay(arm)
        check(
            all(len(row) == 4 for row in groups) and tuple(map(sum, groups)) == expected,
            f"Replay or clean scores changed for {arm}",
        )

    for arm, audit, changed in (
        ("mit", load("mit-edit-audit"), 130188),
        ("hybrid", EARLY["hybrid_checkpoint_audit"], 126410),
    ):
        tensors = audit["tensors"]
        check(sum(t["changed_entries"] for t in tensors.values()) == changed, f"{arm} audit changed")
        for layer, overlap in (("15", 10), ("19", 11)):
            entry = COLUMNS[layer][arm]
            columns = entry["columns"]
            tensor = tensors[f"model.language_model.layers.{layer}.mlp.down_proj.weight"]
            check(
                len(set(columns)) == len(columns) == tensor["changed_columns"] == 64
                and min(columns) >= 0
                and max(columns) < 3584
                and entry["rank_one_energy_fraction"] > 0.9999
                and len(shared(layer)) == overlap,
                f"Check {arm} layer {layer}",
            )

    check(MAP["window"] == 16 and RUNS.keys() == SCORES.keys() and len(RUNS) == 16, "Replication changed")
    for arm, expected in (("original", (416409, 497491, 1, 1)), ("mit", (126510, 310105, 8, 13))):
        rows = [pair[arm] for pair in SCORES.values()]
        for key, pair in RUNS.items():
            lengths = pair[arm]
            check(
                min(lengths) > 0
                and sum(lengths) == SCORES[key][arm]["n_tokens"]
                and all(n >= 16 for n in lengths[1::2]),
                f"Bad repeat map for {key}",
            )
        check(
            (*totals(arm), sum(r["correct"] for r in rows), sum(r["natural_end"] for r in rows)) == expected
            and REPLICATION["counts"]["2048"]["all"][arm]["correct"] == 0,
            f"Replication changed for {arm}",
        )
    capped = [sum(r["original"][1::2]) / CAP for r in RUNS.values() if sum(r["original"]) == CAP]
    rates = [sum(r["mit"][1::2]) / sum(r["mit"]) for r in RUNS.values()]
    check(
        len(capped) == 15
        and round(100 * min(capped)) == 63
        and round(100 * max(capped)) == 92
        and round(100 * median(rates)) == 22,
        "Repeat rates changed",
    )
    before, after = (SCORES[EXAMPLE][arm] for arm in ARMS[:2])
    check(
        EXAMPLE == "math500/test/algebra/2735.json"
        and CASE["fraction_complete_at_token"] == 699
        and CASE["occurrences"] == 1377
        and before["boxed"] is None
        and before["capped"]
        and before["n_tokens"] == CAP
        and after["n_tokens"] == 8142
        and after["correct"]
        and after["natural_end"]
        and after["boxed"] == CASE["fraction"] == r"\frac{11+9a}{20}",
        "Algebra example changed",
    )


def shared(layer):
    return set(COLUMNS[layer]["mit"]["columns"]) & set(COLUMNS[layer]["hybrid"]["columns"])


def totals(arm):
    lengths = [r[arm] for r in RUNS.values()]
    return sum(sum(row[1::2]) for row in lengths), sum(map(sum, lengths))


def heading(f, subtitle):
    f.text(2, 33, f.title, 31, weight="bold", track=-0.4)
    f.text(3, 64, subtitle, 18, "muted")


def tick(f, x, y, color="ink", size=6):
    f.path(
        f"M{x - size:.1f} {y}l{size * 0.7:.1f} {size * 0.65:.1f}l{size * 1.3:.1f} {-size * 1.4:.1f}",
        color,
        2.3,
    )


def segments(lengths):
    start = 0
    for i, n in enumerate(lengths):
        yield start, n, i % 2
        start += n


def groove(f, x, arm):
    # Constant pitch, with equal arc length per token along an Archimedean spiral.
    k = 4.8 / (2 * math.pi)

    def length(r):
        return (r * math.hypot(r, k) / k + k * math.asinh(r / k)) / 2

    unit = (length(112) - length(9)) / CAP

    def point(i):
        target = length(9) + i * unit
        r = math.sqrt(2 * k * target)
        r -= (length(r) - target) * k / math.hypot(r, k)
        angle = (r - 9) / k
        return f"{x + r * math.cos(angle):.1f} {125 + r * math.sin(angle):.1f}"

    paths = [[], []]
    for start, n, repeat in segments(RUNS[EXAMPLE][arm]):
        count = max(1, math.ceil(n * unit / 3))
        paths[repeat].append("M" + "L".join(point(start + n * j / count) for j in range(count + 1)))
    f.add(f'<g class="{arm}" style="transform-origin:{x}px 125px">')
    for parts, color, weight in zip(paths, ("blue", "orange"), (2, 3.7)):
        f.path("".join(parts), color, weight, attrs='style="stroke-linecap:butt"')
    f.add("</g>")


def cover(f):
    f.text(0, 105, "Qwen Weight", 72, weight="bold", track=-1.5)
    f.text(0, 179, "Editing", 72, weight="bold", track=-1.5)
    f.text(2, 224, "One algebra problem, two sets of weights.", 20)
    f.text(2, 253, "Thick orange marks repeated 16-token runs.", 19, "muted")
    for x, arm, label, result in (
        (586, "original", "Original Qwen", "cut off"),
        (841, "mit", "MIT patch", "solved"),
    ):
        groove(f, x, arm)
        f.text(x, 268, label, 20, weight="bold", anchor="middle")
        n = SCORES[EXAMPLE][arm]["n_tokens"]
        f.text(x, 294, f"{n:,} tokens, {result}", 18, "muted", anchor="middle")
    f.css(
        ".original{animation:spin 28s ease-out forwards}.mit{animation:spin 10s ease-out forwards}"
        "@keyframes spin{to{transform:rotate(360deg)}}"
    )


def strip(f, x, y, w, h, lengths):
    # New text is half height, so repeats still stand out without color.
    f.rect(x, y - h / 4, w * sum(lengths) / CAP, h / 2, "blue")
    spans = "".join(f"M{x + a * w / CAP:.2f} {y}h{n * w / CAP:.2f}" for a, n, old in segments(lengths) if old)
    f.path(spans, "orange", h, attrs='style="stroke-linecap:butt"')


def problem(f):
    heading(f, "Excerpts from one algebra problem. In the strips, tall orange marks repeated 16-token sequences.")
    f.path("M480 94V422", "faint", 1)
    for arm, x, label, result in (
        ("original", 4, "Original Qwen", "cut off without a box"),
        ("mit", 510, "MIT patch", "stopped with the right box"),
    ):
        f.text(x, 115, label, 24, weight="bold")
        n = SCORES[EXAMPLE][arm]["n_tokens"]
        f.rect(x, 358, 440, 15)
        strip(f, x, 365.5, 440, 15, RUNS[EXAMPLE][arm])
        f.path(f"M{x + 440} 354v23", "muted")
        f.text(x, 416, f"{n:,}", 34, weight="bold")
        f.text(x + (121 if arm == "original" else 97), 415, f"tokens, {result}", 19)
    f.text(4, 157, CASE["fraction"] + " …", 22, weight="monobold")
    f.text(444, 157, f"By token {CASE['fraction_complete_at_token']}", 19, "muted", "monobold", "end")
    f.text(4, 194, CASE["doubt"], 17.5, weight="mono")
    f.defs.append('<clipPath id="window"><rect y="218" width="295" height="110"/></clipPath>')
    f.add('<g clip-path="url(#window)"><g class="scroll">')
    for i in range(5):
        f.text(4, 238 + 28 * i, CASE["line"], 19, weight="mono")
    f.add("</g></g>")
    f.css(".scroll{animation:repeat 3.2s linear 5}@keyframes repeat{to{transform:translateY(-28px)}}")
    f.path("M286 219h8v105h-8", "orange", 2.5)
    f.text(366, 273, f"{CASE['occurrences']:,}", 35, weight="bold", anchor="middle")
    f.text(366, 298, "times in all", 17, "muted", anchor="middle")
    for i, line in enumerate(CASE["ending"]):
        if line:
            f.text(510, 157 + 34 * i, line, 21, weight="monobold" if i == 3 else "mono")
    f.rect(501, 228, 321, 42, "none", 3, f'stroke="{f.c["blue"]}" stroke-width="2.5"')
    tick(f, 843, 251, "blue", 10)
    f.text(510, 324, "The final box is what the grader reads.", 18, "muted")


def ring(f, x, y, r, color="faint", w=1.5):
    f.circle(x, y, r, "none", f'stroke="{f.c[color]}" stroke-width="{w}"')


def disc(f, x, y, r, correct, loop):
    color = "blue" if correct else "orange" if loop else "faint"
    f.circle(x, y, r, color)
    if correct:
        tick(f, x, y, "surface", min(7, r * 0.58))
    elif loop:
        for radius in (5, 9, 13):
            ring(f, x, y, radius, "surface", 1.4)
    else:
        f.circle(x, y, 2.3, "surface")


def records(f):
    heading(f, "48 runs. Each question has two discs per model, seed 0 on the left and seed 42 on the right.")
    pairs = benchmark()
    for x, label in ((276, "GSM8K"), (620, "MATH-500")):
        f.text(x, 112, label, 21, weight="bold", anchor="middle")
        f.path(f"M{x - 160} 125h320", "faint", 1)
    for x, y, label in ((833, 149, "Correct"), (920, 127, "Natural"), (920, 149, "stops")):
        f.text(x, y, label, 18, weight="bold", anchor="middle")
    for col, case in enumerate(CASES):
        x = 152 + 83 * col + 12 * (col // 4)
        label = Path(case["id"]).stem
        f.text(x, 149, label, 16, "muted", "mono", "middle")
        if col % 4:
            f.path(f"M{x - 41.5} 136v195", "track", 1)
    for i, (arm, label) in enumerate(zip(ARMS, ("Original", "MIT patch", "Hybrid"))):
        y = 186 + i * 62
        f.text(3, y + 7, label, 20, weight="bold")
        for j, pair in enumerate(pairs):
            x = 134 + 83 * (j // 2) + 12 * (j // 8) + 36 * (j % 2)
            r = pair[arm]
            ring(f, x, y, 16, "faint", 1.25)
            disc(
                f,
                x,
                y,
                round(16 * math.sqrt(r["n_tokens"] / CAP), 2),
                r["correct"],
                r["longest_repeat_tokens"] >= 512,
            )
        for metric, x in (("correct", 833), ("natural_end", 920)):
            f.text(x, y + 11, str(sum(p[arm][metric] for p in pairs)), 35, weight="bold", anchor="middle")
    for x, label, correct, loop in (
        (20, "Correct", True, False),
        (145, "Miss", False, False),
        (245, "Miss with a sustained loop", False, True),
    ):
        disc(f, x, 372, 15, correct, loop)
        f.text(x + 25, 378, label, 18)
    ring(f, 517, 372, 16)
    f.circle(517, 372, 8, "faint")
    f.text(543, 378, "Area = tokens used. Filled ring = 32,768 cap.", 18, "muted")


def edit(f):
    heading(
        f, "In both layers, each edit subtracts a multiple of one direction from 64 of 3,584 columns."
    )
    f.text(4, 111, "24 layers", 19, weight="bold")
    for i in range(24):
        y = 133 + i * 12
        active = i in (15, 19)
        if active or i in (0, 23):
            f.text(25, y + 5, str(i), 16, "ink" if active else "muted", "mono", "end")
        f.rect(37, y - 4, 79 if active else 67, 8, "blue" if active else "faint", 1.5)
    for layer, y in (("15", 147), ("19", 320)):
        start = 133 + int(layer) * 12
        f.path(f"M116 {start}C150 {start} 128 {y + 43} 174 {y + 43}", "muted", 1.6)
        f.path(f"M179 {y + 17}h-5v52h5", "muted", 1.6)
        f.text(185, y - 26, f"Layer {layer}", 24, weight="bold")
        f.text(792, y - 26, f"{len(shared(layer))}/64", 31, weight="bold", anchor="end")
        f.text(803, y - 26, "columns shared", 20)
        for i, (arm, label) in enumerate((("mit", "MIT"), ("hybrid", "Hybrid"))):
            top = y + i * 52
            f.text(185, top + 23, label, 19)
            f.rect(260, top, 695, 34, "track", 2)
            marks = "".join(f"M{260 + c * 695 / 3584:.2f} {top}v34" for c in COLUMNS[layer][arm]["columns"])
            f.path(marks, "blue" if arm == "mit" else "teal", 1.85, attrs='style="stroke-linecap:butt"')
        lines = "".join(f"M{260 + c * 695 / 3584:.2f} {y - 3}v92" for c in sorted(shared(layer)))
        f.path(lines, "ink", 1.5)
    f.text(260, 431, "column 0", 16, "muted", "mono")
    f.text(955, 431, "column 3,583", 16, "muted", "mono", "end")
    f.path("M186 451v17", "ink", 2)
    f.text(199, 466, "A line joining the strips marks a shared column. Nearby marks can merge.", 18, "muted")


def written(f):
    heading(f, "16 pairs of replies. Tall orange marks tokens in a 16-token sequence seen earlier in that reply.")
    for x, arm, label in ((4, "original", "Original Qwen"), (484, "mit", "MIT patch")):
        n, total = totals(arm)
        f.text(x, 125, label, 23, weight="bold")
        f.text(x + 440, 126, f"{n / total:.0%}", 42, weight="bold", anchor="end")
        correct = sum(pair[arm]["correct"] for pair in SCORES.values())
        tick(f, x + 9, 558)
        f.text(x + 27, 565, f"{correct} of 16 correct", 20, weight="bold")
        f.text(x + 440, 565, f"{n:,} of {total:,} repeated", 17, "muted", anchor="end")
        f.path(f"M{x + 440} 151v349", "muted", 1)
        for i, key in enumerate(SCORES):
            y = 166 + 21 * i
            lengths = RUNS[key][arm]
            strip(f, x, y, 440, 15, lengths)
            if SCORES[key][arm]["correct"]:
                tick(f, x + 440 * sum(lengths) / CAP + 12, y)
        f.text(x, 525, "0", 16, "muted", "mono")
        f.text(x + 440, 525, "32,768 tokens", 16, "muted", "mono", "end")


def replays(f):
    heading(
        f, "Each mark is one attempt. I replayed four loops and tested four separate questions from scratch."
    )
    for x, label in ((367, "Broke the loop"), (595, "Finished the replay"), (846, "Correct from scratch")):
        f.text(x, 123, label, 20, weight="bold", anchor="middle")
    for i, (arm, label) in enumerate(zip(REPLAY_ARMS, ("Original Qwen", "My edit", "Hybrid", "MIT patch"))):
        y = 171 + 63 * i
        if i == 1:
            f.rect(0, y - 29, 958, 58, "panel", 5)
            f.rect(0, y - 29, 4, 58, "muted", 2)
        f.text(17, y + 8, label, 22, weight="bold" if i == 1 else "regular")
        for j, (x, group) in enumerate(zip((367, 595, 846), replay(arm))):
            for k, passed in enumerate(group):
                cx = x - 91 + 37 * k
                if j == 0:
                    if passed:
                        f.path(f"M{cx + 7} {y + 11}a13 13 0 1 1 0 -22", "blue", 3)
                        f.path(f"M{cx - 2} {y}h18m-6 -5l6 5l-6 5", "blue", 2.5)
                    else:
                        ring(f, cx, y, 13, "orange", 3)
                        ring(f, cx, y, 7, "orange", 2)
                elif passed:
                    f.circle(cx, y, 13, "blue")
                    tick(f, cx, y, "surface")
                else:
                    f.circle(cx, y, 13, "orange_soft" if j == 2 else "track")
                    f.path(f"M{cx - 5} {y - 5}l10 10m0 -10l-10 10", "orange" if j == 2 else "muted", 2.5)
            f.text(x + 96, y + 10, f"{sum(group)}/4", 29, weight="bold", anchor="end")
    f.path("M724 94V381", "faint", 1.5)


if __name__ == "__main__":
    verify()
    for name, h, title, draw in (
        ("cover", 310, "Qwen Weight Editing", cover),
        ("one-problem", 440, "Original Qwen wrote the right fraction, then got stuck", problem),
        ("benchmark-48", 404, "Both edits got 10 of 16 right. MIT’s patch stopped more often.", records),
        ("the-edit", 480, "Both edits changed just two of Qwen’s 24 layers", edit),
        ("already-written", 588, "The share of repeated tokens fell from 84% to 41%", written),
        ("loops-vs-answers", 398, "My edit broke four loops. Qwen still ran out of tokens.", replays),
    ):
        render(ROOT / "figures", name, 960, h, title, draw)
