"""Render the long-budget report from verified matched results."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from render_study import BLUE, INK, save, study_document, style_study_tables

ARMS = ("original", "mit")
CAPS = ("2048", "32768")
ARM_LABELS = {"original": "Original weights", "mit": "MIT edit"}


def plot_comparison(groups, metrics, n, filename):
    fig, axes = plt.subplots(1, len(metrics), figsize=(8.6, 3.2), layout="constrained")
    for ax, (metric, title) in zip(axes, metrics, strict=True):
        for offset, arm, color in ((-0.17, "original", "#9aabc0"), (0.17, "mit", BLUE)):
            heights = [counts[arm][metric] for counts in groups.values()]
            bars = ax.bar(
                [offset, 1 + offset],
                heights,
                width=0.3,
                color=color,
                label=ARM_LABELS[arm],
            )
            ax.bar_label(
                bars,
                labels=[f"{height}/{n}" for height in heights],
                padding=4,
                color=INK,
            )
        ax.set(
            ylim=(0, n * 1.125),
            yticks=range(0, n + 1, n // 4),
            xticks=(0, 1),
            xticklabels=list(groups),
            title=title,
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside upper center",
        ncols=2,
        frameon=False,
    )
    save(fig, filename)


def paired_example(pairs):
    # Prefer a case where the edited model finished correctly and the original capped.
    return next(
        (
            row
            for row in pairs
            if row["32768"]["original"]["capped"]
            and row["32768"]["mit"]["natural_end"]
            and row["32768"]["mit"]["correct"]
        ),
        max(
            pairs,
            key=lambda row: abs(
                row["32768"]["original"]["n_tokens"] - row["32768"]["mit"]["n_tokens"]
            ),
        ),
    )


def paper(summary, confirmation=None, layer_results=None, hybrid_results=None):
    from docx.shared import Inches

    counts = summary["counts"]
    long = counts["32768"]["all"]
    first, edited = (long[arm] for arm in ARMS)
    direction = (
        edited["capped"] < first["capped"] and edited["correct"] > first["correct"]
    )
    finding = (
        "Both changes go in the same direction as MIT’s benchmark results."
        if direction
        else "The comparison falls short of the study criterion, which requires both fewer cap stops and more correct answers."
    )
    doc = study_document(
        "Testing MIT’s Qwen edit at 32,768 tokens",
        "A local replication with a hybrid checkpoint comparison"
        if hybrid_results
        else "A local reproduction of the published weight edit",
        "December 13, 2026" if hybrid_results else "December 7, 2026",
    )
    doc.add_heading("Abstract", 1)
    abstract = (
        "I tested whether MIT’s published edit helps Qwen3.5-0.8B finish math problems on a laptop. "
        f"At 32,768 tokens, the original answered {first['correct']}/16 questions correctly and "
        f"the published patch answered {edited['correct']}/16 correctly."
    )
    if hybrid_results:
        final = hybrid_results["counts"]["32768"]["all"]
        original, mit, hybrid = (
            final[arm] for arm in ("original", "mit", "mit-direction-merged")
        )
        abstract += (
            " In a separate comparison on eight new questions at two seeds, the original got "
            f"{original['correct']}/16 correct, the published patch got {mit['correct']}/16, "
            f"and the hybrid got {hybrid['correct']}/16. The published patch finished naturally "
            f"{mit['natural_end']}/16 times, compared with {hybrid['natural_end']}/16 for the hybrid."
        )
    doc.add_paragraph(abstract)
    doc.add_heading("Introduction", 1)
    doc.add_paragraph(
        "I saw a small Qwen model get stuck repeating calculations during an on-policy distillation study. "
        "That led me to test MIT’s published weight edit on Qwen3.5-0.8B. I raised the answer budget from "
        "2,048 to 32,768 tokens to see whether the edit helped the model finish and get more answers right."
    )
    doc.add_heading("Methods", 1)
    device = "CPU" if summary["manifests"]["original"]["gpu_layers"] == "0" else "CUDA"
    doc.add_paragraph(
        f"I tested the original Qwen3.5-0.8B and MIT’s published 50-pass edit as F16 GGUF files in llama.cpp b12756 "
        f"on {device}. I froze eight GSM8K and eight MATH-500 questions before generating any answers. Each checkpoint "
        "got one attempt per question, the same thinking-mode prompt, and seed 0. The sampler used temperature 0.6, "
        "top-p 0.95, top-k 20, and a presence penalty of 1.5."
    )
    doc.add_paragraph(
        "Both models could generate up to 32,768 tokens. I also scored the first 2,048 tokens of the same responses "
        "to show what was visible under the previous cap. The scorer reads the final boxed result and checks "
        "mathematical equivalence with math-verify 0.9.0. Repetition, natural endings, and correct answers are recorded separately."
    )
    doc.add_heading("Results", 1).paragraph_format.page_break_before = True
    doc.add_paragraph(
        f"At the full budget, the original capped on {first['capped']} of 16 questions and answered "
        f"{first['correct']} correctly. MIT’s edit capped on {edited['capped']} and answered {edited['correct']} "
        f"correctly. {finding}"
    )
    doc.add_picture("figures/mit_budget_comparison.png", width=Inches(6.25))
    doc.add_paragraph(
        "Figure 1. Counts at both budgets come from the same 16 prompts per checkpoint.",
        style="Caption",
    )
    doc.add_heading("Results by benchmark", 2)
    doc.add_paragraph(
        "Table 1. Outcomes by dataset and scoring budget", style="Caption"
    )
    table = doc.add_table(rows=1, cols=6)
    for cell, name in zip(
        table.rows[0].cells,
        ("Budget", "Dataset", "Condition", "Correct", "Capped", "Repeated"),
        strict=True,
    ):
        cell.text = name
    for cap in CAPS:
        for dataset in ("gsm8k", "math500"):
            for arm in ARMS:
                row = counts[cap][dataset][arm]
                values = (
                    f"{int(cap):,}",
                    "GSM8K" if dataset == "gsm8k" else "MATH-500",
                    "Original" if arm == "original" else "MIT edit",
                    *(
                        f"{row[key]}/{row['n']}"
                        for key in ("correct", "capped", "repeated")
                    ),
                )
                for cell, value in zip(table.add_row().cells, values, strict=True):
                    cell.text = value
    case = paired_example(summary["pairs"])
    doc.add_heading("One matched pair", 2)
    notes = []
    for arm in ARMS:
        row = case["32768"][arm]
        end = "hit the cap" if row["capped"] else "ended naturally"
        correctness = "scored correct" if row["correct"] else "did not score correct"
        notes.append(
            f"{ARM_LABELS[arm]} {end} after {row['n_tokens']:,} tokens and {correctness}."
        )
    doc.add_paragraph(
        f"For {case['id']}, " + notes[0][0].lower() + notes[0][1:] + " " + notes[1]
    )
    if confirmation:
        add_confirmation(doc, confirmation)
    if layer_results:
        add_layer_results(doc, *layer_results)
    if hybrid_results:
        add_hybrid_confirmation(doc, hybrid_results)
    doc.add_heading("Discussion", 1).paragraph_format.page_break_before = True
    doc.add_heading("What changed in the weights", 2)
    doc.add_paragraph(
        "MIT identified a direction associated with repeated reasoning and subtracted it from selected output columns "
        "in the feed-forward blocks of layers 15 and 19. The published tensors changed 130,188 stored values across "
        "128 columns. I verified the reconstructed tensors by hash and tested that fixed edit without training or "
        "asking another model to find it."
    )
    doc.add_heading("Limits of the comparison", 2)
    doc.add_paragraph(
        "The small, frozen sample and single draw per question make this a test of direction on the selected prompts. "
        "MIT sampled more responses across larger benchmarks in vLLM and reported MATH-500 accuracy rising from "
        "7.9% to 48.1%. llama.cpp uses F16 GGUF here and includes prompt tokens in the penalty history. Finishing "
        "more answers gives the model more chances to show its reasoning. The answer scores alone cannot separate "
        "that effect from a change in reasoning ability."
    )
    doc.add_heading("References", 1)
    doc.add_paragraph(
        "Takehi et al. (2026). Sparks of Weight-Space Programming. https://rikiyat.github.io/blog/weight-space-programming/"
    )
    doc.add_paragraph(
        "Goldin (2026). Can a targeted weight edit stop Qwen from looping? https://github.com/igoldin670/qwen-weight-editing"
    )
    style_study_tables(doc)
    doc.save("docs/Qwen_Weight_Editing_MIT_Replication.docx")


def add_confirmation(doc, confirmation):
    from docx.shared import Inches

    doc.add_heading(
        "Follow-up on fresh questions", 1
    ).paragraph_format.page_break_before = True
    doc.add_paragraph(
        "I froze four new GSM8K questions and four new MATH-500 questions, then ran each checkpoint twice "
        "per question with seeds 0 and 42. The same local CUDA runtime, prompt template, sampler, and "
        "32,768-token budget were used throughout."
    )
    doc.add_picture("figures/mit_two_seed_comparison.png", width=Inches(6.25))
    doc.add_paragraph(
        "Figure 2. Each seed includes the same eight questions for both checkpoints.",
        style="Caption",
    )
    doc.add_paragraph(
        f"Table {len(doc.tables) + 1}. Results by seed and pooled across both seeds",
        style="Caption",
    )
    table = doc.add_table(rows=1, cols=5)
    for cell, label in zip(
        table.rows[0].cells,
        ("Seed", "Checkpoint", "Correct", "Capped", "Repeated"),
        strict=True,
    ):
        cell.text = label
    for seed, run in (*confirmation["by_seed"].items(), ("Pooled", confirmation)):
        for arm in ARMS:
            row = run["counts"]["32768"]["all"][arm]
            values = (
                seed,
                ARM_LABELS[arm],
                *(
                    f"{row[key]}/{row['n']}"
                    for key in ("correct", "capped", "repeated")
                ),
            )
            for cell, value in zip(table.add_row().cells, values, strict=True):
                cell.text = value
    wins = sum(
        rows["mit"]["correct"] > rows["original"]["correct"]
        and rows["mit"]["capped"] < rows["original"]["capped"]
        for rows in (
            run["counts"]["32768"]["all"] for run in confirmation["by_seed"].values()
        )
    )
    doc.add_heading("What carried over", 2)
    pattern = (
        "Neither seed showed both higher accuracy and fewer token-limit stops.",
        "One seed showed both higher accuracy and fewer token-limit stops.",
        "The edit improved accuracy and reduced token-limit stops at both seeds.",
    )[wins]
    doc.add_paragraph(
        f"{pattern} The repetition detector marks a passage even if the model later moves on and finishes. "
        "The pooled counts come from two samples on each of eight questions. A larger sample is needed to "
        "estimate benchmark-wide performance."
    )


def add_layer_results(doc, ablation, fresh):
    labels = {
        "original": "Original weights",
        "mit-layer15": "Layer 15 only",
        "mit-layer19": "Layer 19 only",
        "mit": "Both layers",
    }
    ablation_pairs = [
        pair for run in ablation["by_seed"].values() for pair in run["pairs"]
    ]
    fresh_arms = ("mit-layer19", "mit")
    doc.add_heading(
        "Which layer helped Qwen finish?", 1
    ).paragraph_format.page_break_before = True
    doc.add_paragraph(
        "I applied the two parts of MIT’s patch separately to see what each layer contributed. "
        "All checkpoints used the same prompt, sampler, and 32,768-token limit. A sustained loop is "
        "four or more consecutive copies of the same block of 6 to 128 tokens."
    )
    comparisons = (
        (
            "Layer edits on the same eight questions",
            (
                "Each checkpoint answered the eight questions at seeds 0 and 42. Layer 19 alone got one "
                "more answer right than the full patch, while the full patch had fewer sustained loops."
            ),
            ablation,
            ablation_pairs,
            tuple(labels),
        ),
        (
            "Layer 19 versus both layers on 16 fresh questions",
            (
                "I froze eight new GSM8K and eight new MATH-500 questions and used seed 0. The full patch "
                "got every question right that layer 19 alone got right, plus two more."
            ),
            fresh,
            fresh["pairs"],
            fresh_arms,
        ),
    )
    for title, description, summary, pairs, arms in comparisons:
        counts = summary["counts"]["32768"]["all"]
        if set(counts) != set(arms) or len(pairs) != 16:
            raise ValueError(f"Expected 16 matched attempts for {title}")
        doc.add_heading(title, 2)
        doc.add_paragraph(description)
        doc.add_paragraph(
            f"Table {len(doc.tables) + 1}. Outcomes at the 32,768-token limit",
            style="Caption",
        )
        table = doc.add_table(rows=1, cols=4)
        headings = ("Checkpoint", "Correct", "Hit token limit", "Sustained loop")
        for cell, heading in zip(table.rows[0].cells, headings, strict=True):
            cell.text = heading
        for arm in arms:
            row = counts[arm]
            if row["n"] != len(pairs):
                raise ValueError(f"Incomplete comparison for {arm}")
            loops = sum(
                pair["32768"][arm]["longest_repeat_tokens"] > 0 for pair in pairs
            )
            values = (
                labels[arm],
                f"{row['correct']}/16",
                f"{row['capped']}/16",
                f"{loops}/16",
            )
            for cell, value in zip(table.add_row().cells, values, strict=True):
                cell.text = value

    doc.add_heading("Conclusion", 2)
    doc.add_paragraph(
        "I would keep both layer edits for this setup. On the fresh questions, the full patch finished five "
        "more responses. Brief or separated repeats remained common. The accuracy margin was two answers "
        "on a single draw per question, so I would treat it as evidence for this sample."
    )


def add_hybrid_confirmation(doc, results):
    from docx.opc.constants import RELATIONSHIP_TYPE
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor

    labels = {
        "original": "Original Qwen",
        "mit": "MIT patch",
        "mit-direction-merged": "Hybrid",
    }
    seeds = results["by_seed"]
    counts = {cap: results["counts"][cap]["all"] for cap in ("8192", "32768")}
    if (
        set(seeds) != {"0", "42"}
        or any(len(run["pairs"]) != 8 for run in seeds.values())
        or any(
            set(rows) != set(labels) or any(row["n"] != 16 for row in rows.values())
            for rows in counts.values()
        )
    ):
        raise ValueError("Expected 48 matched generations for the hybrid benchmark")

    doc.add_heading(
        "Final hybrid benchmark", 1
    ).paragraph_format.page_break_before = True
    doc.add_paragraph(
        "I combined MIT’s edit directions with columns I selected from Qwen’s activations. "
        "I compared this saved hybrid with original Qwen and the published MIT patch on four "
        "fresh GSM8K and four fresh MATH-500 questions. Each checkpoint received the same "
        "prompts, sampler, and 32,768-token limit at seeds 0 and 42."
    )
    doc.add_paragraph(
        f"Table {len(doc.tables) + 1}. Results across 16 attempts per checkpoint",
        style="Caption",
    )
    table = doc.add_table(rows=1, cols=5)
    headings = (
        "Checkpoint",
        "Correct, 8,192",
        "Correct, 32,768",
        "Natural stops",
        "Sustained loops",
    )
    for cell, heading in zip(table.rows[0].cells, headings, strict=True):
        cell.text = heading
    for arm, label in labels.items():
        short = counts["8192"][arm]
        full = counts["32768"][arm]
        values = (
            label,
            f"{short['correct']}/{short['n']}",
            *(
                f"{full[key]}/{full['n']}"
                for key in ("correct", "natural_end", "sustained_loops")
            ),
        )
        for cell, value in zip(table.add_row().cells, values, strict=True):
            cell.text = value
    caption = doc.add_paragraph(
        "The 8,192-token scores use the start of the same responses. Natural stops and "
        "sustained loops use the full response. A sustained loop here is an uninterrupted "
        "exact repetition spanning at least 512 tokens."
    )
    caption.paragraph_format.space_before = Pt(7)

    doc.add_heading("Accuracy by seed", 2)
    scores = {
        arm: [
            seeds[seed]["counts"]["32768"]["all"][arm]["correct"]
            for seed in ("0", "42")
        ]
        for arm in labels
    }
    hybrid_zero, hybrid_42 = scores["mit-direction-merged"]
    mit_zero, mit_42 = scores["mit"]
    doc.add_paragraph(
        f"The hybrid got {hybrid_zero}/8 correct at seed 0 and {hybrid_42}/8 at seed 42. "
        f"MIT’s patch scored {mit_zero}/8 and {mit_42}/8, respectively. MIT’s patch finished "
        "naturally more often and had fewer sustained loops on this sample. The 16 attempts per "
        "checkpoint cover eight distinct questions, so the results leave broader performance open."
    )

    paragraph = doc.add_paragraph()
    run = paragraph.add_run("Per-question scores and run receipts")
    run.font.color.rgb = RGBColor.from_string("245FAD")
    run.underline = True
    url = (
        "https://github.com/igoldin670/qwen-weight-editing/blob/main/"
        "data/hybrid-confirmation-results.json"
    )
    relationship = paragraph.part.relate_to(
        url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True
    )
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), relationship)
    link.append(run._r)
    paragraph._p.append(link)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--confirmation", type=Path)
    parser.add_argument(
        "--layer-results", type=Path, nargs=2, metavar=("ABLATION", "FRESH")
    )
    parser.add_argument("--hybrid-results", type=Path)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text())
    if len(summary["pairs"]) != 16 or any(
        row["n"] != 16 for cap in CAPS for row in summary["counts"][cap]["all"].values()
    ):
        raise ValueError("The matched evaluation must be complete before rendering")
    confirmation = None
    if args.confirmation:
        confirmation = json.loads(args.confirmation.read_text())
        seeds = confirmation["by_seed"]
        if set(seeds) != {"0", "42"} or any(
            len(run["pairs"]) != 8 for run in seeds.values()
        ):
            raise ValueError("Expected eight matched pairs for each of seeds 0 and 42")
        plot_comparison(
            {
                f"Seed {seed}": seeds[seed]["counts"]["32768"]["all"]
                for seed in ("0", "42")
            },
            (
                ("correct", "Correct answers"),
                ("capped", "Hit token limit"),
                ("repeated", "Exact repeats"),
            ),
            8,
            "mit_two_seed_comparison",
        )
    if not args.confirmation or not Path("figures/mit_budget_comparison.png").is_file():
        plot_comparison(
            {f"{int(cap):,} tokens": summary["counts"][cap]["all"] for cap in CAPS},
            (("capped", "Hit token limit"), ("correct", "Correct boxed answer")),
            16,
            "mit_budget_comparison",
        )
    layer_results = None
    if args.layer_results:
        layer_results = [json.loads(path.read_text()) for path in args.layer_results]
    hybrid_results = (
        json.loads(args.hybrid_results.read_text()) if args.hybrid_results else None
    )
    paper(summary, confirmation, layer_results, hybrid_results)


if __name__ == "__main__":
    main()
