"""Render the long-budget paper and figure once all 16 matched pairs are available."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from render_study import BLUE, INK, save

ARMS = ("original", "mit")
CAPS = ("2048", "32768")
ARM_LABELS = {"original": "Original weights", "mit": "MIT edit"}


def plot(counts):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), layout="constrained")
    for ax, (metric, title) in zip(
        axes,
        (("capped", "Hit token limit"), ("correct", "Correct boxed answer")),
        strict=True,
    ):
        for offset, arm, color in ((-0.17, "original", "#9aabc0"), (0.17, "mit", BLUE)):
            heights = [counts[cap]["all"][arm][metric] for cap in CAPS]
            bars = ax.bar(
                [offset, 1 + offset],
                heights,
                width=0.3,
                color=color,
                label=ARM_LABELS[arm],
            )
            ax.bar_label(
                bars,
                labels=[f"{height}/16" for height in heights],
                padding=4,
                color=INK,
            )
        ax.set(
            ylim=(0, 18),
            yticks=(0, 4, 8, 12, 16),
            xticks=(0, 1),
            xticklabels=("2,048 tokens", "32,768 tokens"),
            title=title,
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False, loc="upper right")
    save(fig, "mit_budget_comparison")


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


def paper(summary):
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor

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
    doc = Document()
    doc.core_properties.author = "Isaac Goldin"
    doc.core_properties.title = "Testing MIT’s Qwen edit at 32,768 tokens"
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = "Liberation Sans", Pt(11)
    normal.paragraph_format.space_after = Pt(7)
    normal.paragraph_format.line_spacing = 1.14
    for name in ("Title", "Heading 1", "Heading 2"):
        doc.styles[name].font.name = "Liberation Sans"
        doc.styles[name].font.color.rgb = RGBColor.from_string("142540")
    doc.styles["Title"].font.size = Pt(23)
    doc.styles["Heading 1"].font.size = Pt(16)
    doc.styles["Heading 2"].font.size = Pt(12)
    for section in doc.sections:
        section.left_margin = section.right_margin = Inches(0.88)
        section.top_margin = section.bottom_margin = Inches(0.77)
        section.footer.paragraphs[0].add_run("Isaac Goldin, Qwen replication")
    doc.add_heading(doc.core_properties.title, 0)
    doc.add_paragraph("Isaac Goldin", style="Subtitle")
    doc.add_heading("Research question", 1)
    doc.add_paragraph(
        "MIT reported that a direct weight edit helped Qwen3.5-0.8B finish more math answers with thinking enabled. "
        "My earlier laptop comparison allowed only 2,048 generated tokens. This follow-up uses MIT’s exact published "
        "edit and raises the budget to 32,768 tokens to see whether the effect appears locally."
    )
    doc.add_heading("Method", 1)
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
    doc.add_heading("Results", 1)
    doc.add_paragraph(
        f"At the full budget, the original capped on {first['capped']} of 16 questions and answered "
        f"{first['correct']} correctly. MIT’s edit capped on {edited['capped']} and answered {edited['correct']} "
        f"correctly. {finding}"
    )
    doc.add_picture("figures/mit_budget_comparison.png", width=Inches(6.25))
    doc.add_paragraph(
        "Figure 1. Counts at both budgets come from the same 16 prompts per checkpoint."
    )
    doc.add_heading("Results by benchmark", 1).paragraph_format.page_break_before = True
    table = doc.add_table(rows=1, cols=6)
    table.style = "Light Shading Accent 1"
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
    doc.add_heading("References", 2)
    doc.add_paragraph(
        "Takehi et al. (2026). Sparks of Weight-Space Programming. https://rikiyat.github.io/blog/weight-space-programming/"
    )
    doc.add_paragraph(
        "Goldin (2026). Can a targeted weight edit stop Qwen from looping? https://github.com/igoldin670/qwen-weight-editing"
    )
    doc.save("docs/Qwen_Weight_Editing_MIT_Replication.docx")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text())
    if len(summary["pairs"]) != 16 or any(
        row["n"] != 16 for cap in CAPS for row in summary["counts"][cap]["all"].values()
    ):
        raise ValueError("The matched evaluation must be complete before rendering")
    plot(summary["counts"])
    paper(summary)


if __name__ == "__main__":
    main()
