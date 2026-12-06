"""Render repository figures and a Word report from saved paired counts."""

import argparse
import json
from math import exp
from pathlib import Path

import matplotlib.pyplot as plt

from summarize import conclusion

BLUE = "#3e8aff"
DARK = "#0d1524"
INK = "#142540"
LABELS = {
    "original": "Original",
    "sol": "Sol edit",
    "mit": "MIT edit",
    "thinking-off": "Thinking off",
}


def workflow():
    fig, ax = plt.subplots(figsize=(9, 2.65), layout="constrained", facecolor=DARK)
    ax.set(xlim=(0, 1), ylim=(0, 1), facecolor=DARK)
    ax.axis("off")
    ax.text(0.045, 0.85, "Weight editing in Qwen3.5-0.8B", color=BLUE, fontsize=15)
    for i, (title, subtitle) in enumerate(
        [
            ("Find a loop", "Read the tokens before a repeat"),
            ("Edit the weights", "Change selected MLP columns"),
            ("Compare answers", "Check repetition and accuracy"),
        ]
    ):
        x = 0.055 + i * 0.318
        ax.text(x, 0.49, title, color="white", fontsize=22, weight="medium")
        ax.text(x, 0.31, subtitle, color="#bdc9da", fontsize=11)
        ax.plot([x, x + 0.23], [0.20, 0.20], color="#3c5577", linewidth=2)
        if i < 2:
            ax.annotate(
                "",
                (x + 0.29, 0.20),
                (x + 0.236, 0.20),
                arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.6},
            )
    save(fig, "study_workflow")


def save(fig, name):
    fig.savefig(Path("figures") / f"{name}.png", dpi=180)
    svg = Path("figures") / f"{name}.svg"
    with plt.rc_context(
        {"svg.hashsalt": "qwen-weight-editing", "svg.fonttype": "none"}
    ):
        fig.savefig(svg, metadata={"Date": None})
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
    )
    plt.close(fig)


def plot_results(summary):
    metrics = [
        ("repeat", "total", "Repetition"),
        ("ended", "total", "Natural ending"),
        ("math_correct", "math", "Correct math"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.4), sharey=True, layout="constrained")
    arms = list(summary["arms"].items())
    for ax, (field, denominator, title) in zip(axes, metrics, strict=True):
        positions = list(range(len(arms)))
        fractions = [
            row[field] / row[denominator] if row[denominator] else 0 for _, row in arms
        ]
        colors = [BLUE if arm == "sol" else "#97a9bf" for arm, _ in arms]
        ax.barh(positions, fractions, color=colors, height=0.52)
        for index, (_, row) in enumerate(arms):
            ax.text(
                min(fractions[index] + 0.025, 0.83),
                index,
                f"{row[field]}/{row[denominator]}",
                va="center",
                color=INK,
                fontsize=11,
            )
        ax.set(
            xlim=(0, 1.12),
            xticks=(0, 0.5, 1),
            xticklabels=("0%", "50%", "100%"),
            yticks=positions,
            yticklabels=[LABELS[key] for key, _ in arms],
            title=title,
        )
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    save(fig, "paired_results")


def plot_probe():
    files = [
        Path("data") / file
        for file in ("activation-summary.json", "sol-activation-summary.json")
    ]
    before, after = [json.loads(path.read_text())["cases"] for path in files]
    rows = []
    for old, new in zip(before, after, strict=True):
        if any(old[key] != new[key] for key in ("id", "group", "positions")):
            raise ValueError("Probe checkpoints must match on archived boundaries")
        if old["group"] == "loop":
            rows.append(
                (
                    old["id"].rsplit("/", 1)[-1],
                    exp(old["target_log_probs"][1]),
                    exp(new["target_log_probs"][1]),
                )
            )
    fig, ax = plt.subplots(figsize=(8.9, 3.25), layout="constrained")
    for y, (case, baseline, edited) in enumerate(rows):
        ax.plot([baseline, edited], [y, y], color="#7593b8", lw=2, zorder=1)
        ax.scatter(
            baseline,
            y,
            s=125,
            facecolors="white",
            edgecolors=INK,
            linewidths=2,
            label="Original" if y == 0 else None,
            zorder=2,
        )
        ax.scatter(
            edited, y, s=45, c=BLUE, label="Sol edit" if y == 0 else None, zorder=3
        )
        ax.annotate(
            f"{(edited - baseline) * 100:+.1f} pp",
            (edited, y),
            xytext=(0, 11),
            textcoords="offset points",
            ha="center",
            color=INK,
        )
    ax.set(
        yticks=range(len(rows)),
        yticklabels=[f"GSM8K {case}" for case, _, _ in rows],
        xlim=(0, 1.05),
        xticks=[0, 0.25, 0.5, 0.75, 1],
        xticklabels=["0%", "25%", "50%", "75%", "100%"],
        xlabel="Probability of the token that starts the second copy",
    )
    ax.set_ylim(len(rows) - 0.57, -0.57)
    ax.set_title(
        "One edit, different effects at the start of a repeat",
        color=INK,
        loc="left",
        pad=17,
    )
    ax.grid(axis="x", alpha=0.22)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper right", bbox_to_anchor=(1, 1.18), frameon=False, ncols=2)
    save(fig, "repeat_onset")


def make_report(summary, study_notes):
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    doc.core_properties.author = "Isaac Goldin"
    doc.core_properties.title = "Can a targeted weight edit stop Qwen from looping?"
    body = doc.styles["Normal"]
    body.font.name, body.font.size = "Liberation Sans", Pt(11)
    body.paragraph_format.space_after = Pt(6)
    body.paragraph_format.line_spacing = 1.12
    for name in ("Title", "Heading 1", "Heading 2"):
        doc.styles[name].font.name = "Liberation Sans"
        doc.styles[name].font.color.rgb = RGBColor.from_string("142540")
    doc.styles["Title"].font.size = Pt(23)
    doc.styles["Heading 1"].font.size = Pt(15)
    doc.styles["Heading 1"].paragraph_format.space_before = Pt(12)
    doc.styles["Heading 1"].paragraph_format.space_after = Pt(5)
    for section in doc.sections:
        section.left_margin = section.right_margin = Inches(0.9)
        section.top_margin, section.bottom_margin = Inches(0.8), Inches(0.75)
        section.footer.paragraphs[0].add_run("Isaac Goldin, Qwen weight editing")
    doc.add_heading(doc.core_properties.title, 0)
    status = "Study report" if summary["paired"] == 64 else "Interim findings"
    doc.add_paragraph(f"Isaac Goldin, {status}", style="Subtitle")
    doc.add_heading("Abstract", 1)
    doc.add_paragraph(study_notes["abstract"])
    doc.add_picture("figures/study_workflow.png", width=Inches(6.2))
    doc.add_heading("Method", 1)
    for paragraph in study_notes["method"]:
        doc.add_paragraph(paragraph)
    doc.add_page_break()
    doc.add_heading("Results", 1)
    if summary["paired"]:
        doc.add_paragraph(
            f"The comparison contains {summary['paired']} matched question and seed pairs. "
            + conclusion(summary)
        )
        if next(iter(summary["arms"].values()))["labels"]:
            table = doc.add_table(rows=1, cols=5)
            table.style = "Light Shading Accent 1"
            for cell, label in zip(
                table.rows[0].cells,
                ("Condition", "Repeated", "Ended", "Math", "Non-math"),
                strict=True,
            ):
                cell.text = label
            for arm, row in summary["arms"].items():
                values = (
                    LABELS[arm],
                    f"{row['repeat']}/{row['total']}",
                    f"{row['ended']}/{row['total']}",
                    f"{row['math_correct']}/{row['math']}",
                    f"{row['labels_correct']}/{row['labels']}",
                )
                for cell, value in zip(table.add_row().cells, values, strict=True):
                    cell.text = value
        doc.add_picture("figures/paired_results.png", width=Inches(6.2))
        doc.add_paragraph(
            "Figure 1. Counts use the same question and seed pairs in every displayed condition."
        )
    for paragraph in study_notes["result"]:
        doc.add_paragraph(paragraph)
    doc.add_page_break()
    doc.add_heading("Where the edit changed the model", 1)
    doc.add_picture("figures/repeat_onset.png", width=Inches(6.2))
    doc.add_paragraph(
        "Figure 2. Repeat onset on three identical archived prefixes. pp denotes percentage points."
    )
    for paragraph in study_notes["probe"]:
        doc.add_paragraph(paragraph)
    doc.add_heading("Limitations", 1)
    for paragraph in study_notes["limits"]:
        doc.add_paragraph(paragraph)
    doc.add_heading("References", 1)
    for reference in (
        "Takehi et al. (2026). Sparks of Weight-Space Programming. https://rikiyat.github.io/blog/weight-space-programming/",
        "Yang et al. (2026). Steering Out of the Loop. https://arxiv.org/abs/2611.38097",
        "Cobbe et al. (2021). Training Verifiers to Solve Math Word Problems. https://arxiv.org/abs/2110.14168",
    ):
        doc.add_paragraph(reference)
    doc.save("docs/Qwen_Weight_Editing_Study.docx")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--notes", type=Path)
    args = parser.parse_args()
    workflow()
    plot_probe()
    if args.summary:
        summary = json.loads(args.summary.read_text())
        if summary["paired"]:
            plot_results(summary)
        if args.notes:
            make_report(summary, json.loads(args.notes.read_text()))


if __name__ == "__main__":
    main()
