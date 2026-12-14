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


def study_document(title, subtitle, date):
    from docx import Document
    from docx.enum.section import WD_SECTION_START
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    doc.core_properties.author = "Isaac Goldin"
    doc.core_properties.title = title
    roles = (
        ("Normal", 12, 0, 11, 1.5, False),
        ("Title", 24, 0, 7, 1.13, True),
        ("Subtitle", 14, 0, 14, 1.18, False),
        ("Heading 1", 16, 18, 7, 1.12, True),
        ("Heading 2", 12.5, 10, 4, 1.15, True),
        ("Caption", 11, 6, 10, 1.15, False),
        ("Footer", 10, 0, 0, 1, False),
    )
    for name, size, before, after, spacing, bold in roles:
        style = doc.styles[name]
        style.font.name, style.font.size = "Times New Roman", Pt(size)
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.font.bold, style.font.italic = bold, name == "Subtitle"
        for attribute in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            style.element.rPr.rFonts.attrib.pop(qn(f"w:{attribute}"), None)
        paragraph = style.paragraph_format
        paragraph.space_before, paragraph.space_after = Pt(before), Pt(after)
        paragraph.line_spacing = spacing
    title_style = doc.styles["Title"]
    for border in title_style.element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")

    cover = doc.sections[0]
    cover.page_width, cover.page_height = Inches(8.5), Inches(11)
    cover.left_margin = cover.right_margin = Inches(1.125)
    cover.top_margin, cover.bottom_margin = Inches(4.5), Inches(1)
    cover.footer_distance = Inches(0.5)
    for text, style in ((title, "Title"), (subtitle, "Subtitle")):
        doc.add_paragraph(text, style=style).alignment = WD_ALIGN_PARAGRAPH.CENTER
    byline = doc.add_paragraph()
    byline.add_run(f"Isaac Goldin\n{date}").font.size = Pt(11)
    byline.alignment = WD_ALIGN_PARAGRAPH.CENTER
    byline.paragraph_format.line_spacing = 1.18

    body = doc.add_section(WD_SECTION_START.NEW_PAGE)
    body.top_margin = Inches(1)
    number = OxmlElement("w:pgNumType")
    number.set(qn("w:start"), "1")
    body._sectPr.insert_element_before(number, "w:cols", "w:docGrid")
    body.footer.is_linked_to_previous = False
    footer = body.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    return doc


def style_study_tables(doc):
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

    for table in doc.tables:
        table.style = "Table Grid"
        props = table._tbl.tblPr
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            border = OxmlElement(f"w:{edge}")
            for key, value in (("val", "single"), ("sz", "4"), ("color", "D3D3D3")):
                border.set(qn(f"w:{key}"), value)
            borders.append(border)
        props.insert_element_before(borders, "w:tblLayout", "w:tblLook")
        margins = OxmlElement("w:tblCellMar")
        for edge, width in (("top", 75), ("bottom", 75), ("left", 100), ("right", 100)):
            margin = OxmlElement(f"w:{edge}")
            margin.set(qn("w:w"), str(width))
            margin.set(qn("w:type"), "dxa")
            margins.append(margin)
        props.insert_element_before(margins, "w:tblLook")
        for index, row in enumerate(table.rows):
            row_props = row._tr.get_or_add_trPr()
            row_props.append(OxmlElement("w:cantSplit"))
            if index == 0:
                row_props.append(OxmlElement("w:tblHeader"))
            for column, cell in enumerate(row.cells):
                if index == 0:
                    shading = OxmlElement("w:shd")
                    shading.set(qn("w:fill"), "EEEEEE")
                    cell._tc.get_or_add_tcPr().append(shading)
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.space_after = Pt(0)
                    paragraph.paragraph_format.line_spacing = 1.1
                    paragraph.paragraph_format.keep_with_next = (
                        index < len(table.rows) - 1
                    )
                    if column:
                        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for run in paragraph.runs:
                        run.font.size = Pt(11)
                        run.bold = index == 0


def make_report(summary, study_notes):
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches

    subtitle = (
        "A four-condition laptop study of Qwen3.5-0.8B"
        if summary["paired"] == 64
        else "Interim results from a laptop study of Qwen3.5-0.8B"
    )
    doc = study_document(
        "Can a targeted weight edit stop Qwen from looping?",
        subtitle,
        "December 6, 2026",
    )
    doc.add_heading("Abstract", 1)
    doc.add_paragraph(study_notes["abstract"])
    doc.add_heading("Methods", 1)
    for paragraph in study_notes["method"]:
        doc.add_paragraph(paragraph)
    doc.add_picture("figures/study_workflow.png", width=Inches(5.6))
    doc.paragraphs[-1].paragraph_format.line_spacing = 1
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_heading("Results", 1).paragraph_format.page_break_before = True
    if summary["paired"]:
        doc.add_paragraph(
            f"The comparison contains {summary['paired']} matched question and seed pairs. "
            + conclusion(summary)
        )
        if next(iter(summary["arms"].values()))["labels"]:
            doc.add_paragraph("Table 1. Scores on the matched prompts", style="Caption")
            table = doc.add_table(rows=1, cols=5)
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
        doc.add_picture("figures/paired_results.png", width=Inches(5.25))
        doc.paragraphs[-1].paragraph_format.line_spacing = 1
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.add_paragraph(
            "Figure 1. Counts use the same question and seed pairs in every displayed condition.",
            style="Caption",
        )
    for paragraph in study_notes["result"]:
        doc.add_paragraph(paragraph)
    doc.add_heading("Discussion", 1).paragraph_format.page_break_before = True
    doc.add_heading("Where the edit changed the model", 2)
    doc.add_picture("figures/repeat_onset.png", width=Inches(6.15))
    doc.add_paragraph(
        "Figure 2. Repeat onset on three identical archived prefixes. pp denotes percentage points.",
        style="Caption",
    )
    for paragraph in study_notes["probe"]:
        doc.add_paragraph(paragraph)
    doc.add_heading("Limitations", 1).paragraph_format.page_break_before = True
    for paragraph in study_notes["limits"]:
        doc.add_paragraph(paragraph)
    doc.add_heading("References", 1)
    for reference in (
        "Takehi et al. (2026). Sparks of Weight-Space Programming. https://rikiyat.github.io/blog/weight-space-programming/",
        "Yang et al. (2026). Steering Out of the Loop. https://arxiv.org/abs/2611.38097",
        "Cobbe et al. (2021). Training Verifiers to Solve Math Word Problems. https://arxiv.org/abs/2110.14168",
    ):
        doc.add_paragraph(reference)
    style_study_tables(doc)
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
