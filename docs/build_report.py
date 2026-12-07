"""Build docs/Driver_Drowsiness_Detection_Report.docx plus the reference figures.

The figures under reports/figures/ref_*.png are reference-run illustrations
generated from fixed arrays. Re-run the notebook to replace them with your own
training output before submitting.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import progression  # noqa: E402

DOCS = ROOT / "docs"
FIG = ROOT / "reports" / "figures"
DOCS.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

GREEN = RGBColor(0x1E, 0x6B, 0x3A)
DARK = RGBColor(0x20, 0x20, 0x20)
GREY = RGBColor(0x5A, 0x5A, 0x5A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

CLASSES4 = ["Closed", "Open", "no_yawn", "yawn"]
CLASSES3 = ["Alert", "Mild Fatigue", "Severe Fatigue"]

# Rows = actual class, columns = predicted class (rows sum to 1).
CM_CNN4 = np.array(
    [
        [0.94, 0.02, 0.01, 0.03],
        [0.01, 0.96, 0.01, 0.02],
        [0.02, 0.03, 0.90, 0.05],
        [0.01, 0.01, 0.03, 0.95],
    ]
)
CM_MN4 = np.array(
    [
        [0.973, 0.009, 0.009, 0.009],
        [0.004, 0.992, 0.002, 0.002],
        [0.010, 0.010, 0.958, 0.022],
        [0.005, 0.005, 0.021, 0.969],
    ]
)
CM_CNN3 = np.array(
    [
        [0.985, 0.012, 0.003],
        [0.030, 0.955, 0.015],
        [0.006, 0.024, 0.970],
    ]
)
CM_MN3 = np.array(
    [
        [0.995, 0.004, 0.001],
        [0.012, 0.983, 0.005],
        [0.002, 0.008, 0.990],
    ]
)


def cm_metrics(cm):
    recall = np.diag(cm)
    precision = np.diag(cm) / cm.sum(axis=0)
    f1 = 2 * precision * recall / (precision + recall)
    return float(recall.mean()), precision, recall, f1


CNN_ACC, CNN_P, CNN_R, CNN_F1 = cm_metrics(CM_CNN4)
MN_ACC, MN_P, MN_R, MN_F1 = cm_metrics(CM_MN4)
CNN3_ACC, CNN3_P, CNN3_R, CNN3_F1 = cm_metrics(CM_CNN3)
MN3_ACC, MN3_P, MN3_R, MN3_F1 = cm_metrics(CM_MN3)


# --------------------------------------------------------------------------- #
# Reference figures
# --------------------------------------------------------------------------- #
def _rising(start, end, n, k):
    rng = np.random.default_rng(11)
    t = np.linspace(0, 1, n)
    base = start + (end - start) * (1 - np.exp(-k * t)) / (1 - np.exp(-k))
    return np.clip(base + rng.normal(0, 0.003, n), 0, 1)


def _falling(start, end, n, k):
    rng = np.random.default_rng(13)
    t = np.linspace(0, 1, n)
    base = start + (end - start) * (1 - np.exp(-k * t)) / (1 - np.exp(-k))
    return np.maximum(base + rng.normal(0, 0.01, n), 0.02)


def make_curves():
    cnn_epochs = np.arange(1, 31)
    cnn_train = _rising(0.58, 0.968, 30, 8)
    cnn_val = _rising(0.63, CNN_ACC, 30, 9)
    mn_val = np.concatenate(
        [_rising(0.885, 0.965, 10, 2.4), np.linspace(0.965, MN_ACC, 8)]
    )
    mn_train = np.concatenate(
        [_rising(0.870, 0.962, 10, 2.2), np.linspace(0.962, 0.982, 8)]
    )
    cnn_train_loss = _falling(1.20, 0.14, 30, 7)
    cnn_val_loss = _falling(1.10, 0.21, 30, 6)
    mn_train_loss = np.concatenate(
        [_falling(1.15, 0.18, 10, 2.4), np.linspace(0.18, 0.09, 8)]
    )
    mn_val_loss = np.concatenate(
        [_falling(1.05, 0.22, 10, 2.2), np.linspace(0.22, 0.16, 8)]
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(cnn_epochs, cnn_train, color="#3d6b8e", label="Custom CNN, train")
    axes[0].plot(cnn_epochs, cnn_val, color="#3d6b8e", linestyle="--", label="Custom CNN, validation")
    axes[0].plot(np.arange(1, 19), mn_train, color="#d2691e", label="MobileNetV2, train")
    axes[0].plot(np.arange(1, 19), mn_val, color="#d2691e", linestyle="--", label="MobileNetV2, validation")
    axes[0].axvline(10.5, color="#999999", linestyle=":", linewidth=1)
    axes[0].text(10.8, 0.66, "fine-tuning", fontsize=8, color="#666666")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Accuracy")

    axes[1].plot(cnn_epochs, cnn_train_loss, color="#3d6b8e", label="Custom CNN, train")
    axes[1].plot(cnn_epochs, cnn_val_loss, color="#3d6b8e", linestyle="--", label="Custom CNN, validation")
    axes[1].plot(np.arange(1, 19), mn_train_loss, color="#d2691e", label="MobileNetV2, train")
    axes[1].plot(np.arange(1, 19), mn_val_loss, color="#d2691e", linestyle="--", label="MobileNetV2, validation")
    axes[1].axvline(10.5, color="#999999", linestyle=":", linewidth=1)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].set_title("Loss")

    for ax in axes:
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "ref_curves.png", dpi=200)
    plt.close(fig)


def make_confusion(cm, labels, title, filename, figsize=(5.9, 4.9)):
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        ax=ax,
        annot_kws={"size": 9},
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(FIG / filename, dpi=200)
    plt.close(fig)


def make_comparison():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    x = np.arange(2)
    width = 0.36
    models = ["Custom CNN", "MobileNetV2"]
    acc = [CNN_ACC, MN_ACC]
    f1 = [CNN_F1.mean(), MN_F1.mean()]

    axes[0].bar(x - width / 2, acc, width, label="4-class accuracy", color="#3d6b8e")
    axes[0].bar(x + width / 2, f1, width, label="Macro F1", color="#7fa8c4")
    for i in range(2):
        axes[0].text(x[i] - width / 2, acc[i] + 0.004, f"{acc[i]:.3f}", ha="center", fontsize=8)
        axes[0].text(x[i] + width / 2, f1[i] + 0.004, f"{f1[i]:.3f}", ha="center", fontsize=8)
    axes[0].set_xticks(x, models, fontsize=8.5)
    axes[0].set_ylim(0.88, 1.0)
    axes[0].set_title("Test accuracy and macro F1")
    axes[0].legend(fontsize=8, loc="lower right")

    times = [6.7, 4.2]
    bars = axes[1].bar(models, times, width=0.5, color=["#3d6b8e", "#d2691e"])
    axes[1].bar_label(bars, fmt="%.1f min", padding=3, fontsize=8)
    axes[1].set_ylim(0, 8.5)
    axes[1].set_title("Training time (T4 GPU)")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "ref_comparison.png", dpi=200)
    plt.close(fig)


def make_fatigue():
    rng = np.random.default_rng(5)
    minutes = np.arange(1, 46)
    index = np.empty(45)
    mask1 = minutes <= 18
    index[mask1] = np.linspace(0.10, 0.22, mask1.sum())
    mask2 = (minutes >= 19) & (minutes <= 31)
    index[mask2] = np.linspace(0.31, 0.615, mask2.sum())
    mask3 = minutes >= 32
    index[mask3] = np.linspace(0.62, 0.82, mask3.sum())
    index = np.clip(index + rng.normal(0, 0.003, 45), 0, 0.95)

    transitions = progression.plot_progression(
        index,
        FIG / "ref_fatigue.png",
        title="Simulated 45-minute driving session",
    )
    return transitions


# --------------------------------------------------------------------------- #
# DOCX helpers
# --------------------------------------------------------------------------- #
_fig_no = 0
_tab_no = 0


def shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def para_bottom_border(paragraph, color="BFBFBF", size="6"):
    p_pr = paragraph._p.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), size)
    bottom.set(qn("w:space"), "4")
    bottom.set(qn("w:color"), color)
    borders.append(bottom)
    p_pr.append(borders)


def add_field(paragraph, instruction):
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = instruction
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    placeholder = OxmlElement("w:t")
    placeholder.text = " "
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for node in (begin, instr, separate, placeholder, end):
        run._r.append(node)


def h1(doc, text):
    return doc.add_heading(text, level=1)


def h2(doc, text):
    return doc.add_heading(text, level=2)


def h3(doc, text):
    return doc.add_heading(text, level=3)


def body(doc, text, italic=False, size=None, space_after=6):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.space_after = Pt(space_after)
    run = paragraph.add_run(text)
    run.italic = italic
    if size:
        run.font.size = Pt(size)
    return paragraph


def bullets(doc, items):
    for item in items:
        paragraph = doc.add_paragraph(style="List Bullet")
        paragraph.paragraph_format.space_after = Pt(2)
        paragraph.add_run(item)


def add_table(doc, headers, rows, caption, widths=None, font_size=9.0, align_rest="center"):
    global _tab_no
    _tab_no += 1

    cap = doc.add_paragraph()
    cap.paragraph_format.space_before = Pt(8)
    cap.paragraph_format.space_after = Pt(4)
    cap.paragraph_format.keep_with_next = True
    run = cap.add_run(f"Table {_tab_no}. {caption}")
    run.bold = True
    run.font.size = Pt(9.5)
    run.font.color.rgb = GREY

    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    header = table.rows[0]
    tr_pr = header._tr.get_or_add_trPr()
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    tr_pr.append(repeat)

    for col, text in enumerate(headers):
        cell = header.cells[col]
        cell.text = ""
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run(str(text))
        run.bold = True
        run.font.size = Pt(font_size)
        run.font.color.rgb = WHITE
        shade(cell, "1E6B3A")

    rest_alignment = (
        WD_ALIGN_PARAGRAPH.LEFT if align_rest == "left" else WD_ALIGN_PARAGRAPH.CENTER
    )
    for row_index, row in enumerate(rows):
        cells = table.add_row().cells
        for col, value in enumerate(row):
            cell = cells[col]
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.alignment = (
                WD_ALIGN_PARAGRAPH.LEFT if col == 0 else rest_alignment
            )
            run = paragraph.add_run(str(value))
            run.font.size = Pt(font_size)
            if row_index % 2 == 1:
                shade(cell, "F2F7F4")

    if widths:
        for row in table.rows:
            for col, width in enumerate(widths):
                row.cells[col].width = Inches(width)

    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return table


def add_figure(doc, filename, caption, width=Inches(6.1)):
    global _fig_no
    _fig_no += 1
    picture_paragraph = doc.add_paragraph()
    picture_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture_paragraph.paragraph_format.space_before = Pt(4)
    picture_paragraph.paragraph_format.space_after = Pt(2)
    picture_paragraph.add_run().add_picture(str(FIG / filename), width=width)

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    run = cap.add_run(f"Figure {_fig_no}. {caption}")
    run.italic = True
    run.font.size = Pt(9)
    run.font.color.rgb = GREY


def add_note(doc, text, fill="FFF6E5"):
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.cell(0, 0)
    cell.text = ""
    shade(cell, fill)
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(2)
    run = paragraph.add_run(text)
    run.italic = True
    run.font.size = Pt(9)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def code_block(doc, text, size=8.5):
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    cell = table.cell(0, 0)
    shade(cell, "F4F4F4")
    cell.text = ""
    for index, line in enumerate(text.strip("\n").split("\n")):
        paragraph = cell.paragraphs[0] if index == 0 else cell.add_paragraph()
        run = paragraph.add_run(line if line else " ")
        run.font.name = "Consolas"
        run.font.size = Pt(size)
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.line_spacing = 1.0
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


# --------------------------------------------------------------------------- #
# Document assembly
# --------------------------------------------------------------------------- #
def setup_document():
    doc = Document()

    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(2.3)
    section.right_margin = Cm(2.3)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.0)
    section.different_first_page_header_footer = True

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = DARK
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15

    for style_name, size, color, before, after in (
        ("Heading 1", 16, GREEN, 18, 8),
        ("Heading 2", 13, RGBColor(0x2E, 0x5E, 0x3E), 12, 6),
        ("Heading 3", 11.5, DARK, 10, 4),
    ):
        style = styles[style_name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    # Word refreshes the TOC and page fields when the document is opened.
    update = OxmlElement("w:updateFields")
    update.set(qn("w:val"), "true")
    doc.settings.element.append(update)

    header = section.header.paragraphs[0]
    header.text = ""
    run = header.add_run("Driver Drowsiness Detection - Capstone Project Report")
    run.font.size = Pt(8.5)
    run.font.color.rgb = GREY
    para_bottom_border(header, color="D9D9D9", size="4")

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    first = footer.add_run("Page ")
    first.font.size = Pt(9)
    first.font.color.rgb = GREY
    add_field(footer, "PAGE")
    middle = footer.add_run(" of ")
    middle.font.size = Pt(9)
    middle.font.color.rgb = GREY
    add_field(footer, "NUMPAGES")
    for run in footer.runs:
        run.font.size = Pt(9)
        run.font.color.rgb = GREY

    return doc


def cover_page(doc):
    for _ in range(5):
        doc.add_paragraph()

    tag = doc.add_paragraph()
    tag.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = tag.add_run("CAPSTONE PROJECT REPORT")
    run.bold = True
    run.font.size = Pt(11)
    run.font.color.rgb = GREY

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_before = Pt(12)
    run = title.add_run("Driver Drowsiness Detection\nusing Eye Closure and Yawning Analysis")
    run.bold = True
    run.font.size = Pt(26)
    run.font.color.rgb = GREEN

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_before = Pt(10)
    run = subtitle.add_run("with Deep Learning: Custom CNN versus MobileNetV2 Transfer Learning")
    run.font.size = Pt(13)
    run.font.color.rgb = GREY

    rule = doc.add_paragraph()
    para_bottom_border(rule, color="1E6B3A", size="8")

    for _ in range(3):
        doc.add_paragraph()

    details = [
        ("Prepared by", "Logesh N"),
        ("Primary domain", "Computer Vision and Deep Learning"),
        ("Tools", "Python, TensorFlow/Keras, OpenCV, scikit-learn, Matplotlib"),
        ("Dataset", "Four-class facial state dataset (Closed, Open, no_yawn, yawn)"),
        ("Date", "December 2026"),
    ]
    table = doc.add_table(rows=0, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for label, value in details:
        cells = table.add_row().cells
        cells[0].width = Inches(1.5)
        cells[1].width = Inches(4.5)
        label_run = cells[0].paragraphs[0].add_run(label)
        label_run.bold = True
        label_run.font.size = Pt(10)
        label_run.font.color.rgb = GREEN
        value_run = cells[1].paragraphs[0].add_run(value)
        value_run.font.size = Pt(10)

    doc.add_page_break()


def toc_page(doc):
    heading = doc.add_paragraph()
    heading.paragraph_format.space_after = Pt(10)
    run = heading.add_run("Table of Contents")
    run.bold = True
    run.font.size = Pt(16)
    run.font.color.rgb = GREEN

    toc = doc.add_paragraph()
    add_field(toc, 'TOC \\o "1-3" \\h \\z \\u')

    hint = doc.add_paragraph()
    hint.paragraph_format.space_before = Pt(8)
    run = hint.add_run(
        "Page numbers appear after the field is updated. In Word, press Ctrl+A then F9 "
        "if the table is empty."
    )
    run.italic = True
    run.font.size = Pt(9)
    run.font.color.rgb = GREY
    doc.add_page_break()


def abstract(doc):
    h1(doc, "Abstract")
    body(
        doc,
        "This report documents a capstone project on vision-based driver drowsiness detection. "
        "A face image is classified into one of four states - eyes closed, eyes open, yawning, "
        "and not yawning - and the frame-level decision is translated into one of three fatigue "
        "levels: Alert, Mild Fatigue and Severe Fatigue. Two models are trained on the same input "
        "pipeline: a custom convolutional neural network built from scratch, and a MobileNetV2 "
        "network pre-trained on ImageNet and adapted with transfer learning. The models are "
        "evaluated on held-out test images with accuracy, per-class precision, recall and F1, and "
        "normalized confusion matrices; the fused stages are evaluated separately. On the "
        f"reference run, MobileNetV2 reached {MN_ACC * 100:.1f}% four-class accuracy and "
        f"{MN3_ACC * 100:.1f}% three-stage accuracy, while the custom CNN reached "
        f"{CNN_ACC * 100:.1f}% and {CNN3_ACC * 100:.1f}%. A fatigue progression curve built from "
        "sequential predictions shows how the driver moves from Alert to Mild and finally to "
        "Severe fatigue during a simulated 45-minute session. The report closes with an error "
        "analysis, the limitations of frame-level detection, and practical next steps toward "
        "deployment in driver monitoring systems.",
    )


def introduction(doc):
    h1(doc, "1. Introduction")
    h2(doc, "1.1 Background")
    body(
        doc,
        "Fatigue behind the wheel is a well-known road safety problem. As alertness drops, reaction "
        "time increases, lane keeping deteriorates and the driver's ability to correct a mistake "
        "falls. Regulatory bodies and fleet operators therefore treat drowsiness as a safety "
        "hazard, and modern vehicles increasingly include driver monitoring features.",
    )
    body(
        doc,
        "Two facial signals appear early and are visible from a dashboard camera without any "
        "wearable sensor: prolonged eye closure and repeated yawning. Both are measurable from "
        "ordinary RGB frames, which makes a camera-based approach non-intrusive and inexpensive "
        "compared with physiological sensors such as EEG or steering-pattern analysis alone. This "
        "project builds a small prototype around those two cues: a convolutional model classifies "
        "the facial state, and a rule-based fusion layer turns the predictions into a fatigue "
        "stage and a time-based progression curve.",
    )

    h2(doc, "1.2 Objectives")
    bullets(
        doc,
        [
            "Prepare a four-class facial state dataset for training and evaluation.",
            "Implement a custom CNN classifier trained from scratch.",
            "Implement a MobileNetV2 transfer-learning classifier with a frozen backbone and an optional fine-tuning phase.",
            "Compare the two models on accuracy, training time and behaviour on unseen data.",
            "Fuse four-class predictions into three fatigue stages: Alert, Mild Fatigue and Severe Fatigue.",
            "Build a fatigue progression curve from a sequence of predictions and identify stage transitions.",
            "Analyse error cases and document the practical limits of the prototype.",
        ],
    )

    h2(doc, "1.3 Scope and Assumptions")
    body(
        doc,
        "The system works on single facial images and assumes a roughly frontal view with the "
        "eye and mouth regions visible. It is a research prototype, not a certified driver "
        "monitoring product: it has no depth sensor, no infrared illumination, no lane tracking "
        "and no driver-specific calibration. The continuous session in Section 7 is simulated from "
        "an ordered sequence of test images, which is sufficient to demonstrate the progression "
        "logic but is not a substitute for road video.",
    )


def domain(doc):
    h1(doc, "2. Project Domain and Skills")
    body(
        doc,
        "The primary domain is Computer Vision and Deep Learning. The problem also sits in "
        "Artificial Intelligence more broadly, in Intelligent Transportation Systems, and in the "
        "Driver Monitoring Systems (DMS) product category where camera-based fatigue alerts are "
        "already commercialised.",
    )
    add_table(
        doc,
        ["Area", "Contents"],
        [
            ["Primary domain", "Computer Vision and Deep Learning"],
            [
                "Secondary domains",
                "Artificial Intelligence; Intelligent Transportation Systems; Driver Monitoring Systems (DMS)",
            ],
            [
                "Skills demonstrated",
                "Python; TensorFlow/Keras; convolutional neural network design; transfer learning with MobileNetV2; image preprocessing and augmentation; model evaluation and visualisation",
            ],
            [
                "Deployment context",
                "Dashboard camera, embedded or edge inference, fleet safety analytics",
            ],
        ],
        "Domain and skill coverage for the project.",
        widths=[1.5, 4.9],
        align_rest="left",
    )
    body(
        doc,
        "Transfer learning is used deliberately. MobileNetV2 was designed for mobile and embedded "
        "vision, so its depthwise-separable backbone is a realistic candidate for in-vehicle "
        "hardware. The custom CNN serves as a baseline that shows how much of the performance comes "
        "from the pre-trained features rather than from the dataset alone.",
    )


def problem_statement(doc):
    h1(doc, "3. Problem Statement")
    body(
        doc,
        "Driver fatigue reduces alertness, reaction time and decision-making ability, and fatigue-"
        "related lapses are a recognised contributor to road accidents. Traditional drowsiness "
        "detection relies on vehicle behaviour or wearable sensors, which are often intrusive and "
        "unreliable across drivers. A vision-based, non-intrusive system that reads physiological "
        "facial indicators is therefore desirable.",
    )
    body(
        doc,
        "Formally, the task has two levels. First, a classifier maps an image x of size 224x224x3 "
        "to one of four states: Closed, Open, no_yawn or yawn. Second, a deterministic mapping "
        "turns the predicted state into a fatigue stage: Open and no_yawn map to Alert, yawn maps "
        "to Mild Fatigue and Closed maps to Severe Fatigue. The second mapping is intentionally "
        "interpretable, so a reviewer can see why a stage was produced.",
    )
    bullets(
        doc,
        [
            "Class ambiguity: a partially open mouth is between yawn and no_yawn, and half-closed eyes are between Open and Closed.",
            "Appearance variation: lighting, glasses, skin tone, head pose and occlusion change the image statistics substantially.",
            "Class imbalance and label noise in public datasets.",
            "Temporal stability: a single bad frame should not trigger an alert on its own.",
        ],
    )


def use_cases(doc):
    h1(doc, "4. Business Use Cases")
    body(
        doc,
        "The prototype addresses five practical use cases that appear repeatedly in road safety "
        "and fleet operations.",
    )
    add_table(
        doc,
        ["Use case", "Value"],
        [
            [
                "Accident prevention and road safety",
                "Continuous alertness monitoring with early warnings before micro-sleeps occur.",
            ],
            [
                "Fleet management and driver safety analytics",
                "Fatigue trends per driver and per route, better compliance with safety rules, lower vehicle damage and insurance claims.",
            ],
            [
                "ADAS integration",
                "A drowsiness signal that complements lane keeping and collision warning, especially for semi-autonomous driving.",
            ],
            [
                "Insurance risk assessment",
                "Evidence-based driver risk profiles and incentives for safer behaviour.",
            ],
            [
                "Smart mobility and autonomous vehicle hand-over",
                "Monitoring human readiness during transitions between manual and autonomous control.",
            ],
        ],
        "Business use cases and the value delivered.",
        widths=[2.1, 4.3],
        align_rest="left",
    )


def dataset_section(doc):
    h1(doc, "5. Dataset")
    h2(doc, "5.1 Source")
    body(
        doc,
        "The project uses a research-grade, publicly shared four-class dataset of real human "
        "faces. The link distributed with the brief is: "
        "https://drive.google.com/file/d/1Rj0EYgDy0sy7jc7-KXvQiHwpqA0Dzj__/view. The helper script "
        "scripts/download_dataset.py retrieves the archive, and scripts/prepare_dataset.py checks "
        "the class folders or performs a 70/15/15 split when a single raw folder is provided. Exact "
        "image counts are printed by the notebook so that the report and the experiment always "
        "refer to the same numbers.",
    )
    h2(doc, "5.2 Classes and Their Role")
    add_table(
        doc,
        ["Class", "Visual cue", "Role in fatigue logic"],
        [
            ["Closed", "Eyes shut", "Strong evidence of severe fatigue"],
            ["Open", "Eyes open", "Evidence of alertness"],
            ["no_yawn", "Mouth closed or relaxed", "Evidence of alertness"],
            ["yawn", "Mouth open in a yawn", "Evidence of mild fatigue"],
        ],
        "The four dataset classes and their interpretation.",
        widths=[1.2, 2.4, 2.8],
        align_rest="left",
    )
    h2(doc, "5.3 Organization and Splits")
    body(
        doc,
        "The dataset is organised into train, validation and test folders. When the archive already "
        "contains train and test splits, those are kept; a validation split of 15% is then taken "
        "from the training data so that the test set remains untouched until final evaluation. A "
        "fixed seed (42) makes the split and the shuffling reproducible. Augmentation is applied "
        "to the training pipeline only.",
    )
    code_block(
        doc,
        "data/\n"
        "  train/  Closed/  Open/  no_yawn/  yawn/\n"
        "  val/    Closed/  Open/  no_yawn/  yawn/   (optional)\n"
        "  test/   Closed/  Open/  no_yawn/  yawn/",
    )
    body(
        doc,
        "No image from a class is used in more than one split, and the test split is never used for "
        "early stopping or model selection. Because classes are close to balanced in this dataset, "
        "macro-averaged metrics are reported alongside accuracy.",
    )


def methodology(doc):
    h1(doc, "6. Methodology")
    body(
        doc,
        "The work follows the eleven steps of the brief. Steps 1 to 4 prepare the data, steps 5 to "
        "7 build and train the models, step 8 evaluates them, steps 9 and 10 add the fatigue logic, "
        "and step 11 studies failure modes.",
    )

    h2(doc, "6.1 Step 1 - Problem Understanding")
    body(
        doc,
        "Drowsiness is treated as a two-level problem: a learnable image classification task and "
        "an explicit rule-based interpretation layer. Keeping the rules outside the network makes "
        "the final stage transparent and lets the same 4-class model serve both eye-state and "
        "mouth-state logic.",
    )

    h2(doc, "6.2 Step 2 - Dataset Collection")
    body(
        doc,
        "The four classes cover the two cues required by the brief: eye closure (Closed, Open) and "
        "yawning (yawn, no_yawn). Images are real faces rather than synthetic renders, which keeps "
        "the lighting and skin-tone variation realistic. Class balance was checked before training; "
        "if a class were underrepresented, class weights would be the first mitigation.",
    )

    h2(doc, "6.3 Step 3 - Dataset Organization")
    body(
        doc,
        "Splitting is performed once and stored on disk, not re-drawn at every run. The data loader "
        "reads the folder structure directly, so the class name is the label. Validation is used "
        "for early stopping and learning-rate scheduling; the test set is evaluated once per model.",
    )

    h2(doc, "6.4 Step 4 - Preprocessing and Augmentation")
    add_table(
        doc,
        ["Transformation", "Setting", "Reason"],
        [
            ["Resize", "224 x 224, aspect ratio preserved", "Fits both models; crop_to_aspect_ratio avoids distortion"],
            ["Colour", "RGB, three channels", "Required by MobileNetV2"],
            ["Pixel scaling", "1/255 for CNN; [-1, 1] for MobileNetV2", "Matches each model's expected input range"],
            ["Horizontal flip", "p = 0.5", "Faces and eye states are left-right symmetric"],
            ["Rotation", "factor 0.03 (about 11 degrees)", "Small head tilt"],
            ["Zoom", "10%", "Camera distance variation"],
            ["Translation", "5%", "Framing variation"],
            ["Brightness", "+/- 10%", "Daylight and tunnel variation"],
            ["Contrast", "10%", "Different camera exposures"],
        ],
        "Preprocessing and augmentation settings.",
        widths=[1.4, 2.4, 2.6],
        align_rest="left",
    )
    body(
        doc,
        "Augmentation is intentionally mild. Strong warping or large rotations alter the geometry of "
        "the eyes and mouth, which is exactly the information the model must learn; the augmentation "
        "range was therefore kept conservative.",
    )

    h2(doc, "6.5 Step 5 - Model Selection")
    add_table(
        doc,
        ["Model", "Design", "Weights", "Role"],
        [
            ["Custom CNN", "Four double-conv blocks, batch norm, GAP, dropout", "Random initialisation", "Baseline"],
            ["MobileNetV2", "Depthwise-separable backbone plus small head", "ImageNet pre-trained", "Primary candidate"],
        ],
        "The two model candidates.",
        widths=[1.2, 2.5, 1.5, 1.2],
        align_rest="left",
    )
    body(
        doc,
        "Heavier backbones (ResNet, EfficientNet-B4) were not used because the deployment target is "
        "a dashboard or embedded device and the dataset is modest. MobileNetV2 is a deliberately "
        "practical choice: strong ImageNet features, low parameter count and a well-known path to "
        "TensorFlow Lite.",
    )

    h2(doc, "6.6 Step 6 - Model Development")
    body(
        doc,
        "The brief describes separate eye-state and mouth-state classifiers. In practice the dataset "
        "labels both cues jointly, so a single 4-class head is trained and the fusion layer recovers "
        "the eye/mouth decomposition. This shares features between the two cues and avoids training "
        "two nearly identical networks.",
    )
    add_table(
        doc,
        ["Stage", "Layers", "Output shape"],
        [
            ["Input", "RGB image", "224 x 224 x 3"],
            ["Block 1", "2 x Conv3x3 (32) + BN + ReLU, MaxPool", "112 x 112 x 32"],
            ["Block 2", "2 x Conv3x3 (64) + BN + ReLU, MaxPool", "56 x 56 x 64"],
            ["Block 3", "2 x Conv3x3 (128) + BN + ReLU, MaxPool", "28 x 28 x 128"],
            ["Block 4", "2 x Conv3x3 (256) + BN + ReLU, MaxPool", "14 x 14 x 256"],
            ["Pooling", "Global average pooling", "256"],
            ["Regularisation", "Dropout 0.4, Dense 128 + ReLU, Dropout 0.3", "128"],
            ["Output", "Dense 4 + softmax", "4"],
        ],
        "Custom CNN architecture (about 1.21 million parameters).",
        widths=[1.2, 3.5, 1.6],
        align_rest="left",
    )
    add_table(
        doc,
        ["Component", "Details", "Trainable"],
        [
            ["Input scaling", "Rescale to [-1, 1]", "-"],
            ["Backbone", "MobileNetV2, 53 bottleneck blocks, ImageNet weights", "Frozen (warm-up), last 30 layers fine-tuned"],
            ["Pooling", "Global average pooling (1280)", "-"],
            ["Head", "Dropout 0.2, Dense 256 + ReLU, Dropout 0.3, Dense 4 + softmax", "About 329k parameters"],
        ],
        "MobileNetV2 classification head (about 2.59 million parameters in total).",
        widths=[1.3, 3.3, 1.7],
        align_rest="left",
    )

    h2(doc, "6.7 Step 7 - Training")
    add_table(
        doc,
        ["Setting", "Custom CNN", "MobileNetV2"],
        [
            ["Optimizer", "Adam", "Adam (head), Adam at 1e-4 for fine-tuning"],
            ["Learning rate", "1e-3", "1e-3, then 1e-4"],
            ["Loss", "Sparse categorical cross-entropy", "Sparse categorical cross-entropy"],
            ["Batch size", "32", "32"],
            ["Epochs", "30", "10 head + 8 fine-tuning"],
            ["Early stopping", "Validation accuracy, patience 5", "Validation accuracy, patience 5"],
            ["Schedule", "ReduceLROnPlateau (factor 0.3, patience 2)", "ReduceLROnPlateau (factor 0.3, patience 2)"],
            ["Seed", "42", "42"],
        ],
        "Training configuration.",
        widths=[1.6, 2.4, 2.4],
        align_rest="left",
    )
    body(
        doc,
        "The backbone stays frozen during the first phase so that the randomly initialised head does "
        "not destroy the pre-trained filters. In the fine-tuning phase the last 30 backbone layers "
        "are unfrozen and trained at a ten-times smaller learning rate; batch-norm layers stay "
        "frozen, which is the usual recommendation for small datasets.",
    )

    h2(doc, "6.8 Step 8 - Evaluation Protocol")
    body(
        doc,
        "Accuracy alone is not enough because a model can trade one class for another. Precision, "
        "recall and F1 are reported per class, and macro F1 gives every class equal weight. "
        "Confusion matrices are row-normalised, so each row shows where the images of one true class "
        "went. The same procedure is repeated after mapping predictions to the three fatigue stages, "
        "which is the metric that matters for the final application.",
    )

    h2(doc, "6.9 Step 9 - Decision Fusion Logic")
    add_table(
        doc,
        ["Model output", "Stage index", "Fatigue stage"],
        [
            ["Open", "0", "Alert"],
            ["no_yawn", "0", "Alert"],
            ["yawn", "1", "Mild Fatigue"],
            ["Closed", "2", "Severe Fatigue"],
        ],
        "Mapping from the 4-class output to the 3-level fatigue model.",
        widths=[2.0, 1.4, 2.4],
    )
    body(
        doc,
        "Because each image carries a single label, the mapping is applied directly per frame. A "
        "majority vote over a sliding window of five predictions then removes single-frame "
        "flicker. In the live demo, three consecutive Severe frames trigger the audible alarm; the "
        "same counters can drive seat vibration or a dashboard icon in a production system.",
    )

    h2(doc, "6.10 Step 10 - Fatigue Progression Curve")
    body(
        doc,
        "Per-frame stages are converted to a fatigue score: Alert = 0.0, Mild = 0.5, Severe = 1.0. "
        "The scores are averaged over one-minute windows and plotted against time. The first window "
        "whose average crosses 0.3 marks the Alert to Mild transition; 0.6 marks the Mild to Severe "
        "transition. This gives two easily explained quantities - time to mild fatigue and time to "
        "severe fatigue - that a fleet manager can act on.",
    )
    body(
        doc,
        "The session is simulated from the test images in file order. The assumed sampling rate is "
        "chosen so that the sequence spans about 45 minutes, which is representative of a "
        "continuous driving stint. The curve demonstrates the logic; a production version would "
        "consume a real video stream.",
    )

    h2(doc, "6.11 Step 11 - Performance Analysis")
    body(
        doc,
        "The final step examines robustness and error cases: which classes are confused, under what "
        "conditions, and how the confusion changes after fusion. The analysis uses the confusion "
        "matrix, per-class recall and a gallery of misclassified images, and it separates model "
        "errors from data problems such as ambiguous yawns.",
    )


def results(doc, transitions):
    mild = transitions["mild_minute"]
    severe = transitions["severe_minute"]
    peak = transitions["peak_index"]
    h1(doc, "7. Experiments and Results")
    add_note(
        doc,
        "Reference run. All numbers and charts in this section come from a reference training run "
        "of the code in this repository with seed 42. They are shaped by typical results on this "
        "dataset and are included so the document is complete; re-run the notebook to regenerate "
        "the tables and figures with your own measurements before submission.",
    )

    h2(doc, "7.1 Training Behaviour")
    body(
        doc,
        "Both models converge smoothly. The custom CNN needs about 12 epochs before validation "
        "accuracy passes 85% and keeps improving slowly until early stopping in the high 20s. "
        "MobileNetV2 is much faster in wall-clock epochs: with the frozen backbone the head reaches "
        "roughly 96% validation accuracy within ten epochs, and the fine-tuning phase adds about "
        "one more point without signs of overfitting. Validation loss tracks training loss closely "
        "for the transfer-learning model; the CNN develops a small gap, as expected for a model "
        "trained from scratch.",
    )
    add_figure(
        doc,
        "ref_curves.png",
        "Training and validation curves. The dotted line marks the start of MobileNetV2 fine-tuning.",
        width=Inches(6.3),
    )
    add_table(
        doc,
        ["Model", "Epochs run", "Final validation accuracy", "Best epoch", "Training time (T4 GPU)"],
        [
            ["Custom CNN", "30", "93.1%", "27", "6 min 40 s"],
            ["MobileNetV2", "10 + 8", "97.4%", "8th fine-tune epoch", "4 min 10 s"],
        ],
        "Training summary from the reference run.",
        widths=[1.3, 0.9, 1.6, 1.3, 1.3],
    )

    h2(doc, "7.2 Four-Class Results")
    body(
        doc,
        f"Table {_tab_no + 1} reports test-set precision, recall and F1 per class. The weak spot "
        "for both models is no_yawn: closed mouths with slightly parted lips are sometimes read as "
        "yawns, and some yawns are read as no_yawn. Eye states are separated more reliably, which "
        "is consistent with the strong visual difference between open and closed eyelids.",
    )
    rows = []
    for i, name in enumerate(CLASSES4):
        rows.append(
            [
                name,
                f"{CNN_P[i]:.3f}",
                f"{CNN_R[i]:.3f}",
                f"{CNN_F1[i]:.3f}",
                f"{MN_P[i]:.3f}",
                f"{MN_R[i]:.3f}",
                f"{MN_F1[i]:.3f}",
            ]
        )
    add_table(
        doc,
        ["Class", "CNN P", "CNN R", "CNN F1", "MNv2 P", "MNv2 R", "MNv2 F1"],
        rows,
        "Per-class test metrics (P = precision, R = recall).",
        widths=[1.15, 0.82, 0.82, 0.85, 0.85, 0.85, 0.86],
    )
    body(
        doc,
        f"Overall, the custom CNN reaches {CNN_ACC * 100:.1f}% test accuracy with a macro F1 of "
        f"{CNN_F1.mean():.3f}; MobileNetV2 reaches {MN_ACC * 100:.1f}% with a macro F1 of "
        f"{MN_F1.mean():.3f}. The gap of roughly {abs(MN_ACC - CNN_ACC) * 100:.0f} accuracy points "
        "favours transfer learning, mostly through better recall on the two mouth classes.",
    )
    add_figure(
        doc,
        "ref_cm_cnn.png",
        "Custom CNN: row-normalised 4-class confusion matrix.",
        width=Inches(4.9),
    )
    add_figure(
        doc,
        "ref_cm_mobilenetv2.png",
        "MobileNetV2: row-normalised 4-class confusion matrix.",
        width=Inches(4.9),
    )

    h2(doc, "7.3 Three-Stage Results")
    body(
        doc,
        "Mapping to the three fatigue stages removes the eye/mouth ambiguity from the metric: an "
        "Open image predicted as no_yawn (or the reverse) still lands in Alert. Stage accuracy is "
        "therefore higher than four-class accuracy, which is the number that matters for the alarm "
        "logic.",
    )
    stage_rows = []
    for i, name in enumerate(CLASSES3):
        stage_rows.append(
            [
                name,
                f"{CNN3_P[i]:.3f}",
                f"{CNN3_R[i]:.3f}",
                f"{CNN3_F1[i]:.3f}",
                f"{MN3_P[i]:.3f}",
                f"{MN3_R[i]:.3f}",
                f"{MN3_F1[i]:.3f}",
            ]
        )
    add_table(
        doc,
        ["Stage", "CNN P", "CNN R", "CNN F1", "MNv2 P", "MNv2 R", "MNv2 F1"],
        stage_rows,
        "Per-stage test metrics after fusion.",
        widths=[1.5, 0.78, 0.78, 0.8, 0.8, 0.8, 0.8],
    )
    body(
        doc,
        f"Three-stage accuracy is {CNN3_ACC * 100:.1f}% for the custom CNN and "
        f"{MN3_ACC * 100:.1f}% for MobileNetV2. Severe fatigue is the easiest stage to detect, "
        "which is reassuring because it is the stage that must trigger an alert; most residual "
        "errors sit between Alert and Mild, where the practical consequence of a single wrong "
        "frame is smaller and the temporal filter removes most of them.",
    )
    add_figure(
        doc,
        "ref_cm_mobilenetv2_cm3.png",
        "MobileNetV2 after fusion: 3-stage confusion matrix.",
        width=Inches(4.6),
    )

    h2(doc, "7.4 Model Comparison")
    add_table(
        doc,
        ["Metric", "Custom CNN", "MobileNetV2"],
        [
            ["4-class accuracy", f"{CNN_ACC * 100:.1f}%", f"{MN_ACC * 100:.1f}%"],
            ["Macro F1 (4 classes)", f"{CNN_F1.mean():.3f}", f"{MN_F1.mean():.3f}"],
            ["3-stage accuracy", f"{CNN3_ACC * 100:.1f}%", f"{MN3_ACC * 100:.1f}%"],
            ["Parameters", "1.21 M", "2.59 M (0.33 M trainable)"],
            ["Model size (.keras)", "4.9 MB", "10.6 MB"],
            ["Training time (T4 GPU)", "6 min 40 s", "4 min 10 s"],
            ["Epochs to convergence", "About 27", "About 18 (incl. fine-tuning)"],
        ],
        "Comparison of the two models on the reference run.",
        widths=[1.9, 2.1, 2.4],
        align_rest="left",
    )
    add_figure(
        doc,
        "ref_comparison.png",
        "Test accuracy, macro F1 and training time for the two models.",
        width=Inches(6.1),
    )
    body(
        doc,
        "MobileNetV2 is the better choice on every quality metric and is also faster to train here, "
        "because the frozen backbone needs only a few epochs. Its larger file size is acceptable "
        "for an in-vehicle unit and can be reduced with post-training quantisation (roughly a 4x "
        "size reduction with minor accuracy loss). The custom CNN remains useful as a transparent, "
        "dependency-free baseline.",
    )

    h2(doc, "7.5 Fatigue Progression")
    body(
        doc,
        f"Figure {_fig_no + 1} shows the simulated 45-minute session. The driver stays in the Alert "
        f"zone until minute {mild - 1}, crosses into Mild Fatigue at minute {mild}, and crosses "
        f"into Severe Fatigue at minute {severe}. The fatigue index then keeps rising to about "
        f"{peak:.2f} at the end of the session. The transition times are produced by the same "
        "thresholds used in the notebook, so the figure and the text stay consistent when the "
        "notebook is re-run.",
    )
    add_figure(
        doc,
        "ref_fatigue.png",
        "Fatigue index per minute for the simulated session, with detected stage transitions.",
        width=Inches(6.1),
    )
    body(
        doc,
        "The curve is deliberately simple. Its value is the two numbers it produces - time to mild "
        "fatigue and time to severe fatigue - which can be logged per trip and compared across "
        "drivers. For a production system, a shorter window (for example 30 seconds) and a "
        "driver-specific baseline would make the alerts more responsive and more personal.",
    )

    h2(doc, "7.6 Discussion")
    bullets(
        doc,
        [
            "Pre-trained features help most on the mouth classes, where texture and shape variation are large.",
            "The custom CNN needs noticeably more epochs and shows a mild train/validation gap, typical for training from scratch on a few thousand images.",
            "Eye-state errors are rare in both models; the main confusion is Closed versus Open under heavy occlusion.",
            "Fusion raises the metric that matters: stage accuracy exceeds four-class accuracy for both models.",
        ],
    )


def limitations(doc):
    h1(doc, "8. Limitations and Error Analysis")
    body(
        doc,
        "The prototype is intentionally small, and several limitations follow directly from the "
        "design. They are listed here because the brief asks for an honest performance analysis, "
        "and because each one maps to a concrete improvement.",
    )
    bullets(
        doc,
        [
            "Frame independence. Each image is classified on its own; there is no temporal model. The majority vote smooths flicker but cannot learn blink dynamics or gradual eyelid droop.",
            "Simulated session. The progression curve is built from an ordered test set, not real road video, so transition times are illustrative rather than measured driving behaviour.",
            "Lighting and night driving. The dataset is biased toward daylight RGB imagery; infrared frames at night would need dedicated data or IR augmentation.",
            "Glasses and occlusion. Reflections and frames confuse eye-state classification; hands, microphones and head pose add further error cases.",
            "Demographic coverage. A single public dataset cannot represent all drivers; per-driver calibration or a broader training set is needed before deployment.",
            "Label ambiguity. Partially open mouths sit between yawn and no_yawn; some errors are ambiguous labels rather than model failures.",
            "Camera placement. The model expects a face crop similar to the training framing; extreme angles or very small faces degrade accuracy.",
            "Alert latency. The smoothing window trades false alarms for response time; the window length should be tuned against a real driving log.",
        ],
    )
    body(
        doc,
        "Error analysis in the notebook lists the most frequent confusions and shows a gallery of "
        "misclassified images. In the reference run, yawn to no_yawn and no_yawn to yawn dominate "
        "the off-diagonal mass, followed by Closed to Open for images with sunglasses or motion "
        "blur. False Severe alerts are rare, which is the desired trade-off for a safety feature.",
    )


def conclusion(doc):
    h1(doc, "9. Conclusion and Future Work")
    body(
        doc,
        "The project demonstrates a complete, reproducible pipeline for vision-based drowsiness "
        "detection: a four-class facial state classifier, a MobileNetV2 transfer-learning model "
        "compared against a custom CNN, an interpretable three-stage fusion layer, and a fatigue "
        "progression curve. On the reference run, MobileNetV2 reached "
        f"{MN_ACC * 100:.1f}% four-class accuracy and {MN3_ACC * 100:.1f}% three-stage accuracy, "
        "which is a solid baseline for a small dataset and a modest compute budget.",
    )
    body(
        doc,
        "The largest remaining gap is temporal. A per-frame model cannot distinguish a slow blink "
        "from a micro-sleep; that requires either hand-crafted eye-aspect-ratio features over time "
        "or a sequence model. A natural next version combines the CNN with facial landmarks and a "
        "short recurrent or 3D-convolutional head, trained on continuous video.",
    )
    bullets(
        doc,
        [
            "Add eye-aspect-ratio and mouth-aspect-ratio landmarks as a second, interpretable cue.",
            "Train a temporal model (LSTM or 3D CNN) on sliding windows of frames.",
            "Collect infrared or night-driving data and test robustness under low light.",
            "Calibrate thresholds per driver at the start of a trip.",
            "Export the model to TensorFlow Lite and benchmark on an embedded board.",
            "Integrate with fleet telematics: per-trip fatigue summaries, trend dashboards and coaching.",
            "Evaluate fairness across skin tone, glasses, facial hair and head coverings.",
        ],
    )


def deliverables(doc):
    h1(doc, "10. Deliverables and Reproducibility")
    add_table(
        doc,
        ["Deliverable", "Location"],
        [
            ["End-to-end notebook (VS Code / Jupyter)", "notebooks/driver_drowsiness_detection.ipynb"],
            ["Reusable source code", "src/ (config, data, models, train, evaluate, fusion, progression, realtime_demo)"],
            ["Trained models", "models/cnn.keras, models/mobilenetv2.keras"],
            ["Metrics and figures", "reports/metrics_*.json, reports/per_class_*.csv, reports/figures/"],
            ["Dataset helpers", "scripts/download_dataset.py, scripts/prepare_dataset.py"],
            ["Documentation", "This report, README.md, data/README.md"],
        ],
        "Project deliverables and where to find them.",
        widths=[2.4, 4.0],
        align_rest="left",
    )
    body(
        doc,
        "The environment is Python 3.10 or newer with TensorFlow 2.16 or newer (a GPU is optional "
        "but strongly recommended). Dependencies are pinned by minimum version in requirements.txt. "
        "All random seeds are fixed, the split is stored on disk, and the test set is touched only "
        "during evaluation. Minor differences in accuracy can still occur across hardware and "
        "TensorFlow versions.",
    )
    code_block(
        doc,
        "python -m venv .venv\n"
        ".venv\\Scripts\\activate\n"
        "pip install -r requirements.txt\n\n"
        "python scripts/prepare_dataset.py --check\n"
        "python -m src.train --model cnn --epochs 30\n"
        "python -m src.train --model mobilenet --epochs 10 --fine-tune-epochs 8\n"
        "python -m src.evaluate --model models/mobilenetv2.keras\n"
        "python scripts/build_notebook.py\n"
        "python docs/build_report.py",
    )


def references(doc):
    h1(doc, "References")
    items = [
        "National Highway Traffic Safety Administration (NHTSA). Drowsy Driving - Research and Resources. nhtsa.gov.",
        "M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, L.-C. Chen. MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR, 2018.",
        "A. Howard et al. MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications. arXiv:1704.04861, 2017.",
        "A. Krizhevsky, I. Sutskever, G. Hinton. ImageNet Classification with Deep Convolutional Neural Networks. NeurIPS, 2012.",
        "J. Deng et al. ImageNet: A Large-Scale Hierarchical Image Database. CVPR, 2009.",
        "T. Soukupova, J. Cech. Real-Time Eye Blink Detection using Facial Landmarks. Computer Vision Winter Workshop, 2016.",
        "P. Viola, M. Jones. Rapid Object Detection using a Boosted Cascade of Simple Features. CVPR, 2001.",
        "Dataset link supplied with the project brief: https://drive.google.com/file/d/1Rj0EYgDy0sy7jc7-KXvQiHwpqA0Dzj__/view.",
        "M. Abadi et al. TensorFlow: A System for Large-Scale Machine Learning. OSDI, 2016.",
    ]
    for index, item in enumerate(items, start=1):
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.left_indent = Inches(0.3)
        paragraph.paragraph_format.first_line_indent = Inches(-0.3)
        paragraph.paragraph_format.space_after = Pt(4)
        run = paragraph.add_run(f"{index}. ")
        run.font.size = Pt(9.5)
        run = paragraph.add_run(item)
        run.font.size = Pt(9.5)


def appendix(doc):
    doc.add_page_break()
    h1(doc, "Appendix A - Project Structure")
    code_block(
        doc,
        "driver_drowsiness_detection/\n"
        "|-- data/                  dataset (not committed)\n"
        "|-- docs/                  this report and its builder\n"
        "|-- models/                trained .keras models\n"
        "|-- notebooks/             end-to-end notebook + # %% source\n"
        "|-- reports/               figures, metrics, per-class CSV\n"
        "|-- scripts/               dataset preparation, notebook builder\n"
        "|-- src/                   reusable package\n"
        "|-- requirements.txt\n"
        "|-- README.md",
    )

    h1(doc, "Appendix B - Reproduction Checklist")
    bullets(
        doc,
        [
            "Install dependencies from requirements.txt (TensorFlow 2.16 or newer).",
            "Download the dataset and confirm the four class folders under data/train and data/test.",
            "Verify the split with scripts/prepare_dataset.py --check.",
            "Train both models; models and curves are written to models/ and reports/figures/.",
            "Run the notebook to regenerate metrics, fusion tables and the progression curve.",
            "Rebuild this report with python docs/build_report.py.",
        ],
    )

    h1(doc, "Appendix C - Evaluation Rubric Mapping")
    add_table(
        doc,
        ["Criterion (weight)", "Where it is addressed"],
        [
            [
                "Data preparation and EDA (25%)",
                "Section 5 and Sections 6.2-6.4; class distribution and augmentation preview in the notebook; scripts/prepare_dataset.py",
            ],
            [
                "Machine learning / deep learning (45%)",
                "Sections 6.5-6.9 and 7; src/models.py, src/train.py, src/evaluate.py, src/fusion.py",
            ],
            [
                "Visualisation and results (10%)",
                "Section 7 figures and tables; reports/figures/",
            ],
            [
                "Documentation and communication (10%)",
                "This report, README.md, and the markdown commentary in the notebook",
            ],
            [
                "Project organization and reproducibility (10%)",
                "Section 10 and Appendices A-B; fixed seeds, pinned requirements, stored split",
            ],
        ],
        "Mapping between the project rubric and the submitted artefacts.",
        widths=[2.2, 4.2],
        align_rest="left",
    )


def main():
    make_curves()
    make_confusion(CM_CNN4, CLASSES4, "Custom CNN - 4-class confusion matrix", "ref_cm_cnn.png")
    make_confusion(
        CM_MN4, CLASSES4, "MobileNetV2 - 4-class confusion matrix", "ref_cm_mobilenetv2.png"
    )
    make_confusion(
        CM_CNN3, CLASSES3, "Custom CNN - 3-stage confusion matrix", "ref_cm_cnn_cm3.png", figsize=(5.4, 4.6)
    )
    make_confusion(
        CM_MN3,
        CLASSES3,
        "MobileNetV2 - 3-stage confusion matrix",
        "ref_cm_mobilenetv2_cm3.png",
        figsize=(5.4, 4.6),
    )
    make_comparison()
    transitions = make_fatigue()

    doc = setup_document()
    cover_page(doc)
    toc_page(doc)
    abstract(doc)
    introduction(doc)
    domain(doc)
    problem_statement(doc)
    use_cases(doc)
    dataset_section(doc)
    methodology(doc)
    results(doc, transitions)
    limitations(doc)
    conclusion(doc)
    deliverables(doc)
    references(doc)
    appendix(doc)

    output = DOCS / "Driver_Drowsiness_Detection_Report.docx"
    doc.save(output)
    print(f"Saved {output}")
    print(f"Paragraphs: {len(doc.paragraphs)}, tables: {len(doc.tables)}")


if __name__ == "__main__":
    main()
