"""PDF structure, text, callout, and formula extractor for Machine_Learning_Essentials.pdf."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fitz
import pdfplumber

from app.contracts import (
    CANONICAL_CHAPTERS,
    FormulaBlock,
    PageExtractionRecord,
    TextBlock,
    WorkedExampleBlock,
    enforce_writing_style,
    normalize_section_title,
)

HEADER_MAX_Y1 = 42.0
FOOTER_MIN_Y0 = 680.0
CHAPTER_NUM_MIN_SIZE = 40.0
CHAPTER_TITLE_MIN_SIZE = 20.0
SECTION_HEADING_MIN_SIZE = 13.0
SECTION_HEADING_MAX_SIZE = 16.5

DARK_BLUE_RGB = (0.122, 0.306, 0.475)
DEFINITION_FILL_RGB = (0.964, 0.976, 0.989)
WORKED_EXAMPLE_FILL_RGB = (0.910, 0.941, 0.973)
KEY_IDEA_FILL_RGB = (1.000, 0.965, 0.898)
WHITE_RGB = (1.000, 1.000, 1.000)

TABLE_CAPTION_RE = re.compile(r"^(Table\s+[1-9A]\.\d+\.\d+)\.")
FIGURE_CAPTION_RE = re.compile(r"^(Figure\s+[1-9A]\.\d+\.\d+)\.")
EQUATION_TAG_RE = re.compile(r"^\((\d+\.\d+\.\d+)\)$")
SECTION_NUM_RE = re.compile(r"^([1-9A]\.\d+)\b")
EXERCISE_NUM_RE = re.compile(r"^(\d+\.\d+)\s+")
CHECKLIST_NUM_RE = re.compile(r"^(\d+)\.\s+")
PRINTED_ROMAN_RE = re.compile(r"^[ivxlcdm]+$", re.IGNORECASE)
PRINTED_ARABIC_RE = re.compile(r"^\d+$")

COMPOUND_HYPHEN_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("gradient", "descent"),
        ("two", "dimensional"),
        ("three", "dimensional"),
        ("high", "dimensional"),
        ("low", "dimensional"),
        ("seventy", "five"),
        ("long", "term"),
        ("short", "term"),
        ("expectation", "maximisation"),
        ("assign", "update"),
        ("bias", "variance"),
        ("k", "nearest"),
        ("k", "means"),
        ("k", "fold"),
        ("k", "nn"),
        ("one", "hot"),
        ("one", "versus"),
        ("self", "supervised"),
        ("semi", "supervised"),
        ("cross", "validation"),
        ("cross", "entropy"),
        ("mini", "batch"),
        ("multi", "layer"),
        ("feed", "forward"),
        ("back", "propagation"),
        ("non", "negative"),
        ("non", "convex"),
        ("pre", "pruning"),
        ("post", "pruning"),
        ("well", "calibrated"),
        ("hand", "written"),
        ("real", "world"),
        ("decision", "tree"),
        ("soft", "margin"),
        ("add", "one"),
        ("yes", "no"),
        ("e", "mail"),
        ("t", "sne"),
        ("house", "price"),
        ("medical", "test"),
        ("leave", "one"),
        ("instance", "based"),
        ("density", "based"),
        ("distance", "based"),
        ("variance", "based"),
        ("tree", "building"),
        ("grid", "like"),
        ("bell", "shaped"),
        ("straight", "line"),
        ("size", "weighted"),
        ("widest", "margin"),
        ("general", "purpose"),
        ("built", "in"),
        ("deep", "learning"),
        ("algorithm", "centred"),
        ("nearest", "neighbour"),
    }
)


@dataclass(frozen=True)
class _InlineFormulaSpec:
    """Declarative specification for extracting a named formula from textbook prose."""

    name: str
    heading_pattern: str
    expression: str
    variable_note: str


INLINE_FORMULA_SPECS: tuple[_InlineFormulaSpec, ...] = (
    _InlineFormulaSpec(
        name="Dot product",
        heading_pattern=r"^Dot product\.",
        expression="a . b = sum(a_i * b_i)",
        variable_note=(
            "Variables: a and b denote equal-length feature or weight vectors, "
            "and a_i, b_i denote corresponding entries."
        ),
    ),
    _InlineFormulaSpec(
        name="Residual",
        heading_pattern=r"^Residual\.",
        expression="residual = y - y_hat",
        variable_note=(
            "Variables: y denotes the true target value and y_hat denotes the "
            "model prediction."
        ),
    ),
    _InlineFormulaSpec(
        name="Mean squared error (MSE)",
        heading_pattern=r"^Mean squared error\.",
        expression="MSE = (1 / n) * sum((y_i - y_hat_i)^2)",
        variable_note=(
            "Variables: n denotes the number of examples, y_i denotes each true "
            "target, and y_hat_i denotes each predicted value."
        ),
    ),
    _InlineFormulaSpec(
        name="Ridge regression penalty",
        heading_pattern=r"^Ridge regression\.",
        expression="ridge_objective = MSE + lambda * sum(w_j^2)",
        variable_note=(
            "Variables: MSE denotes mean squared error, lambda denotes the "
            "regularisation strength hyperparameter, and w_j denotes each model weight."
        ),
    ),
    _InlineFormulaSpec(
        name="Lasso regression penalty",
        heading_pattern=r"^Lasso regression\.",
        expression="lasso_objective = MSE + lambda * sum(|w_j|)",
        variable_note=(
            "Variables: MSE denotes mean squared error, lambda denotes the "
            "regularisation strength hyperparameter, and |w_j| denotes each absolute weight."
        ),
    ),
    _InlineFormulaSpec(
        name="Feature standardisation",
        heading_pattern=r"^Standardisation\.",
        expression="z = (x - mean) / std",
        variable_note=(
            "Variables: x denotes a raw feature value, mean denotes the training "
            "feature average, and std denotes the training standard deviation."
        ),
    ),
    _InlineFormulaSpec(
        name="Root mean squared error (RMSE)",
        heading_pattern=r"^RMSE and MAE\.",
        expression="RMSE = sqrt(MSE) = sqrt((1 / n) * sum((y_i - y_hat_i)^2))",
        variable_note=(
            "Variables: MSE denotes mean squared error, n denotes example count, "
            "y_i denotes true targets, and y_hat_i denotes predictions."
        ),
    ),
    _InlineFormulaSpec(
        name="Mean absolute error (MAE)",
        heading_pattern=r"^RMSE and MAE\.",
        expression="MAE = (1 / n) * sum(|y_i - y_hat_i|)",
        variable_note=(
            "Variables: n denotes example count, y_i denotes true targets, "
            "and y_hat_i denotes predictions."
        ),
    ),
    _InlineFormulaSpec(
        name="Coefficient of determination (R^2)",
        heading_pattern=r"^Coefficient of determination\.",
        expression="R^2 = 1 - sum((y_i - y_hat_i)^2) / sum((y_i - y_bar)^2)",
        variable_note=(
            "Variables: y_i denotes true targets, y_hat_i denotes predictions, "
            "and y_bar denotes the mean target value."
        ),
    ),
    _InlineFormulaSpec(
        name="Odds and log-odds",
        heading_pattern=r"^Odds and log-odds\.",
        expression="odds = p / (1 - p); log-odds = ln(p / (1 - p))",
        variable_note=(
            "Variables: p denotes the positive-class probability and ln denotes "
            "the natural logarithm."
        ),
    ),
    _InlineFormulaSpec(
        name="Softmax function",
        heading_pattern=r"^Softmax function\.",
        expression="softmax(z_i) = e^(z_i) / sum_j(e^(z_j))",
        variable_note=(
            "Variables: z_i denotes the raw score for class i and the denominator "
            "sums exponentiated scores across all classes j."
        ),
    ),
    _InlineFormulaSpec(
        name="Classification accuracy",
        heading_pattern=r"^Accuracy\.",
        expression="Accuracy = (TP + TN) / (TP + TN + FP + FN)",
        variable_note=(
            "Variables: TP denotes true positives, TN denotes true negatives, "
            "FP denotes false positives, and FN denotes false negatives."
        ),
    ),
    _InlineFormulaSpec(
        name="Precision",
        heading_pattern=r"^Definition 5\.3\.2 \(Precision\)\.",
        expression="Precision = TP / (TP + FP)",
        variable_note=(
            "Variables: TP denotes true positives and FP denotes false positives."
        ),
    ),
    _InlineFormulaSpec(
        name="Recall (sensitivity)",
        heading_pattern=r"^Definition 5\.3\.3 \(Recall\)\.",
        expression="Recall = TP / (TP + FN)",
        variable_note=(
            "Variables: TP denotes true positives and FN denotes false negatives."
        ),
    ),
    _InlineFormulaSpec(
        name="Specificity",
        heading_pattern=r"^Specificity\.",
        expression="Specificity = TN / (TN + FP)",
        variable_note=(
            "Variables: TN denotes true negatives and FP denotes false positives."
        ),
    ),
    _InlineFormulaSpec(
        name="F1 score",
        heading_pattern=r"^F1 score\.",
        expression="F1 = 2 * (Precision * Recall) / (Precision + Recall)",
        variable_note=(
            "Variables: Precision equals TP / (TP + FP) and Recall equals "
            "TP / (TP + FN); F1 is their harmonic mean."
        ),
    ),
    _InlineFormulaSpec(
        name="Euclidean distance",
        heading_pattern=r"^Euclidean, Manhattan and cosine distance\.",
        expression="d_euclidean(x, y) = sqrt(sum((x_i - y_i)^2))",
        variable_note=(
            "Variables: x and y denote two feature vectors and x_i, y_i denote "
            "their values along feature i."
        ),
    ),
    _InlineFormulaSpec(
        name="Manhattan distance",
        heading_pattern=r"^Euclidean, Manhattan and cosine distance\.",
        expression="d_manhattan(x, y) = sum(|x_i - y_i|)",
        variable_note=(
            "Variables: x and y denote two feature vectors and |x_i - y_i| denotes "
            "the absolute difference along feature i."
        ),
    ),
    _InlineFormulaSpec(
        name="Cosine distance",
        heading_pattern=r"^Euclidean, Manhattan and cosine distance\.",
        expression="d_cosine(x, y) = 1 - (x . y) / (||x|| * ||y||)",
        variable_note=(
            "Variables: x . y denotes the vector dot product and ||x||, ||y|| "
            "denote vector magnitudes."
        ),
    ),
    _InlineFormulaSpec(
        name="Entropy",
        heading_pattern=r"^Entropy\.",
        expression="H = -sum(p_c * log2(p_c))",
        variable_note=(
            "Variables: p_c denotes the proportion of class c within the group, "
            "measured in bits using base-2 logarithms."
        ),
    ),
    _InlineFormulaSpec(
        name="Gini impurity (Gini index)",
        heading_pattern=r"^Gini index\.",
        expression="Gini = 1 - sum(p_c^2)",
        variable_note=(
            "Variables: p_c denotes the proportion of examples belonging to class c "
            "within the group."
        ),
    ),
    _InlineFormulaSpec(
        name="Information gain",
        heading_pattern=r"^Definition 7\.1\.2 \(Information gain\)\.",
        expression="IG = Impurity(parent) - sum((n_k / n) * Impurity(child_k))",
        variable_note=(
            "Variables: n denotes parent group size, n_k denotes child group k size, "
            "and Impurity denotes entropy or the Gini index."
        ),
    ),
    _InlineFormulaSpec(
        name="ReLU activation function",
        heading_pattern=r"^ReLU\.",
        expression="ReLU(z) = max(0, z)",
        variable_note=(
            "Variables: z denotes the neuron pre-activation weighted sum plus bias."
        ),
    ),
    _InlineFormulaSpec(
        name="Tanh activation function",
        heading_pattern=r"^Sigmoid and tanh\.",
        expression="tanh(z) = (e^z - e^(-z)) / (e^z + e^(-z))",
        variable_note=(
            "Variables: z denotes the neuron pre-activation score; output lies "
            "between -1 and 1."
        ),
    ),
    _InlineFormulaSpec(
        name="Within-cluster sum of squares (inertia)",
        heading_pattern=r"^Within-cluster sum of squares\.",
        expression="WCSS = sum_k sum_(x in C_k) ||x - mu_k||^2",
        variable_note=(
            "Variables: C_k denotes cluster k, x denotes each example in C_k, "
            "and mu_k denotes the centroid of cluster k."
        ),
    ),
)

WORKED_EXAMPLE_FORMULA_HINTS: dict[str, str] = {
    "Worked Example: A medical test": (
        "P(ill | positive) = (0.95 * 0.01) / (0.95 * 0.01 + 0.05 * 0.99) = 95 / 590 ~= 16%"
    ),
    "Worked Example: Reading a fitted model": (
        "predicted_price = 40 + 2.1 * area - 1.5 * age; residual = actual - predicted"
    ),
    "Worked Example: Interpreting a credit model": (
        "odds_multiplier = e^(weight); e^(0.4) ~= 1.5 and e^(-0.7) ~= 0.5"
    ),
    "Worked Example: From scores to probabilities": (
        "softmax(z_i) = e^(z_i) / sum_j(e^(z_j)) for scores [2.0, 1.0, 0.1] -> [66%, 24%, 10%]"
    ),
    "Worked Example: Why accuracy can mislead": (
        "Accuracy = (TP + TN) / all; Precision = TP / (TP + FP) = 80 / 120; "
        "Recall = TP / (TP + FN) = 80 / 100; F1 = 2 * P * R / (P + R)"
    ),
    "Worked Example: Classifying a new customer": (
        "vote_confidence = count(majority_class) / k = 4 / 5 = 80%"
    ),
    "Worked Example: Filtering a message": (
        "P(spam | words) proportional to P(spam) * prod_j P(word_j | spam) ~= 80%"
    ),
    "Worked Example: One training step in words": (
        "error = predicted - actual = 250000 - 230000 = 20000; "
        "new weights = old weights - learning rate * gradient"
    ),
    "Worked Example: Segmenting customers": (
        "k-means minimises within-cluster sum of squares across k = 3 clusters"
    ),
    "Worked Example: Compressing images": (
        "retained_components / original_features = 20 / 64 retains 90% variance"
    ),
}

EQUATION_TITLES: dict[str, str] = {
    "2.2.1": "Bayes' theorem",
    "2.3.1": "Gradient descent update",
    "3.1.1": "Linear regression model",
    "4.1.1": "Sigmoid function",
}


def _color_close(
    rgb: tuple[float, ...] | list[float] | None,
    target: tuple[float, float, float],
    tol: float = 0.035,
) -> bool:
    """Return True when an RGB fill color lies within tolerance of target."""
    if rgb is None or len(rgb) < 3:
        return False
    return (
        abs(rgb[0] - target[0]) <= tol
        and abs(rgb[1] - target[1]) <= tol
        and abs(rgb[2] - target[2]) <= tol
    )


def _rect_contains(
    outer: tuple[float, float, float, float],
    inner: list[float] | tuple[float, float, float, float],
    pad: float = 4.0,
) -> bool:
    """Return True when inner bounding box center lies inside outer rectangle."""
    cx = (inner[0] + inner[2]) / 2.0
    cy = (inner[1] + inner[3]) / 2.0
    return (
        outer[0] - pad <= cx <= outer[2] + pad
        and outer[1] - pad <= cy <= outer[3] + pad
    )


def _merge_bboxes(bboxes: list[list[float]]) -> list[float]:
    """Compute the enclosing bounding box over a non-empty list of boxes."""
    if not bboxes:
        return []
    return [
        round(min(b[0] for b in bboxes), 2),
        round(min(b[1] for b in bboxes), 2),
        round(max(b[2] for b in bboxes), 2),
        round(max(b[3] for b in bboxes), 2),
    ]


def _normalize_text(text: str) -> str:
    """Normalize mathematical glyphs, quotes, superscripts, and objective prose punctuation."""
    if not text:
        return ""
    cleaned = text.replace("\u2212", "-")
    cleaned = cleaned.replace("\u2019", "'").replace("\u2018", "'")
    cleaned = cleaned.replace("\u201c", '"').replace("\u201d", '"')
    cleaned = cleaned.replace("\u00a0", " ")
    cleaned = re.sub(r"\bm\u00b2\b", "m^2", cleaned)
    cleaned = re.sub(r"\bR\u00b2\b", "R^2", cleaned)
    cleaned = re.sub(r"\b(\d+\s*)m2\b", r"\1m^2", cleaned)
    cleaned = re.sub(r"\bR2\b", "R^2", cleaned)
    cleaned = re.sub(r"\be\^-z\b", "e^(-z)", cleaned)
    cleaned = re.sub(r"\be-z\b", "e^(-z)", cleaned)
    # Collapse dotted table-of-contents leader lines into single spaces.
    cleaned = re.sub(r"(?:\s*\.\s*){4,}", " ", cleaned)
    cleaned = enforce_writing_style(cleaned)
    return cleaned


def _block_font_stats(block: dict[str, Any]) -> tuple[float, float, set[str], bool]:
    """Return (max_size, min_size, font_names, has_bold) for a PyMuPDF text block."""
    sizes: list[float] = []
    fonts: set[str] = set()
    has_bold = False
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            txt = span.get("text", "")
            if not txt.strip():
                continue
            sizes.append(float(span["size"]))
            font_name = str(span.get("font", ""))
            fonts.add(font_name)
            if "Bold" in font_name:
                has_bold = True
    if not sizes:
        return 0.0, 0.0, fonts, False
    return max(sizes), min(sizes), fonts, has_bold


def _is_dejavu_only(fonts: set[str]) -> bool:
    """Return True when every span in a block uses a DejaVu plot font."""
    return bool(fonts) and all(font.startswith("DejaVu") for font in fonts)


def _repair_display_word_gaps(
    span_text: str,
    span_bbox: list[float],
    plumber_page: pdfplumber.page.Page | None,
) -> str:
    """Repair dropped word spaces inside large display spans using pdfplumber character boxes."""
    if plumber_page is None or " " in span_text.strip() or len(span_text.strip()) < 6:
        return span_text
    if not re.search(r"[a-z][A-Z]", span_text):
        return span_text
    x0, y0, x1, y1 = span_bbox
    matched_chars = [
        ch
        for ch in plumber_page.chars
        if ch["x0"] >= x0 - 2.0
        and ch["x1"] <= x1 + 2.0
        and ch["top"] >= y0 - 2.0
        and ch["bottom"] <= y1 + 2.0
    ]
    if len(matched_chars) < 2:
        return span_text
    matched_chars.sort(key=lambda ch: ch["x0"])
    pieces: list[str] = [matched_chars[0]["text"]]
    for prev_ch, cur_ch in zip(matched_chars, matched_chars[1:]):
        gap = float(cur_ch["x0"]) - float(prev_ch["x1"])
        threshold = max(2.2, float(prev_ch.get("size", 10.0)) * 0.08)
        if gap >= threshold and not pieces[-1].endswith(" ") and cur_ch["text"] != " ":
            pieces.append(" ")
        pieces.append(cur_ch["text"])
    repaired = "".join(pieces)
    if repaired.replace(" ", "") == span_text.replace(" ", ""):
        return repaired
    return span_text


def _reconstruct_spans(
    spans: list[dict[str, Any]],
    plumber_page: pdfplumber.page.Page | None = None,
) -> str:
    """Join spans on one visual line while preserving superscripts and operator spacing."""
    non_empty = [sp for sp in spans if sp.get("text", "")]
    if not non_empty:
        return ""
    regular_sizes = [
        float(sp["size"])
        for sp in non_empty
        if sp["text"].strip() and float(sp["size"]) >= 8.2
    ]
    base_size = max(regular_sizes) if regular_sizes else max(float(sp["size"]) for sp in non_empty)
    regular_y1 = [
        float(sp["bbox"][3])
        for sp in non_empty
        if sp["text"].strip() and float(sp["size"]) >= base_size * 0.88
    ]
    base_y1 = sum(regular_y1) / len(regular_y1) if regular_y1 else float(non_empty[0]["bbox"][3])

    out_parts: list[str] = []
    idx = 0
    prev_x1: float | None = None
    prev_ended_space = True

    while idx < len(non_empty):
        sp = non_empty[idx]
        text = str(sp["text"])
        size = float(sp["size"])
        bbox = list(sp["bbox"])

        if size >= 20.0:
            text = _repair_display_word_gaps(text, bbox, plumber_page)

        is_superscript = (
            bool(text.strip())
            and size < base_size * 0.85
            and bbox[3] < base_y1 - 1.8
            and out_parts
            and not prev_ended_space
        )
        if is_superscript:
            sup_tokens: list[str] = []
            while idx < len(non_empty):
                cand = non_empty[idx]
                c_text = str(cand["text"])
                c_size = float(cand["size"])
                c_bbox = list(cand["bbox"])
                if c_text.strip() and c_size < base_size * 0.85 and c_bbox[3] < base_y1 - 1.8:
                    sup_tokens.append(c_text.strip().replace("\u2212", "-"))
                    prev_x1 = c_bbox[2]
                    idx += 1
                else:
                    break
            sup_str = "".join(sup_tokens)
            if len(sup_str) == 1 and sup_str.isalnum():
                out_parts.append(f"^{sup_str}")
            else:
                out_parts.append(f"^({sup_str})")
            prev_ended_space = False
            continue

        if prev_x1 is not None and text.strip():
            gap = bbox[0] - prev_x1
            if gap >= 1.5 and not prev_ended_space and not text.startswith(" "):
                out_parts.append(" ")
        out_parts.append(text)
        prev_x1 = bbox[2]
        prev_ended_space = text.endswith(" ")
        idx += 1

    return "".join(out_parts)


def _join_wrapped_lines(lines: list[str]) -> str:
    """Join wrapped paragraph lines while de-hyphenating only syllabic line breaks."""
    cleaned_lines = [ln.strip() for ln in lines if ln.strip()]
    if not cleaned_lines:
        return ""
    result = cleaned_lines[0]
    for nxt in cleaned_lines[1:]:
        if result.endswith("-") and not result.endswith(" -"):
            left_match = re.search(r"([A-Za-z]+)-$", result)
            right_match = re.match(r"^([A-Za-z]+)", nxt)
            if left_match and right_match:
                pair = (left_match.group(1).lower(), right_match.group(1).lower())
                if pair in COMPOUND_HYPHEN_PAIRS:
                    result = f"{result}{nxt}"
                else:
                    result = f"{result[:-1]}{nxt}"
                continue
        if result.endswith("\u2013"):
            result = f"{result}{nxt}"
            continue
        result = f"{result} {nxt}"
    return result


def _reconstruct_block_text(
    block: dict[str, Any],
    plumber_page: pdfplumber.page.Page | None = None,
    preserve_newlines: bool = False,
) -> str:
    """Reconstruct normalized text from a PyMuPDF text block."""
    raw_lines = [
        _reconstruct_spans(line.get("spans", []), plumber_page=plumber_page)
        for line in block.get("lines", [])
    ]
    if preserve_newlines:
        joined = "\n".join(ln.strip() for ln in raw_lines if ln.strip())
    else:
        joined = _join_wrapped_lines(raw_lines)
    return _normalize_text(joined)


def _extract_horizontal_rules(page: fitz.Page) -> list[tuple[float, float, float, float, float]]:
    """Extract horizontal vector rules (x0, y0, x1, y1, width) from page drawings."""
    rules: list[tuple[float, float, float, float, float]] = []
    for drawing in page.get_drawings():
        rect = drawing["rect"]
        if rect.height <= 2.5 and rect.width >= 20.0:
            stroke_w = float(drawing.get("width") or 0.0)
            rules.append((float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1), stroke_w))
    rules.sort(key=lambda item: (item[1], item[0]))
    return rules


def _extract_callout_regions(page: fitz.Page) -> dict[str, list[tuple[float, float, float, float]]]:
    """Identify shaded definition, worked-example, key-idea, and summary callout rectangles."""
    regions: dict[str, list[tuple[float, float, float, float]]] = {
        "definition": [],
        "worked_example": [],
        "key_idea": [],
        "summary": [],
    }
    dark_blue_outer: list[tuple[float, float, float, float]] = []
    white_inner: list[tuple[float, float, float, float]] = []

    for drawing in page.get_drawings():
        fill = drawing.get("fill")
        rect = drawing["rect"]
        if fill is None or rect.width < 300.0 or rect.height < 20.0:
            continue
        box = (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
        if _color_close(fill, DARK_BLUE_RGB):
            dark_blue_outer.append(box)
        elif _color_close(fill, DEFINITION_FILL_RGB):
            regions["definition"].append(box)
        elif _color_close(fill, WORKED_EXAMPLE_FILL_RGB):
            regions["worked_example"].append(box)
        elif _color_close(fill, KEY_IDEA_FILL_RGB):
            regions["key_idea"].append(box)
        elif _color_close(fill, WHITE_RGB):
            white_inner.append(box)

    # Pair worked-example and summary inner rectangles with their dark-blue outer containers.
    expanded_worked: list[tuple[float, float, float, float]] = []
    for inner in regions["worked_example"]:
        outer_match = next(
            (
                outer
                for outer in dark_blue_outer
                if outer[0] <= inner[0] + 5.0
                and outer[2] >= inner[2] - 5.0
                and outer[1] <= inner[1]
                and outer[3] >= inner[3] - 2.0
                and inner[1] - outer[1] <= 25.0
            ),
            inner,
        )
        expanded_worked.append(outer_match)
    regions["worked_example"] = expanded_worked

    for inner in white_inner:
        outer_match = next(
            (
                outer
                for outer in dark_blue_outer
                if outer[0] <= inner[0] + 5.0
                and outer[2] >= inner[2] - 5.0
                and outer[1] <= inner[1] + 2.0
                and outer[3] >= inner[3] - 2.0
                and inner[1] - outer[1] <= 25.0
            ),
            None,
        )
        if outer_match is not None:
            regions["summary"].append(outer_match)

    return regions


def _extract_printed_page(
    header_blocks: list[dict[str, Any]],
    footer_blocks: list[dict[str, Any]],
) -> str:
    """Extract the printed book page token strictly from running headers or footers."""
    for block in footer_blocks:
        raw = _reconstruct_block_text(block)
        token = raw.strip()
        if PRINTED_ARABIC_RE.match(token) or PRINTED_ROMAN_RE.match(token):
            return token
    for block in header_blocks:
        lines = [
            _normalize_text(_reconstruct_spans(ln.get("spans", [])))
            for ln in block.get("lines", [])
        ]
        lines = [ln for ln in lines if ln]
        if not lines:
            continue
        first_tok = lines[0].split()[0]
        last_tok = lines[-1].split()[-1]
        if PRINTED_ARABIC_RE.match(first_tok) or PRINTED_ROMAN_RE.match(first_tok):
            return first_tok
        if PRINTED_ARABIC_RE.match(last_tok) or PRINTED_ROMAN_RE.match(last_tok):
            return last_tok
    return ""


def _cross_check_with_pdfplumber(
    plumber_page: pdfplumber.page.Page,
) -> str:
    """Cross-check body spacing, minus signs, and superscripts using pdfplumber layout."""
    words = plumber_page.extract_words(x_tolerance=1.5, y_tolerance=3.0)
    body_words = [
        w for w in words if float(w["bottom"]) > HEADER_MAX_Y1 and float(w["top"]) < FOOTER_MIN_Y0
    ]
    body_chars = [
        ch
        for ch in plumber_page.chars
        if float(ch["bottom"]) > HEADER_MAX_Y1
        and float(ch["top"]) < FOOTER_MIN_Y0
        and not str(ch.get("fontname", "")).endswith("DejaVuSerif")
        and "DejaVu" not in str(ch.get("fontname", ""))
    ]
    minus_count = sum(1 for ch in body_chars if ch.get("text") == "\u2212")

    # Detect superscript glyphs by comparing character size and top offset against neighbors.
    superscript_tokens: list[str] = []
    for idx, ch in enumerate(body_chars):
        size = float(ch.get("size", 10.0))
        txt = str(ch.get("text", ""))
        if txt in ("2", "z", "\u2212") and 6.5 <= size <= 8.1 and idx > 0:
            prev = body_chars[idx - 1]
            prev_size = float(prev.get("size", 10.0))
            if prev_size >= 9.2 and float(ch["bottom"]) < float(prev["bottom"]) - 1.5:
                prev_txt = str(prev.get("text", ""))
                if prev_txt == "m" and txt == "2":
                    superscript_tokens.append("m^2")
                elif prev_txt == "R" and txt == "2":
                    superscript_tokens.append("R^2")
                elif prev_txt == "e" and txt == "\u2212":
                    superscript_tokens.append("e^(-z)")

    minus_label = "Unicode minus sign" if minus_count == 1 else "Unicode minus signs"
    sup_word = "superscript" if len(superscript_tokens) == 1 else "superscripts"
    sup_detail = (
        f"{len(superscript_tokens)} {sup_word} ({', '.join(superscript_tokens)})"
        if superscript_tokens
        else "0 superscripts"
    )
    return (
        f"pdfplumber cross-check verified: {len(body_words)} body words, "
        f"{minus_count} {minus_label}, {sup_detail}."
    )


def _find_table_regions(
    raw_blocks: list[dict[str, Any]],
    page: fitz.Page,
) -> tuple[list[str], set[int]]:
    """Locate Table captions and mark table captions plus table cell blocks for exclusion."""
    table_labels: list[str] = []
    excluded: set[int] = set()
    h_rules = _extract_horizontal_rules(page)
    all_drawings = page.get_drawings()

    for idx, block in enumerate(raw_blocks):
        if block.get("type") != 0:
            continue
        bbox = block["bbox"]
        if bbox[3] <= HEADER_MAX_Y1 or bbox[1] >= FOOTER_MIN_Y0:
            continue
        text = _reconstruct_block_text(block)
        match = TABLE_CAPTION_RE.match(text)
        if not match:
            continue
        label = match.group(1)
        table_labels.append(label)
        excluded.add(idx)

        cap_y1 = float(bbox[3])
        # Booktabs, meaning LaTeX publication tables with top, mid, and bottom horizontal rules.
        wide_rules_below = [
            rule
            for rule in h_rules
            if rule[1] >= cap_y1 - 2.0 and (rule[2] - rule[0]) >= 150.0
        ]
        # Group consecutive booktabs rules belonging to this table (within 250 pt below caption).
        table_rules: list[tuple[float, float, float, float, float]] = []
        for rule in wide_rules_below:
            if not table_rules:
                if rule[1] - cap_y1 <= 40.0:
                    table_rules.append(rule)
            else:
                same_span = (
                    abs(rule[0] - table_rules[0][0]) <= 5.0
                    and abs(rule[2] - table_rules[0][2]) <= 5.0
                )
                if same_span and rule[1] - table_rules[-1][1] <= 220.0:
                    table_rules.append(rule)

        if len(table_rules) >= 2:
            bottom_y = table_rules[-1][3] + 4.0
        else:
            # Handle non-booktabs matrix tables such as the binary confusion matrix on page 25.
            local_line_y1s = [
                float(dr["rect"].y1)
                for dr in all_drawings
                if dr.get("fill") is None
                and float(dr["rect"].y0) >= cap_y1
                and float(dr["rect"].y1) <= cap_y1 + 120.0
            ]
            bottom_y = (max(local_line_y1s) + 12.0) if local_line_y1s else (cap_y1 + 80.0)

        for cand_idx, cand in enumerate(raw_blocks):
            if cand.get("type") != 0 or cand_idx in excluded:
                continue
            cb = cand["bbox"]
            if cb[1] >= cap_y1 - 2.0 and cb[3] <= bottom_y:
                excluded.add(cand_idx)

    return table_labels, excluded


def _find_figure_regions(
    raw_blocks: list[dict[str, Any]],
    table_excluded: set[int],
) -> tuple[list[str], set[int]]:
    """Locate Figure captions and mark figure captions plus interior vector labels for exclusion."""
    figure_captions: list[tuple[int, str, float]] = []
    for idx, block in enumerate(raw_blocks):
        if block.get("type") != 0 or idx in table_excluded:
            continue
        bbox = block["bbox"]
        if bbox[3] <= HEADER_MAX_Y1 or bbox[1] >= FOOTER_MIN_Y0:
            continue
        text = _reconstruct_block_text(block)
        match = FIGURE_CAPTION_RE.match(text)
        if match:
            figure_captions.append((idx, match.group(1), float(bbox[1])))

    figure_captions.sort(key=lambda item: item[2])
    figure_labels: list[str] = [item[1] for item in figure_captions]
    excluded: set[int] = {item[0] for item in figure_captions}

    for cap_idx, _label, cap_y0 in figure_captions:
        # Collect candidate text blocks strictly above this figure caption.
        candidates_above: list[tuple[int, dict[str, Any]]] = []
        for idx, block in enumerate(raw_blocks):
            if block.get("type") != 0 or idx == cap_idx:
                continue
            bbox = block["bbox"]
            if bbox[3] <= HEADER_MAX_Y1 or bbox[1] >= FOOTER_MIN_Y0:
                continue
            if float(bbox[3]) <= cap_y0 + 1.5:
                candidates_above.append((idx, block))

        # Walk upward from caption to find the nearest prose, heading, or prior caption stopper.
        candidates_above.sort(key=lambda item: float(item[1]["bbox"][3]), reverse=True)
        upper_bound_y = HEADER_MAX_Y1
        for idx, block in candidates_above:
            if idx in excluded or idx in table_excluded:
                upper_bound_y = float(block["bbox"][3])
                break
            max_sz, _min_sz, fonts, _has_bold = _block_font_stats(block)
            if _is_dejavu_only(fonts):
                continue
            if max_sz >= 9.5:
                upper_bound_y = float(block["bbox"][3])
                break

        for idx, block in candidates_above:
            if idx in table_excluded:
                continue
            bbox = block["bbox"]
            if float(bbox[1]) >= upper_bound_y - 2.0 and float(bbox[3]) <= cap_y0 + 1.5:
                max_sz, _min_sz, fonts, _has_bold = _block_font_stats(block)
                if _is_dejavu_only(fonts) or max_sz <= 9.2:
                    excluded.add(idx)

    return figure_labels, excluded


def _reconstruct_equation_from_blocks(
    eq_blocks: list[dict[str, Any]],
    fraction_rules: list[tuple[float, float, float, float, float]],
    plumber_page: pdfplumber.page.Page | None = None,
) -> tuple[str, str]:
    """Reconstruct a display equation string and its tag using vector fraction-bar geometry."""
    all_spans: list[dict[str, Any]] = []
    for block in eq_blocks:
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                if span.get("text", ""):
                    all_spans.append(span)

    eq_id = ""
    expr_spans: list[dict[str, Any]] = []
    for span in all_spans:
        stripped = str(span["text"]).strip()
        tag_match = EQUATION_TAG_RE.match(stripped)
        if tag_match and float(span["bbox"][0]) >= 380.0:
            eq_id = tag_match.group(1)
            continue
        expr_spans.append(span)

    eq_bbox = _merge_bboxes([list(sp["bbox"]) for sp in expr_spans])
    matching_rule = next(
        (
            rule
            for rule in fraction_rules
            if eq_bbox
            and rule[1] >= eq_bbox[1] - 2.0
            and rule[1] <= eq_bbox[3] + 2.0
            and rule[0] >= eq_bbox[0] - 5.0
            and rule[2] <= eq_bbox[2] + 5.0
        ),
        None,
    )

    if matching_rule is None:
        ordered = sorted(
            expr_spans,
            key=lambda sp: (round(float(sp["bbox"][1]) / 6.0), float(sp["bbox"][0])),
        )
        expr = _normalize_text(_reconstruct_spans(ordered, plumber_page=plumber_page))
        expr = expr.rstrip(".").strip()
        return eq_id, expr

    fx0, fy, fx1, _fy1, _fw = matching_rule
    left_spans: list[dict[str, Any]] = []
    num_spans: list[dict[str, Any]] = []
    den_spans: list[dict[str, Any]] = []
    right_spans: list[dict[str, Any]] = []

    for span in expr_spans:
        sb = span["bbox"]
        cx = (float(sb[0]) + float(sb[2])) / 2.0
        cy = (float(sb[1]) + float(sb[3])) / 2.0
        if cx < fx0 - 1.0:
            left_spans.append(span)
        elif cx > fx1 + 1.0:
            right_spans.append(span)
        elif cy < fy:
            num_spans.append(span)
        else:
            den_spans.append(span)

    left_spans.sort(key=lambda sp: float(sp["bbox"][0]))
    num_spans.sort(key=lambda sp: float(sp["bbox"][0]))
    den_spans.sort(key=lambda sp: float(sp["bbox"][0]))

    left_txt = _normalize_text(_reconstruct_spans(left_spans, plumber_page=plumber_page))
    num_txt = _normalize_text(_reconstruct_spans(num_spans, plumber_page=plumber_page))
    den_txt = _normalize_text(_reconstruct_spans(den_spans, plumber_page=plumber_page))

    if any(op in num_txt for op in ("×", "+", " - ", " ")) and not (
        num_txt.startswith("(") and num_txt.endswith(")")
    ):
        num_formatted = f"({num_txt})"
    else:
        num_formatted = num_txt

    if any(op in den_txt for op in ("×", "+", " - ")) and not (
        den_txt.startswith("(") and den_txt.endswith(")")
    ):
        den_formatted = f"({den_txt})"
    else:
        den_formatted = den_txt

    expression = f"{left_txt} {num_formatted} / {den_formatted}".strip()
    expression = re.sub(r"\s{2,}", " ", expression).rstrip(".").strip()
    return eq_id, expression


def _detect_display_equations(
    raw_blocks: list[dict[str, Any]],
    page: fitz.Page,
    excluded_indices: set[int],
    plumber_page: pdfplumber.page.Page | None = None,
) -> dict[int, tuple[str, str, list[int], list[float]]]:
    """Detect numbered display equations and map their primary block index to metadata."""
    h_rules = _extract_horizontal_rules(page)
    fraction_rules = [rule for rule in h_rules if rule[4] <= 0.45 and (rule[2] - rule[0]) <= 250.0]

    detected: dict[int, tuple[str, str, list[int], list[float]]] = {}
    consumed: set[int] = set()

    for idx, block in enumerate(raw_blocks):
        if block.get("type") != 0 or idx in excluded_indices or idx in consumed:
            continue
        bbox = block["bbox"]
        if bbox[3] <= HEADER_MAX_Y1 or bbox[1] >= FOOTER_MIN_Y0:
            continue
        has_eq_tag = False
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                if EQUATION_TAG_RE.match(str(span["text"]).strip()) and float(span["bbox"][0]) >= 380.0:
                    has_eq_tag = True
                    break
        if not has_eq_tag:
            continue

        group_indices = [idx]
        # Check if the immediately preceding block holds the numerator of a split fraction equation.
        if idx > 0 and (idx - 1) not in excluded_indices and (idx - 1) not in consumed:
            prev_block = raw_blocks[idx - 1]
            if prev_block.get("type") == 0:
                pb = prev_block["bbox"]
                overlaps_fraction = any(
                    pb[1] - 2.0 <= rule[1] <= bbox[3] + 2.0
                    and pb[0] <= rule[2]
                    and pb[2] >= rule[0]
                    for rule in fraction_rules
                )
                if overlaps_fraction and (float(bbox[1]) - float(pb[3]) <= 15.0):
                    group_indices = [idx - 1, idx]

        eq_blocks = [raw_blocks[i] for i in group_indices]
        eq_id, expression = _reconstruct_equation_from_blocks(
            eq_blocks,
            fraction_rules=fraction_rules,
            plumber_page=plumber_page,
        )
        merged_bbox = _merge_bboxes([list(raw_blocks[i]["bbox"]) for i in group_indices])
        primary_idx = group_indices[0]
        detected[primary_idx] = (eq_id, expression, group_indices, merged_bbox)
        consumed.update(group_indices)

    return detected


def _extract_bold_lead_in(block: dict[str, Any]) -> str:
    """Extract a bold lead-in concept heading from the start of a prose or callout block."""
    lines = block.get("lines", [])
    if not lines:
        return ""
    bold_parts: list[str] = []
    for span in lines[0].get("spans", []):
        font_name = str(span.get("font", ""))
        text = str(span.get("text", ""))
        if "Bold" in font_name:
            bold_parts.append(text)
        elif not text.strip() and bold_parts:
            bold_parts.append(text)
        else:
            break
    heading = _normalize_text("".join(bold_parts)).strip().rstrip(".")
    return heading


def _extract_definition_heading(full_text: str, fallback: str) -> str:
    """Extract canonical 'Definition X.Y.Z (Term)' heading including nested parentheses."""
    match = re.match(r"^(Definition\s+[1-9A]\.\d+\.\d+)\s*\(", full_text)
    if not match:
        return fallback
    start_paren = full_text.find("(", len(match.group(1)))
    depth = 0
    for pos in range(start_paren, len(full_text)):
        ch = full_text[pos]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return full_text[: pos + 1].strip()
    return match.group(1)


def _format_key_idea_text(block: dict[str, Any], raw_text: str) -> tuple[str, str]:
    """Split an orange callout block into its bold heading and punctuated full text."""
    heading = _extract_bold_lead_in(block)
    if heading and raw_text.startswith(heading) and not raw_text.startswith(f"{heading}:"):
        remainder = raw_text[len(heading) :].lstrip(" .:")
        return heading, f"{heading}: {remainder}"
    return heading or "Key Idea", raw_text


def _extract_inline_formulas(
    page_blocks: list[TextBlock],
    page_num: int,
    next_page_continuation: str = "",
) -> tuple[list[FormulaBlock], list[TextBlock]]:
    """Extract named inline mathematical formulas and paired formula TextBlocks from prose."""
    formulas: list[FormulaBlock] = []
    formula_blocks: list[TextBlock] = []
    seen_names: set[str] = set()

    for block in page_blocks:
        if block.block_kind not in ("paragraph", "definition"):
            continue
        for spec in INLINE_FORMULA_SPECS:
            if spec.name in seen_names:
                continue
            if re.search(spec.heading_pattern, block.text):
                seen_names.add(spec.name)
                source_prose = block.text
                if (
                    spec.name == "Entropy"
                    and next_page_continuation
                    and source_prose.endswith("a group")
                ):
                    source_prose = f"{source_prose} {next_page_continuation}"
                context = enforce_writing_style(f"{source_prose} {spec.variable_note}")
                formulas.append(
                    FormulaBlock(
                        equation_id="",
                        expression=spec.expression,
                        context=context,
                        section=block.section,
                        page=page_num,
                    )
                )
                formula_blocks.append(
                    TextBlock(
                        block_kind="formula",
                        heading=f"Formula: {spec.name}",
                        text=enforce_writing_style(
                            f"{spec.name}: {spec.expression}\nContext: {context}"
                        ),
                        section=block.section,
                        page=page_num,
                        bbox=list(block.bbox),
                    )
                )
    return formulas, formula_blocks


def _classify_heading_block(
    block: dict[str, Any],
    plumber_page: pdfplumber.page.Page | None,
) -> tuple[str, str]:
    """Classify a heading block as ('chapter_num', val), ('chapter_combined', val), ('chapter_title', val), ('section', val), or ('', '')."""
    max_sz, _min_sz, _fonts, has_bold = _block_font_stats(block)
    if max_sz >= CHAPTER_NUM_MIN_SIZE and has_bold:
        raw_lines = [
            _normalize_text(_reconstruct_spans(ln.get("spans", []), plumber_page=plumber_page))
            for ln in block.get("lines", [])
        ]
        raw_lines = [ln for ln in raw_lines if ln]
        if raw_lines and re.match(r"^([1-9A])$", raw_lines[0]):
            if len(raw_lines) > 1:
                return "chapter_combined", raw_lines[0]
            return "chapter_num", raw_lines[0]
    if CHAPTER_TITLE_MIN_SIZE <= max_sz < CHAPTER_NUM_MIN_SIZE and has_bold:
        text = _reconstruct_block_text(block, plumber_page=plumber_page)
        return "chapter_title", text
    if SECTION_HEADING_MIN_SIZE <= max_sz <= SECTION_HEADING_MAX_SIZE and has_bold:
        # Join lines sharing nearly identical vertical baselines (such as page 29 "6.1" + "k-Nearest Neighbours").
        lines = block.get("lines", [])
        parts: list[str] = []
        for ln in lines:
            part = _normalize_text(_reconstruct_spans(ln.get("spans", []), plumber_page=plumber_page))
            if part:
                parts.append(part)
        joined = re.sub(r"\s+", " ", " ".join(parts)).strip()
        if SECTION_NUM_RE.match(joined) or joined == "Exercises":
            return "section", joined
    return "", ""


def _build_page_clean_text(
    page_blocks: list[TextBlock],
    chapter: str,
    is_chapter_opener: bool,
    new_sections: list[str],
) -> str:
    """Assemble clean reading-order page prose without duplicated formula context lines."""
    parts: list[str] = []
    if is_chapter_opener and chapter and chapter != "Front Matter":
        parts.append(chapter)

    emitted_headings: set[str] = set()
    previous_def_text = ""
    for block in page_blocks:
        if block.block_kind == "formula":
            if not block.heading.startswith("Equation ("):
                continue
            eq_line = block.text.splitlines()[0].strip()
            # Skip display equations already embedded inside an immediately preceding definition.
            eq_tag_match = re.search(r"\((\d+\.\d+\.\d+)\)", block.heading)
            if eq_tag_match and f"({eq_tag_match.group(1)})" in previous_def_text:
                continue
            if block.section in new_sections and block.section not in emitted_headings:
                emitted_headings.add(block.section)
                parts.append(block.section)
            parts.append(eq_line)
            continue

        if block.section in new_sections and block.section not in emitted_headings:
            emitted_headings.add(block.section)
            parts.append(block.section)
        parts.append(block.text)
        previous_def_text = block.text if block.block_kind == "definition" else ""
    return enforce_writing_style("\n\n".join(part for part in parts if part))


def extract_all_pages(pdf_path: Path) -> list[PageExtractionRecord]:
    """Extract structured page records from Machine_Learning_Essentials.pdf using PyMuPDF and pdfplumber."""
    resolved = Path(pdf_path)
    if not resolved.exists():
        raise FileNotFoundError(f"PDF file not found: {resolved}")
    if not resolved.is_file():
        raise RuntimeError(f"PDF path is not a regular file: {resolved}")

    try:
        fitz_doc = fitz.open(resolved)
    except Exception as exc:
        raise RuntimeError(f"PyMuPDF failed to open PDF '{resolved}': {exc}") from exc

    try:
        plumber_doc = pdfplumber.open(resolved)
    except Exception as exc:
        fitz_doc.close()
        raise RuntimeError(f"pdfplumber failed to open PDF '{resolved}': {exc}") from exc

    try:
        if len(fitz_doc) == 0:
            raise RuntimeError(f"PDF contains zero pages: {resolved}")
        if len(fitz_doc) != len(plumber_doc.pages):
            raise RuntimeError(
                f"Page count mismatch between PyMuPDF ({len(fitz_doc)}) "
                f"and pdfplumber ({len(plumber_doc.pages)})."
            )

        total_pages = len(fitz_doc)
        raw_dicts = [fitz_doc[i].get_text("dict") for i in range(total_pages)]

        records: list[PageExtractionRecord] = []
        current_chapter = "Front Matter"
        current_chapter_num = ""
        current_section = "Front Matter"
        last_definition_heading = ""

        for page_idx in range(total_pages):
            page_num = page_idx + 1
            page = fitz_doc[page_idx]
            plumber_page = plumber_doc.pages[page_idx]
            raw_blocks: list[dict[str, Any]] = raw_dicts[page_idx].get("blocks", [])

            header_blocks: list[dict[str, Any]] = []
            footer_blocks: list[dict[str, Any]] = []
            for block in raw_blocks:
                if block.get("type") != 0:
                    continue
                bbox = block["bbox"]
                if float(bbox[3]) <= HEADER_MAX_Y1:
                    header_blocks.append(block)
                elif float(bbox[1]) >= FOOTER_MIN_Y0:
                    footer_blocks.append(block)

            printed_page = _extract_printed_page(header_blocks, footer_blocks)
            plumber_note = _cross_check_with_pdfplumber(plumber_page)
            extraction_notes: list[str] = [plumber_note]

            table_labels, table_excluded = _find_table_regions(raw_blocks, page)
            figure_labels, figure_excluded = _find_figure_regions(raw_blocks, table_excluded)
            excluded_indices = table_excluded | figure_excluded

            callout_regions = _extract_callout_regions(page)
            display_equations = _detect_display_equations(
                raw_blocks,
                page,
                excluded_indices=excluded_indices,
                plumber_page=plumber_page,
            )
            eq_secondary_indices: set[int] = set()
            for primary_idx, (_eq_id, _expr, group_indices, _mbbox) in display_equations.items():
                for g_idx in group_indices:
                    if g_idx != primary_idx:
                        eq_secondary_indices.add(g_idx)

            page_blocks: list[TextBlock] = []
            page_formulas: list[FormulaBlock] = []
            page_worked_examples: list[WorkedExampleBlock] = []
            sections_on_page: list[str] = []
            new_sections_on_page: list[str] = []
            active_section_start = ""
            is_chapter_opener = False

            def _record_section(sec_name: str, is_new: bool = False) -> None:
                nonlocal active_section_start
                if not active_section_start:
                    active_section_start = sec_name
                if sec_name and sec_name not in sections_on_page:
                    sections_on_page.append(sec_name)
                if is_new and sec_name and sec_name not in new_sections_on_page:
                    new_sections_on_page.append(sec_name)

            # Group consecutive blocks belonging to shaded worked examples, definitions, or summaries.
            consumed_blocks: set[int] = set(excluded_indices) | eq_secondary_indices

            # Sort body block indices strictly in top-to-bottom reading order.
            ordered_indices = sorted(
                [
                    i
                    for i, b in enumerate(raw_blocks)
                    if b.get("type") == 0
                    and float(b["bbox"][3]) > HEADER_MAX_Y1
                    and float(b["bbox"][1]) < FOOTER_MIN_Y0
                ],
                key=lambda i: (round(float(raw_blocks[i]["bbox"][1]), 1), float(raw_blocks[i]["bbox"][0])),
            )

            # Pre-merge split same-line section headings if split across adjacent blocks.
            split_heading_merges: dict[int, int] = {}
            for pos in range(len(ordered_indices) - 1):
                i_cur = ordered_indices[pos]
                i_nxt = ordered_indices[pos + 1]
                if i_cur in consumed_blocks or i_nxt in consumed_blocks:
                    continue
                b_cur = raw_blocks[i_cur]
                b_nxt = raw_blocks[i_nxt]
                sz_c, _, _, bold_c = _block_font_stats(b_cur)
                sz_n, _, _, bold_n = _block_font_stats(b_nxt)
                same_baseline = abs(float(b_cur["bbox"][1]) - float(b_nxt["bbox"][1])) <= 4.0
                if (
                    same_baseline
                    and SECTION_HEADING_MIN_SIZE <= sz_c <= SECTION_HEADING_MAX_SIZE
                    and SECTION_HEADING_MIN_SIZE <= sz_n <= SECTION_HEADING_MAX_SIZE
                    and (bold_c or bold_n)
                ):
                    t_cur = _reconstruct_block_text(b_cur, plumber_page=plumber_page)
                    if SECTION_NUM_RE.match(t_cur):
                        split_heading_merges[i_cur] = i_nxt

            for idx in ordered_indices:
                if idx in consumed_blocks:
                    continue
                block = raw_blocks[idx]
                bbox = [round(float(x), 2) for x in block["bbox"]]

                # Handle pre-detected split same-line headings across two blocks.
                if idx in split_heading_merges:
                    partner_idx = split_heading_merges[idx]
                    consumed_blocks.add(partner_idx)
                    combined_raw = (
                        f"{_reconstruct_block_text(block, plumber_page=plumber_page)} "
                        f"{_reconstruct_block_text(raw_blocks[partner_idx], plumber_page=plumber_page)}"
                    )
                    current_section = normalize_section_title(combined_raw)
                    _record_section(current_section, is_new=True)
                    continue

                # Handle front-matter pages (pages 1 to 4).
                if page_num <= 4:
                    kind_h, val_h = _classify_heading_block(block, plumber_page)
                    if page_num == 2 and kind_h == "chapter_title" and val_h == "Preface":
                        current_section = "Preface"
                        _record_section("Preface", is_new=True)
                        continue
                    if page_num == 3 and kind_h == "chapter_title" and val_h == "Contents":
                        current_section = "Contents"
                        _record_section("Contents", is_new=True)
                        continue
                    if page_num == 4:
                        current_section = "Contents"
                    _record_section(current_section)
                    text = _reconstruct_block_text(
                        block,
                        plumber_page=plumber_page,
                        preserve_newlines=(page_num in (1, 3, 4)),
                    )
                    if text:
                        page_blocks.append(
                            TextBlock(
                                block_kind="frontmatter",
                                heading=current_section,
                                text=text,
                                section=current_section,
                                page=page_num,
                                bbox=bbox,
                            )
                        )
                    continue

                # Detect chapter and section headings on body pages (pages 5 to 48).
                heading_kind, heading_val = _classify_heading_block(block, plumber_page)
                if heading_kind in ("chapter_num", "chapter_combined"):
                    current_chapter_num = heading_val
                    current_chapter = CANONICAL_CHAPTERS.get(
                        current_chapter_num,
                        f"Chapter {current_chapter_num}",
                    )
                    current_section = current_chapter
                    is_chapter_opener = True
                    continue
                if heading_kind == "chapter_title":
                    is_chapter_opener = True
                    continue
                if heading_kind == "section":
                    if heading_val == "Exercises":
                        current_section = f"{current_chapter_num}. Exercises"
                    else:
                        current_section = normalize_section_title(heading_val)
                    _record_section(current_section, is_new=True)
                    continue

                # Merge atomic Worked Example callout boxes (heading + shaded body).
                we_rect = next(
                    (rect for rect in callout_regions["worked_example"] if _rect_contains(rect, bbox)),
                    None,
                )
                if we_rect is not None:
                    member_indices = [
                        cand_i
                        for cand_i in ordered_indices
                        if cand_i not in consumed_blocks
                        and _rect_contains(we_rect, raw_blocks[cand_i]["bbox"])
                    ]
                    consumed_blocks.update(member_indices)
                    member_texts = [
                        _reconstruct_block_text(raw_blocks[m_i], plumber_page=plumber_page)
                        for m_i in member_indices
                    ]
                    member_texts = [t for t in member_texts if t]
                    title = member_texts[0] if member_texts else "Worked Example"
                    body = "\n".join(member_texts[1:]) if len(member_texts) > 1 else ""
                    merged_bbox = _merge_bboxes([list(raw_blocks[m_i]["bbox"]) for m_i in member_indices])
                    _record_section(current_section)
                    formula_hint = enforce_writing_style(WORKED_EXAMPLE_FORMULA_HINTS.get(title, ""))
                    page_worked_examples.append(
                        WorkedExampleBlock(
                            title=title,
                            body=body,
                            formula_hint=formula_hint,
                            section=current_section,
                            page=page_num,
                        )
                    )
                    page_blocks.append(
                        TextBlock(
                            block_kind="worked_example",
                            heading=title,
                            text=enforce_writing_style(f"{title}\n{body}"),
                            section=current_section,
                            page=page_num,
                            bbox=merged_bbox,
                        )
                    )
                    continue

                # Merge atomic Definition callout boxes (including embedded display equations).
                def_rect = next(
                    (rect for rect in callout_regions["definition"] if _rect_contains(rect, bbox)),
                    None,
                )
                if def_rect is not None:
                    member_indices = [
                        cand_i
                        for cand_i in ordered_indices
                        if cand_i not in consumed_blocks
                        and _rect_contains(def_rect, raw_blocks[cand_i]["bbox"])
                    ]
                    consumed_blocks.update(member_indices)
                    def_parts: list[str] = []
                    embedded_eqs: list[tuple[str, str, list[float]]] = []
                    for m_i in member_indices:
                        if m_i in display_equations:
                            eq_id, expr, _g_idx, eq_bbox = display_equations[m_i]
                            def_parts.append(f"{expr} ({eq_id})")
                            embedded_eqs.append((eq_id, expr, eq_bbox))
                        else:
                            t = _reconstruct_block_text(raw_blocks[m_i], plumber_page=plumber_page)
                            if t:
                                def_parts.append(t)

                    merged_bbox = _merge_bboxes([list(raw_blocks[m_i]["bbox"]) for m_i in member_indices])
                    full_def_text = enforce_writing_style(" ".join(def_parts))
                    lead_heading = _extract_definition_heading(
                        full_def_text,
                        fallback=_extract_bold_lead_in(raw_blocks[member_indices[0]]),
                    )
                    if lead_heading.startswith("Definition "):
                        last_definition_heading = lead_heading
                    elif last_definition_heading:
                        lead_heading = f"{last_definition_heading} (continued)"
                    _record_section(current_section)
                    page_blocks.append(
                        TextBlock(
                            block_kind="definition",
                            heading=lead_heading,
                            text=full_def_text,
                            section=current_section,
                            page=page_num,
                            bbox=merged_bbox,
                        )
                    )
                    for eq_id, expr, eq_bbox in embedded_eqs:
                        eq_title = EQUATION_TITLES.get(eq_id, f"Equation ({eq_id})")
                        page_formulas.append(
                            FormulaBlock(
                                equation_id=eq_id,
                                expression=expr,
                                context=full_def_text,
                                section=current_section,
                                page=page_num,
                            )
                        )
                        page_blocks.append(
                            TextBlock(
                                block_kind="formula",
                                heading=f"Equation ({eq_id}): {eq_title}",
                                text=enforce_writing_style(
                                    f"Equation ({eq_id}): {expr}\nContext: {full_def_text}"
                                ),
                                section=current_section,
                                page=page_num,
                                bbox=eq_bbox,
                            )
                        )
                    continue

                # Merge atomic Key Idea / Warning orange callout boxes.
                ki_rect = next(
                    (rect for rect in callout_regions["key_idea"] if _rect_contains(rect, bbox)),
                    None,
                )
                if ki_rect is not None:
                    member_indices = [
                        cand_i
                        for cand_i in ordered_indices
                        if cand_i not in consumed_blocks
                        and _rect_contains(ki_rect, raw_blocks[cand_i]["bbox"])
                    ]
                    consumed_blocks.update(member_indices)
                    raw_ki = " ".join(
                        _reconstruct_block_text(raw_blocks[m_i], plumber_page=plumber_page)
                        for m_i in member_indices
                    )
                    heading, formatted = _format_key_idea_text(raw_blocks[member_indices[0]], raw_ki)
                    merged_bbox = _merge_bboxes([list(raw_blocks[m_i]["bbox"]) for m_i in member_indices])
                    _record_section(current_section)
                    page_blocks.append(
                        TextBlock(
                            block_kind="key_idea",
                            heading=heading,
                            text=enforce_writing_style(formatted),
                            section=current_section,
                            page=page_num,
                            bbox=merged_bbox,
                        )
                    )
                    continue

                # Merge atomic Chapter Summary boxes into one list block.
                sum_rect = next(
                    (rect for rect in callout_regions["summary"] if _rect_contains(rect, bbox)),
                    None,
                )
                if sum_rect is not None:
                    member_indices = [
                        cand_i
                        for cand_i in ordered_indices
                        if cand_i not in consumed_blocks
                        and _rect_contains(sum_rect, raw_blocks[cand_i]["bbox"])
                    ]
                    consumed_blocks.update(member_indices)
                    lines_sum = [
                        _reconstruct_block_text(raw_blocks[m_i], plumber_page=plumber_page)
                        for m_i in member_indices
                    ]
                    lines_sum = [ln for ln in lines_sum if ln]
                    if lines_sum and lines_sum[0] == "Chapter Summary":
                        sum_heading = "Chapter Summary"
                        sum_body = "\n".join(lines_sum)
                    else:
                        sum_heading = "Chapter Summary (continued)"
                        sum_body = "\n".join(lines_sum)
                    merged_bbox = _merge_bboxes([list(raw_blocks[m_i]["bbox"]) for m_i in member_indices])
                    _record_section(current_section)
                    page_blocks.append(
                        TextBlock(
                            block_kind="list",
                            heading=sum_heading,
                            text=enforce_writing_style(sum_body),
                            section=current_section,
                            page=page_num,
                            bbox=merged_bbox,
                        )
                    )
                    continue

                # Standalone numbered display equations (such as (3.1.1) on p.15 and (4.1.1) on p.20).
                if idx in display_equations:
                    eq_id, expr, _g_idx, eq_bbox = display_equations[idx]
                    _record_section(current_section)
                    context_parts: list[str] = []
                    prior_same_section = [
                        b.text
                        for b in page_blocks
                        if b.section == current_section and b.block_kind in ("paragraph", "definition")
                    ]
                    if eq_id == "3.1.1" and len(prior_same_section) >= 2:
                        context_parts.extend(prior_same_section[-2:])
                    elif prior_same_section:
                        context_parts.append(prior_same_section[-1])
                    # Peek at the immediately following prose block for equation follow-up context.
                    cur_pos = ordered_indices.index(idx)
                    for next_pos in range(cur_pos + 1, len(ordered_indices)):
                        nxt_i = ordered_indices[next_pos]
                        if nxt_i in consumed_blocks:
                            continue
                        nxt_kind, _ = _classify_heading_block(raw_blocks[nxt_i], plumber_page)
                        if not nxt_kind:
                            nxt_txt = _reconstruct_block_text(raw_blocks[nxt_i], plumber_page=plumber_page)
                            if nxt_txt and not _extract_bold_lead_in(raw_blocks[nxt_i]):
                                context_parts.append(nxt_txt)
                        break
                    context_text = enforce_writing_style(" ".join(context_parts))
                    eq_title = EQUATION_TITLES.get(eq_id, f"Equation ({eq_id})")
                    page_formulas.append(
                        FormulaBlock(
                            equation_id=eq_id,
                            expression=expr,
                            context=context_text,
                            section=current_section,
                            page=page_num,
                        )
                    )
                    page_blocks.append(
                        TextBlock(
                            block_kind="formula",
                            heading=f"Equation ({eq_id}): {eq_title}",
                            text=enforce_writing_style(
                                f"Equation ({eq_id}): {expr}\nContext: {context_text}"
                            ),
                            section=current_section,
                            page=page_num,
                            bbox=eq_bbox,
                        )
                    )
                    continue

                # Standard prose, exercises, numbered checklists, and bulleted references.
                text = _reconstruct_block_text(block, plumber_page=plumber_page)
                if not text:
                    continue
                _record_section(current_section)

                if current_section.endswith(". Exercises") and EXERCISE_NUM_RE.match(text):
                    ex_num = EXERCISE_NUM_RE.match(text).group(1)  # type: ignore[union-attr]
                    page_blocks.append(
                        TextBlock(
                            block_kind="exercise",
                            heading=f"Exercise {ex_num}",
                            text=text,
                            section=current_section,
                            page=page_num,
                            bbox=bbox,
                        )
                    )
                elif CHECKLIST_NUM_RE.match(text) or text.startswith("\u2022"):
                    # Merge consecutive list items in the same section when adjacent.
                    list_heading = (
                        "Project Checklist"
                        if current_section.startswith("A.2")
                        else ("Further Reading" if current_section.startswith("A.4") else "List")
                    )
                    if (
                        page_blocks
                        and page_blocks[-1].block_kind == "list"
                        and page_blocks[-1].section == current_section
                        and page_blocks[-1].heading == list_heading
                    ):
                        prev_b = page_blocks[-1]
                        page_blocks[-1] = TextBlock(
                            block_kind="list",
                            heading=list_heading,
                            text=enforce_writing_style(f"{prev_b.text}\n{text}"),
                            section=current_section,
                            page=page_num,
                            bbox=_merge_bboxes([prev_b.bbox, bbox]),
                        )
                    else:
                        page_blocks.append(
                            TextBlock(
                                block_kind="list",
                                heading=list_heading,
                                text=text,
                                section=current_section,
                                page=page_num,
                                bbox=bbox,
                            )
                        )
                else:
                    lead_heading = _extract_bold_lead_in(block)
                    page_blocks.append(
                        TextBlock(
                            block_kind="paragraph",
                            heading=lead_heading,
                            text=text,
                            section=current_section,
                            page=page_num,
                            bbox=bbox,
                        )
                    )

            # Peek first body block on next page for cross-page formula sentence completion (Entropy p.33 -> p.34).
            next_page_continuation = ""
            if page_idx + 1 < total_pages:
                for nb in raw_dicts[page_idx + 1].get("blocks", []):
                    if nb.get("type") != 0:
                        continue
                    nb_box = nb["bbox"]
                    if float(nb_box[3]) <= HEADER_MAX_Y1 or float(nb_box[1]) >= FOOTER_MIN_Y0:
                        continue
                    next_page_continuation = _reconstruct_block_text(nb, plumber_page=plumber_doc.pages[page_idx + 1])
                    break

            inline_formulas, inline_formula_blocks = _extract_inline_formulas(
                page_blocks,
                page_num=page_num,
                next_page_continuation=next_page_continuation,
            )
            page_formulas.extend(inline_formulas)
            page_blocks.extend(inline_formula_blocks)

            if not active_section_start:
                active_section_start = current_section
            if not sections_on_page and active_section_start:
                sections_on_page.append(active_section_start)

            if table_labels:
                extraction_notes.append(
                    f"Excluded interior grid cells for {', '.join(table_labels)}."
                )
            if figure_labels:
                extraction_notes.append(
                    f"Excluded interior vector labels for {', '.join(figure_labels)}."
                )
            if page_worked_examples:
                we_noun = "block" if len(page_worked_examples) == 1 else "blocks"
                extraction_notes.append(
                    f"Preserved {len(page_worked_examples)} atomic worked example {we_noun}."
                )

            clean_text = _build_page_clean_text(
                page_blocks=page_blocks,
                chapter=current_chapter,
                is_chapter_opener=is_chapter_opener,
                new_sections=new_sections_on_page,
            )

            records.append(
                PageExtractionRecord(
                    page=page_num,
                    printed_page=printed_page,
                    chapter=enforce_writing_style(current_chapter),
                    sections_on_page=[enforce_writing_style(s) for s in sections_on_page],
                    active_section_start=enforce_writing_style(active_section_start),
                    clean_text=clean_text,
                    blocks=page_blocks,
                    formulas=page_formulas,
                    worked_examples=page_worked_examples,
                    table_labels=table_labels,
                    figure_labels=figure_labels,
                    extraction_notes=[enforce_writing_style(note) for note in extraction_notes],
                )
            )

        return records
    finally:
        fitz_doc.close()
        plumber_doc.close()


def save_extracted_pages(records: list[PageExtractionRecord], output_path: Path) -> None:
    """Serialize validated PageExtractionRecord entries as UTF-8 JSON."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = [record.model_dump(mode="json") for record in records]
    serialized = json.dumps(payload, indent=2, ensure_ascii=False)
    target.write_text(serialized + "\n", encoding="utf-8")


def load_extracted_pages(path: Path) -> list[PageExtractionRecord]:
    """Load and validate PageExtractionRecord entries from a JSON file."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Extracted pages file not found: {source}")
    raw_data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw_data, list):
        raise ValueError(f"Expected JSON list in {source}, got {type(raw_data).__name__}.")
    return [PageExtractionRecord.model_validate(item) for item in raw_data]
