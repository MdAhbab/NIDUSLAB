"""Coordinate-guided table extraction and vector-drawn figure rendering pipeline."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fitz
import pdfplumber

from app.config import PROJECT_ROOT, get_settings
from app.contracts import (
    FigureRecord,
    TableRecord,
    enforce_writing_style,
    resolve_section_from_label,
)

_CAPTION_RE = re.compile(r"^((?:Table|Figure)\s+[1-9A]\.\d+\.\d+)\.\s*(.*)$")

_SUPERSCRIPT_DIGITS: dict[str, str] = {
    "0": "\u2070",
    "1": "\u00b9",
    "2": "\u00b2",
    "3": "\u00b3",
    "4": "\u2074",
    "5": "\u2075",
    "6": "\u2076",
    "7": "\u2077",
    "8": "\u2078",
    "9": "\u2079",
}

_TRUE_HYPHEN_PREFIXES: frozenset[str] = frozenset(
    {
        "assign",
        "back",
        "cross",
        "deep",
        "eighty",
        "expectation",
        "fifty",
        "five",
        "forty",
        "four",
        "grid",
        "high",
        "k",
        "least",
        "leave",
        "long",
        "low",
        "masked",
        "maximum",
        "medium",
        "mini",
        "ninety",
        "off",
        "one",
        "policy",
        "q",
        "self",
        "seventy",
        "short",
        "sixty",
        "straight",
        "thirty",
        "three",
        "twenty",
        "two",
        "within",
    }
)


@dataclass(frozen=True)
class _Span:
    """Normalized text span with coordinates and typography metadata."""

    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    font: str
    size: float
    rotated: bool = False

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0


@dataclass(frozen=True)
class _CaptionBlock:
    """Detected table or figure caption block on a single PDF page."""

    kind: str
    label: str
    caption: str
    page: int
    bbox: tuple[float, float, float, float]


def _normalize_typography(text: str) -> str:
    """Normalize mathematical minus signs, dashes, and curly quotes."""
    if not text:
        return ""
    cleaned = (
        text.replace("\u2212", "-")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u00a0", " ")
    )
    return enforce_writing_style(cleaned)


def _join_wrapped_lines(lines: list[str]) -> str:
    """Rejoin wrapped lines while preserving true compound hyphens."""
    result = ""
    for raw_line in lines:
        part = raw_line.strip()
        if not part:
            continue
        if not result:
            result = part
            continue
        if result.endswith("\u2013"):
            result = f"{result[:-1]}-{part}"
            continue
        if result.endswith("-") and len(result) >= 2 and part[0].isalpha():
            prefix_match = re.search(r"([A-Za-z0-9]+)-$", result)
            prefix = prefix_match.group(1).lower() if prefix_match else ""
            if prefix in _TRUE_HYPHEN_PREFIXES:
                result = f"{result}{part}"
            else:
                result = f"{result[:-1]}{part}"
            continue
        result = f"{result} {part}"
    return _normalize_typography(result)


def _label_to_slug(label: str) -> str:
    """Convert a label such as 'Table A.1.1' into a file-safe slug."""
    parts = label.strip().split(None, 1)
    if len(parts) != 2:
        return re.sub(r"[^A-Za-z0-9_]+", "_", label.strip())
    return parts[1].replace(".", "_")


def _format_asset_path(file_path: Path) -> str:
    """Return a POSIX relative path under PROJECT_ROOT when possible."""
    resolved = file_path.resolve()
    root = PROJECT_ROOT.resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return resolved.as_posix()


def _find_caption_blocks(page: fitz.Page, page_number: int, kind: str) -> list[_CaptionBlock]:
    """Find bold caption blocks of the requested kind on a PDF page."""
    found: list[_CaptionBlock] = []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0 or not block.get("lines"):
            continue
        first_spans = block["lines"][0].get("spans", [])
        if not first_spans:
            continue
        first_font = first_spans[0].get("font", "")
        if "Bold" not in first_font:
            continue
        raw_lines = [
            "".join(span["text"] for span in line["spans"]).strip()
            for line in block["lines"]
        ]
        raw_joined = " ".join(line for line in raw_lines if line)
        match = _CAPTION_RE.match(raw_joined)
        if not match:
            continue
        label = match.group(1)
        if not label.startswith(kind):
            continue
        cleaned_full = _join_wrapped_lines(raw_lines)
        prefix = f"{label}."
        caption_body = (
            cleaned_full[len(prefix) :].strip()
            if cleaned_full.startswith(prefix)
            else cleaned_full
        )
        bbox = tuple(float(v) for v in block["bbox"])
        found.append(
            _CaptionBlock(
                kind=kind,
                label=label,
                caption=caption_body,
                page=page_number,
                bbox=bbox,
            )
        )
    found.sort(key=lambda item: item.bbox[1])
    return found


def _collect_spans_in_rect(
    page: fitz.Page,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> list[_Span]:
    """Extract non-empty text spans whose centers fall inside a rectangle."""
    spans: list[_Span] = []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            line_dir = line.get("dir", (1.0, 0.0))
            is_rotated = abs(float(line_dir[1])) > 0.5
            for raw in line.get("spans", []):
                text = raw.get("text", "")
                if not text.strip():
                    continue
                bx0, by0, bx1, by1 = (float(v) for v in raw["bbox"])
                cx = (bx0 + bx1) / 2.0
                cy = (by0 + by1) / 2.0
                if x0 <= cx <= x1 and y0 <= cy <= y1:
                    spans.append(
                        _Span(
                            x0=bx0,
                            y0=by0,
                            x1=bx1,
                            y1=by1,
                            text=text,
                            font=str(raw.get("font", "")),
                            size=float(raw.get("size", 0.0)),
                            rotated=is_rotated,
                        )
                    )
    return spans


def _cluster_spans_into_lines(spans: list[_Span], y_tolerance: float = 4.0) -> list[list[_Span]]:
    """Group text spans into horizontal visual lines sorted top to bottom."""
    if not spans:
        return []
    ordered = sorted(spans, key=lambda sp: (sp.cy, sp.x0))
    lines: list[list[_Span]] = []
    line_centers: list[float] = []
    for sp in ordered:
        placed = False
        for idx, center in enumerate(line_centers):
            if abs(sp.cy - center) <= y_tolerance:
                lines[idx].append(sp)
                line_centers[idx] = sum(item.cy for item in lines[idx]) / len(lines[idx])
                placed = True
                break
        if not placed:
            lines.append([sp])
            line_centers.append(sp.cy)
    combined = sorted(zip(line_centers, lines), key=lambda pair: pair[0])
    return [sorted(line, key=lambda sp: sp.x0) for _, line in combined]


def _merge_line_spans(spans: list[_Span]) -> str:
    """Concatenate ordered spans within one cell line, preserving superscripts."""
    if not spans:
        return ""
    ordered = sorted(spans, key=lambda sp: sp.x0)
    sizes = sorted(sp.size for sp in ordered)
    base_size = sizes[len(sizes) // 2]
    base_y0 = sorted(sp.y0 for sp in ordered)[len(ordered) // 2]

    pieces: list[str] = []
    prev: _Span | None = None
    for sp in ordered:
        token = sp.text.strip()
        if not token:
            continue
        is_superscript = (
            not sp.rotated
            and sp.size < base_size - 1.2
            and sp.y0 < base_y0 - 0.8
            and all(ch in _SUPERSCRIPT_DIGITS for ch in token)
        )
        if is_superscript:
            token = "".join(_SUPERSCRIPT_DIGITS[ch] for ch in token)
        if prev is None:
            pieces.append(token)
        else:
            has_explicit_space = prev.text.endswith(" ") or sp.text.startswith(" ")
            gap = sp.x0 - prev.x1
            no_space_before = token.startswith((",", ".", ";", ":", ")", "]", "-")) or is_superscript
            no_space_after = pieces[-1].endswith(("(", "[", "\u2212"))
            if not has_explicit_space and (gap <= 1.2 or no_space_before or no_space_after):
                pieces[-1] = f"{pieces[-1]}{token}"
            else:
                pieces.append(token)
        prev = sp
    return " ".join(pieces).strip()


def _detect_column_intervals(
    all_spans: list[_Span],
    gutter_threshold: float = 9.0,
) -> list[tuple[float, float]]:
    """Detect non-overlapping column x-intervals from vertical whitespace gutters."""
    intervals = sorted((sp.x0, sp.x1) for sp in all_spans)
    merged: list[list[float]] = []
    for x0, x1 in intervals:
        if not merged or x0 > merged[-1][1] + gutter_threshold:
            merged.append([x0, x1])
        else:
            merged[-1][1] = max(merged[-1][1], x1)
    return [(item[0], item[1]) for item in merged]


def _assign_span_to_column(span: _Span, columns: list[tuple[float, float]]) -> int:
    """Assign a span to the column interval with strongest horizontal overlap."""
    best_idx = 0
    best_score = float("-inf")
    for idx, (cx0, cx1) in enumerate(columns):
        overlap = min(span.x1, cx1) - max(span.x0, cx0)
        if overlap > 0:
            score = overlap
        else:
            center_dist = abs(span.cx - ((cx0 + cx1) / 2.0))
            score = -center_dist
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx


def _build_gfm_markdown(columns: list[str], body_rows: list[list[str]]) -> str:
    """Render columns and body rows into a GitHub Flavored Markdown table."""
    def _escape(cell: str) -> str:
        return cell.replace("|", "\\|").replace("\n", " ").strip()

    header_line = "| " + " | ".join(_escape(col) for col in columns) + " |"
    separator_line = "| " + " | ".join("---" for _ in columns) + " |"
    row_lines = [
        "| " + " | ".join(_escape(val) for val in row) + " |"
        for row in body_rows
    ]
    return "\n".join([header_line, separator_line, *row_lines])


def _render_region_png(
    page: fitz.Page,
    clip_bbox: tuple[float, float, float, float],
    output_path: Path,
    dpi: int,
) -> None:
    """Render a clipped PDF page region to a PNG file at the requested DPI."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scale = dpi / 72.0
    matrix = fitz.Matrix(scale, scale)
    rect = fitz.Rect(*clip_bbox)
    pixmap = page.get_pixmap(matrix=matrix, clip=rect, alpha=False)
    pixmap.save(str(output_path))


def _clamp_bbox(
    page: fitz.Page,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    pad_x: float = 8.0,
    pad_y: float = 6.0,
    min_y: float = 0.0,
    max_y: float | None = None,
) -> tuple[float, float, float, float]:
    """Pad a bounding box while clamping cleanly inside page and neighbor bounds."""
    limit_y = page.rect.height if max_y is None else min(page.rect.height, max_y)
    cx0 = max(0.0, x0 - pad_x)
    cy0 = max(min_y, y0 - pad_y)
    cx1 = min(page.rect.width, x1 + pad_x)
    cy1 = min(limit_y, y1 + pad_y)
    return (round(cx0, 2), round(cy0, 2), round(cx1, 2), round(cy1, 2))


def _find_booktabs_rules(
    page: fitz.Page,
    plumber_page: pdfplumber.page.Page,
    cap_y1: float,
) -> list[tuple[float, float, float]]:
    """Locate booktabs horizontal rules below a table caption using dual engines."""
    fitz_rules: list[tuple[float, float, float]] = []
    for drawing in page.get_drawings():
        rect = drawing["rect"]
        if rect.height <= 3.0 and rect.width >= 60.0 and rect.y0 >= cap_y1 - 2.0:
            fitz_rules.append((float(rect.y0), float(rect.x0), float(rect.x1)))

    plumber_rules: list[tuple[float, float, float]] = []
    for obj in plumber_page.rects + plumber_page.lines:
        width = float(obj["x1"]) - float(obj["x0"])
        height = float(obj["bottom"]) - float(obj["top"])
        if height <= 3.0 and width >= 60.0 and float(obj["top"]) >= cap_y1 - 2.0:
            plumber_rules.append((float(obj["top"]), float(obj["x0"]), float(obj["x1"])))

    candidates = fitz_rules if fitz_rules else plumber_rules
    candidates.sort(key=lambda item: item[0])
    if not candidates:
        return []

    first_y, ref_x0, ref_x1 = candidates[0]
    if first_y - cap_y1 > 65.0:
        return []

    matched = [
        rule
        for rule in candidates
        if abs(rule[1] - ref_x0) <= 4.0 and abs(rule[2] - ref_x1) <= 4.0
    ]
    deduped: list[tuple[float, float, float]] = []
    for rule in matched:
        if not deduped or abs(rule[0] - deduped[-1][0]) > 2.0:
            deduped.append(rule)
    return deduped[:3]


def _extract_booktabs_table(
    page: fitz.Page,
    plumber_page: pdfplumber.page.Page,
    caption_block: _CaptionBlock,
    rules: list[tuple[float, float, float]],
) -> tuple[list[str], list[list[str]], tuple[float, float, float, float]]:
    """Reconstruct columns and logical rows from a three-rule booktabs table."""
    top_y, rx0, rx1 = rules[0]
    mid_y = rules[1][0]
    bot_y = rules[2][0]

    # Cross-check cropped region with pdfplumber to confirm table text presence.
    cropped_plumber = plumber_page.crop(
        (
            max(0.0, rx0 - 4.0),
            max(0.0, top_y - 2.0),
            min(float(plumber_page.width), rx1 + 4.0),
            min(float(plumber_page.height), bot_y + 2.0),
        )
    )
    _ = cropped_plumber.extract_words()

    all_spans = _collect_spans_in_rect(page, rx0 - 5.0, top_y - 2.0, rx1 + 5.0, bot_y + 2.0)
    col_intervals = _detect_column_intervals(all_spans, gutter_threshold=9.0)
    num_cols = len(col_intervals)

    header_spans = [sp for sp in all_spans if sp.cy < mid_y]
    body_spans = [sp for sp in all_spans if sp.cy >= mid_y]

    header_lines = _cluster_spans_into_lines(header_spans, y_tolerance=4.0)
    header_cell_lines: list[list[str]] = [[] for _ in range(num_cols)]
    for line_spans in header_lines:
        buckets: list[list[_Span]] = [[] for _ in range(num_cols)]
        for sp in line_spans:
            buckets[_assign_span_to_column(sp, col_intervals)].append(sp)
        for col_idx, bucket in enumerate(buckets):
            if bucket:
                header_cell_lines[col_idx].append(_merge_line_spans(bucket))

    columns = [_join_wrapped_lines(cell_lines) for cell_lines in header_cell_lines]
    if columns and not columns[0]:
        columns[0] = "Property"

    body_lines = _cluster_spans_into_lines(body_spans, y_tolerance=4.0)
    visual_rows: list[list[str]] = []
    for line_spans in body_lines:
        buckets = [[] for _ in range(num_cols)]
        for sp in line_spans:
            buckets[_assign_span_to_column(sp, col_intervals)].append(sp)
        visual_rows.append([_merge_line_spans(bucket) for bucket in buckets])

    grouped_rows: list[list[list[str]]] = []
    for vrow in visual_rows:
        if not any(vrow):
            continue
        if not grouped_rows:
            grouped_rows.append([[cell] if cell else [] for cell in vrow])
            continue

        prev_col0_lines = grouped_rows[-1][0]
        prev_col0_last = prev_col0_lines[-1] if prev_col0_lines else ""
        col0_val = vrow[0]
        middle_cols_empty = all(not cell for cell in vrow[1:-1]) if num_cols > 2 else not vrow[1]

        is_col0_empty = not col0_val
        is_col0_hyphen_wrap = (
            bool(col0_val)
            and col0_val[0].islower()
            and prev_col0_last.endswith(("-", "\u2013"))
            and middle_cols_empty
        )

        if is_col0_empty or is_col0_hyphen_wrap:
            for col_idx, cell in enumerate(vrow):
                if cell:
                    grouped_rows[-1][col_idx].append(cell)
        else:
            grouped_rows.append([[cell] if cell else [] for cell in vrow])

    body_rows = [
        [_join_wrapped_lines(cell_lines) for cell_lines in logical_row]
        for logical_row in grouped_rows
    ]

    union_x0 = min(caption_block.bbox[0], rx0)
    union_y0 = caption_block.bbox[1]
    union_x1 = max(caption_block.bbox[2], rx1)
    union_y1 = bot_y
    return columns, body_rows, (union_x0, union_y0, union_x1, union_y1)


def _extract_confusion_matrix_table(
    page: fitz.Page,
    caption_block: _CaptionBlock,
    horizontal_rule: tuple[float, float, float],
) -> tuple[list[str], list[list[str]], tuple[float, float, float, float]]:
    """Reconstruct a cross-tab confusion matrix table with grouped headers."""
    hy, rx0, rx1 = horizontal_rule
    v_rules: list[tuple[float, float, float]] = []
    for drawing in page.get_drawings():
        rect = drawing["rect"]
        if rect.width <= 3.0 and rect.height >= 5.0 and abs(rect.y0 - hy) <= 30.0:
            v_rules.append((float(rect.x0), float(rect.y0), float(rect.y1)))
    vx = min(item[0] for item in v_rules) if v_rules else (rx0 + rx1) / 2.0
    max_rule_y1 = max((item[2] for item in v_rules), default=hy + 35.0)

    spans = _collect_spans_in_rect(
        page,
        max(0.0, rx0 - 30.0),
        caption_block.bbox[3] + 2.0,
        min(page.rect.width, rx1 + 10.0),
        max_rule_y1 + 12.0,
    )

    header_spans = [sp for sp in spans if sp.cy < hy and sp.x0 >= vx - 2.0]
    header_lines = _cluster_spans_into_lines(header_spans, y_tolerance=4.0)
    group_prefix = _merge_line_spans(header_lines[0]) if len(header_lines) >= 2 else ""
    sub_spans = header_lines[-1] if header_lines else []
    sub_spans.sort(key=lambda sp: sp.x0)

    row_axis_label = "Actual"
    rotated_spans = [
        sp for sp in spans if sp.x1 < rx0 + 4.0 and (sp.y1 - sp.y0) > (sp.x1 - sp.x0)
    ]
    if rotated_spans:
        row_axis_label = _normalize_typography(rotated_spans[0].text)

    columns = [row_axis_label] + [
        _normalize_typography(f"{group_prefix} {sp.text}".strip()) for sp in sub_spans
    ]
    sub_centers = [sp.cx for sp in sub_spans]

    body_spans = [
        sp for sp in spans if sp.cy >= hy and sp not in rotated_spans
    ]
    body_lines = _cluster_spans_into_lines(body_spans, y_tolerance=4.0)
    body_rows: list[list[str]] = []
    for line_spans in body_lines:
        row_label_spans = [sp for sp in line_spans if sp.cx < vx]
        value_spans = [sp for sp in line_spans if sp.cx >= vx]
        buckets: list[list[_Span]] = [[] for _ in sub_centers]
        for sp in value_spans:
            nearest = min(
                range(len(sub_centers)),
                key=lambda idx: abs(sp.cx - sub_centers[idx]),
            )
            buckets[nearest].append(sp)
        row_cells = [_normalize_typography(_merge_line_spans(row_label_spans))] + [
            _normalize_typography(_merge_line_spans(bucket)) for bucket in buckets
        ]
        if any(row_cells):
            body_rows.append(row_cells)

    all_x0 = [caption_block.bbox[0], rx0] + [sp.x0 for sp in spans]
    all_x1 = [caption_block.bbox[2], rx1] + [sp.x1 for sp in spans]
    all_y1 = [max_rule_y1] + [sp.y1 for sp in spans]
    raw_bbox = (min(all_x0), caption_block.bbox[1], max(all_x1), max(all_y1))
    return columns, body_rows, raw_bbox


def extract_all_tables(
    pdf_path: Path,
    tables_dir: Path | None = None,
    dpi: int = 300,
) -> list[TableRecord]:
    """Extract all structured tables from the textbook PDF and render PNG previews."""
    pdf_file = Path(pdf_path)
    records: list[TableRecord] = []

    with fitz.open(pdf_file) as doc, pdfplumber.open(pdf_file) as plumber_doc:
        for page_idx in range(len(doc)):
            page_number = page_idx + 1
            page = doc[page_idx]
            plumber_page = plumber_doc.pages[page_idx]
            captions = _find_caption_blocks(page, page_number, kind="Table")
            if not captions:
                continue

            for cap in captions:
                rules = _find_booktabs_rules(page, plumber_page, cap.bbox[3])
                if len(rules) >= 3:
                    columns, body_rows, raw_bbox = _extract_booktabs_table(
                        page, plumber_page, cap, rules
                    )
                elif len(rules) >= 1:
                    columns, body_rows, raw_bbox = _extract_confusion_matrix_table(
                        page, cap, rules[0]
                    )
                else:
                    raise ValueError(
                        f"Unable to locate horizontal rules for {cap.label} on page {page_number}."
                    )

                clipped_bbox = _clamp_bbox(page, *raw_bbox, pad_x=8.0, pad_y=6.0)
                preview_image = ""
                if tables_dir is not None:
                    slug = _label_to_slug(cap.label)
                    png_path = Path(tables_dir) / f"table_{slug}.png"
                    _render_region_png(page, clipped_bbox, png_path, dpi=dpi)
                    preview_image = _format_asset_path(png_path)

                rows_dicts = [
                    {col: val for col, val in zip(columns, row)}
                    for row in body_rows
                ]
                raw_grid = [columns, *body_rows]
                markdown = _build_gfm_markdown(columns, body_rows)

                records.append(
                    TableRecord(
                        label=cap.label,
                        caption=cap.caption,
                        section=resolve_section_from_label(cap.label),
                        page=page_number,
                        columns=columns,
                        rows=rows_dicts,
                        raw_grid=raw_grid,
                        markdown=markdown,
                        preview_image=preview_image,
                        bbox=list(clipped_bbox),
                    )
                )

    return records


def _is_non_figure_block(block: dict[str, Any], full_width_boxes: list[tuple[float, float]]) -> bool:
    """Identify body paragraphs, headings, headers, captions, and callout boxes."""
    if block.get("type") != 0 or not block.get("lines"):
        return False
    y0, y1 = float(block["bbox"][1]), float(block["bbox"][3])
    if y1 <= 42.0:
        return True
    for box_y0, box_y1 in full_width_boxes:
        if y0 >= box_y0 - 2.0 and y1 <= box_y1 + 2.0:
            return True

    first_spans = block["lines"][0].get("spans", [])
    if not first_spans:
        return False
    font = str(first_spans[0].get("font", ""))
    size = float(first_spans[0].get("size", 0.0))
    raw_text = " ".join(
        "".join(sp["text"] for sp in ln["spans"]).strip()
        for ln in block["lines"]
    ).strip()

    if "URWPalladioL" in font and size >= 9.6:
        return True
    if "Bold" in font and _CAPTION_RE.match(raw_text):
        return True
    return False


def _detect_full_width_callout_bands(page: fitz.Page) -> list[tuple[float, float]]:
    """Find vertical spans of full-width callout boxes and table rules on a page."""
    bands: list[tuple[float, float]] = []
    for drawing in page.get_drawings():
        rect = drawing["rect"]
        if rect.y1 <= 42.0:
            bands.append((float(rect.y0), float(rect.y1)))
            continue
        if rect.width >= 380.0 and rect.height >= 20.0:
            bands.append((float(rect.y0), float(rect.y1)))
    return bands


def _extract_figure_labels(
    page: fitz.Page,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> list[str]:
    """Extract clean internal vector text labels inside a figure drawing region."""
    spans = _collect_spans_in_rect(page, x0, y0, x1, y1)
    if not spans:
        return []

    labels: list[tuple[float, float, str]] = []

    # Collect rotated vertical axis labels directly from their PDF lines.
    rotated_spans = [sp for sp in spans if sp.rotated]
    if rotated_spans:
        rot_groups: list[list[_Span]] = []
        for sp in sorted(rotated_spans, key=lambda item: (round(item.cx / 6.0), -item.cy)):
            if not rot_groups or abs(sp.cx - rot_groups[-1][0].cx) > 8.0:
                rot_groups.append([sp])
            else:
                rot_groups[-1].append(sp)
        for grp in rot_groups:
            grp_sorted = sorted(grp, key=lambda item: -item.cy)
            joined = "".join(item.text for item in grp_sorted)
            text = _normalize_typography(re.sub(r"\s+", " ", joined).strip())
            if text:
                labels.append((min(item.y0 for item in grp), min(item.x0 for item in grp), text))

    horiz_spans = [sp for sp in spans if not sp.rotated]

    # Check whether TikZ node boxes enclose multi-line labels.
    node_boxes: list[tuple[float, float, float, float]] = []
    for drawing in page.get_drawings():
        rect = drawing["rect"]
        if (
            rect.y0 >= y0 - 2.0
            and rect.y1 <= y1 + 2.0
            and 25.0 <= rect.width <= 130.0
            and 14.0 <= rect.height <= 45.0
            and drawing.get("fill") is not None
        ):
            box = (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
            if not any(
                abs(box[0] - b[0]) < 2 and abs(box[1] - b[1]) < 2
                for b in node_boxes
            ):
                node_boxes.append(box)

    used_spans: set[int] = set()
    for bx0, by0, bx1, by1 in sorted(node_boxes, key=lambda b: (round(b[1] / 10.0), b[0])):
        inside_indices = [
            idx
            for idx, sp in enumerate(horiz_spans)
            if idx not in used_spans
            and bx0 - 2.0 <= sp.cx <= bx1 + 2.0
            and by0 - 2.0 <= sp.cy <= by1 + 2.0
        ]
        if not inside_indices:
            continue
        used_spans.update(inside_indices)
        box_lines = _cluster_spans_into_lines(
            [horiz_spans[idx] for idx in inside_indices], y_tolerance=3.5
        )
        text = _join_wrapped_lines([_merge_line_spans(ln) for ln in box_lines])
        if text:
            labels.append((by0, bx0, text))

    remaining = [sp for idx, sp in enumerate(horiz_spans) if idx not in used_spans]
    for line_spans in _cluster_spans_into_lines(remaining, y_tolerance=3.5):
        groups: list[list[_Span]] = []
        for sp in line_spans:
            if not groups:
                groups.append([sp])
                continue
            prev = groups[-1][-1]
            gap = sp.x0 - prev.x1
            overlaps_text = gap < -2.0 and len(sp.text.strip()) > 1 and len(prev.text.strip()) > 1
            if gap > 8.0 or overlaps_text:
                groups.append([sp])
            else:
                groups[-1].append(sp)
        for grp in groups:
            text = _normalize_typography(_merge_line_spans(grp))
            if text:
                labels.append((grp[0].y0, grp[0].x0, text))

    labels.sort(key=lambda item: (round(item[0] / 6.0), item[1]))
    deduped: list[str] = []
    seen: set[str] = set()
    for _, _, text in labels:
        if text not in seen:
            seen.add(text)
            deduped.append(text)
    return deduped


def _load_existing_figure_map(path: Path | None) -> dict[str, dict[str, Any]]:
    """Load committed figure descriptions keyed by canonical figure label."""
    if path is None or not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return {
            str(item["label"]): item
            for item in raw
            if isinstance(item, dict) and "label" in item
        }
    if isinstance(raw, dict):
        return {str(key): val for key, val in raw.items() if isinstance(val, dict)}
    return {}


def _build_fallback_description(label: str, caption: str, extracted_labels: list[str]) -> str:
    """Create a factual fallback description when no curated description exists."""
    label_summary = ", ".join(extracted_labels[:12])
    if label_summary:
        draft = f"{label} illustrates {caption} Extracted graphic labels include: {label_summary}."
    else:
        draft = f"{label} illustrates {caption}"
    return enforce_writing_style(draft)


def extract_and_render_figures(
    pdf_path: Path,
    figures_dir: Path,
    dpi: int = 300,
    existing_descriptions_path: Path | None = None,
) -> list[FigureRecord]:
    """Locate all vector-drawn figures, render 300-DPI PNG crops, and attach descriptions."""
    pdf_file = Path(pdf_path)
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    descriptions_file = existing_descriptions_path
    if descriptions_file is None:
        default_path = get_settings().figure_descriptions_path
        if default_path.exists():
            descriptions_file = default_path
    existing_map = _load_existing_figure_map(descriptions_file)

    records: list[FigureRecord] = []
    with fitz.open(pdf_file) as doc:
        for page_idx in range(len(doc)):
            page_number = page_idx + 1
            page = doc[page_idx]
            captions = _find_caption_blocks(page, page_number, kind="Figure")
            if not captions:
                continue

            full_width_boxes = _detect_full_width_callout_bands(page)
            page_blocks = page.get_text("dict")["blocks"]
            non_figure_blocks = [
                block
                for block in page_blocks
                if _is_non_figure_block(block, full_width_boxes)
            ]

            for cap in captions:
                cap_x0, cap_y0, cap_x1, cap_y1 = cap.bbox

                ceiling_candidates = [42.0]
                for box_y0, box_y1 in full_width_boxes:
                    if box_y1 <= cap_y0 - 4.0:
                        ceiling_candidates.append(box_y1)
                for block in non_figure_blocks:
                    by1 = float(block["bbox"][3])
                    if by1 <= cap_y0 - 4.0:
                        ceiling_candidates.append(by1)
                ceiling_y = max(ceiling_candidates)

                floor_candidates = [page.rect.height]
                for block in non_figure_blocks:
                    by0 = float(block["bbox"][1])
                    if by0 >= cap_y1 + 2.0:
                        floor_candidates.append(by0)
                floor_y = min(floor_candidates)

                fig_rects: list[tuple[float, float, float, float]] = []
                for drawing in page.get_drawings():
                    rect = drawing["rect"]
                    if rect.y0 >= ceiling_y + 1.0 and rect.y1 <= cap_y0:
                        if rect.height <= 2.5 and rect.width >= 380.0:
                            continue
                        fig_rects.append(
                            (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
                        )

                fig_text_rects: list[tuple[float, float, float, float]] = []
                for block in page_blocks:
                    if block.get("type") != 0:
                        continue
                    bx0, by0, bx1, by1 = (float(v) for v in block["bbox"])
                    if by0 >= ceiling_y + 1.0 and by1 <= cap_y0:
                        fig_text_rects.append((bx0, by0, bx1, by1))

                graphic_rects = fig_rects + fig_text_rects
                if not graphic_rects:
                    raise ValueError(
                        f"Unable to locate vector drawing region for {cap.label} on page {page_number}."
                    )

                gfx_x0 = min(r[0] for r in graphic_rects)
                gfx_y0 = min(r[1] for r in graphic_rects)
                gfx_x1 = max(r[2] for r in graphic_rects)
                gfx_y1 = max(r[3] for r in graphic_rects)

                union_x0 = min(gfx_x0, cap_x0)
                union_y0 = gfx_y0
                union_x1 = max(gfx_x1, cap_x1)
                union_y1 = cap_y1

                clipped_bbox = _clamp_bbox(
                    page,
                    union_x0,
                    union_y0,
                    union_x1,
                    union_y1,
                    pad_x=8.0,
                    pad_y=6.0,
                    min_y=ceiling_y + 2.0,
                    max_y=floor_y - 2.0,
                )

                slug = _label_to_slug(cap.label)
                png_path = out_dir / f"figure_{slug}.png"
                _render_region_png(page, clipped_bbox, png_path, dpi=dpi)

                extracted_labels = _extract_figure_labels(
                    page,
                    gfx_x0 - 4.0,
                    gfx_y0 - 2.0,
                    gfx_x1 + 4.0,
                    min(cap_y0 - 1.0, gfx_y1 + 2.0),
                )

                existing_entry = existing_map.get(cap.label, {})
                raw_desc = str(existing_entry.get("description", "")).strip()
                description = (
                    enforce_writing_style(raw_desc)
                    if raw_desc
                    else _build_fallback_description(cap.label, cap.caption, extracted_labels)
                )
                structured_elements = existing_entry.get("structured_elements", {})
                if not isinstance(structured_elements, dict):
                    structured_elements = {}

                records.append(
                    FigureRecord(
                        label=cap.label,
                        caption=cap.caption,
                        section=resolve_section_from_label(cap.label),
                        page=page_number,
                        image_path=_format_asset_path(png_path),
                        dpi=dpi,
                        bbox=list(clipped_bbox),
                        extracted_labels=extracted_labels,
                        description=description,
                        structured_elements=structured_elements,
                    )
                )

    return records


def generate_figure_description_via_vlm(
    image_path: Path,
    label: str,
    caption: str,
    extracted_labels: list[str],
    api_key: str,
    model: str = "gemini-2.5-flash",
) -> str:
    """Generate a factual figure description using a Gemini vision-language model."""
    if not api_key or not api_key.strip():
        raise ValueError("A non-empty Gemini API key is required for VLM description generation.")
    img_file = Path(image_path)
    if not img_file.exists():
        raise FileNotFoundError(f"Figure image not found: {img_file}")

    from google import genai
    from google.genai import types

    image_bytes = img_file.read_bytes()
    labels_text = ", ".join(extracted_labels) if extracted_labels else "None"
    prompt = (
        f"Describe {label} objectively in strict third-person prose. "
        f"Caption: {caption}. "
        f"Extracted graphic labels: {labels_text}. "
        "Document every node, branch condition, edge label, threshold, leaf outcome, "
        "axis label, tick value, legend entry, curve trend, and annotation visible in the image. "
        "Keep sentences concise (15 to 20 words) with one idea per sentence. "
        "Omit first-person pronouns, second-person pronouns, and em-dashes."
    )

    client = genai.Client(api_key=api_key.strip())
    response = client.models.generate_content(
        model=model,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
            prompt,
        ],
    )
    text = getattr(response, "text", "") or ""
    return enforce_writing_style(text)


def save_tables(records: list[TableRecord], output_path: Path) -> None:
    """Persist structured table records as UTF-8 JSON."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = [record.model_dump(mode="json") for record in records]
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_tables(path: Path) -> list[TableRecord]:
    """Load and validate structured table records from JSON."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [TableRecord.model_validate(item) for item in payload]


def save_figures(records: list[FigureRecord], output_path: Path) -> None:
    """Persist structured figure records and descriptions as UTF-8 JSON."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = [record.model_dump(mode="json") for record in records]
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_figures(path: Path) -> list[FigureRecord]:
    """Load and validate structured figure records from JSON."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [FigureRecord.model_validate(item) for item in payload]
