"""Structure-aware chunking for Machine Learning Essentials retrieval units."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

from app.contracts import (
    ChunkRecord,
    FigureRecord,
    FormulaBlock,
    PageExtractionRecord,
    TableRecord,
    TextBlock,
    WorkedExampleBlock,
    enforce_writing_style,
    normalize_section_title,
    resolve_section_from_label,
)

PROSE_TARGET_CHARS = 600
PROSE_MAX_CHARS = 950
PROSE_OVERLAP_CHARS = 120

CHUNKING_RATIONALE: str = (
    "The chunker partitions prose into segments targeting 600 characters with a 950-character ceiling. "
    "This size aligns with textbook paragraphs while fitting dense retrieval context windows cleanly. "
    "Multi-chunk prose sections retain roughly 120 characters of trailing sentence overlap to preserve local continuity. "
    "Prose grouping enforces strict page and section boundary invariance, meaning text never merges across pages or headings. "
    "Tables, figures, mathematical formulas, and worked examples are preserved as atomic chunks, meaning single indivisible retrieval units. "
    "Keeping structured elements intact prevents broken table rows, split equations, and truncated numerical examples."
)

_DOT_LEADER_RE = re.compile(r"(?:\.\s*){4,}")
_ABBREV_ENDINGS = (
    "e.g.",
    "i.e.",
    "vs.",
    "cf.",
    "etc.",
    "fig.",
    "eq.",
    "dr.",
    "mr.",
    "mrs.",
    "ms.",
    "no.",
    "p.",
    "pp.",
)
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'`])")
_TOKEN_COUNT_RE = re.compile(r"\S+")


def _estimate_token_count(text: str) -> int:
    """Count whitespace-delimited tokens with a minimum value of one."""
    return max(1, len(_TOKEN_COUNT_RE.findall(text)))


def _clean_text(text: str) -> str:
    """Apply repository writing style rules and remove em-dashes."""
    return enforce_writing_style(text)


def _normalize_match_key(text: str) -> str:
    """Build a lowercase alphanumeric fingerprint for deduplication checks."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _token_set(text: str) -> set[str]:
    """Return normalized word tokens for overlap-based deduplication."""
    return {tok for tok in _normalize_match_key(text).split() if len(tok) > 1}


def _is_toc_block(text: str, section: str = "", heading: str = "", page: int = 1) -> bool:
    """Detect table-of-contents dot-leader content that pollutes retrieval."""
    combined_titles = f"{section} {heading}".lower()
    if "contents" in combined_titles and page <= 4:
        return True
    dot_leaders = _DOT_LEADER_RE.findall(text)
    if len(dot_leaders) >= 2:
        return True
    if page <= 4 and re.match(r"^\s*(?:iv\s+)?contents\b", text.strip(), re.IGNORECASE):
        if len(dot_leaders) >= 1 or len(re.findall(r"\b[1-9A]\.\d+\b", text)) >= 3:
            return True
    return False


def _resolve_page_section(
    raw_section: str,
    page: PageExtractionRecord | None,
    page_num: int,
) -> str:
    """Resolve a non-empty canonical section name for a block or page."""
    candidates = [raw_section]
    if page is not None:
        candidates.extend(
            [
                page.active_section_start,
                page.sections_on_page[0] if page.sections_on_page else "",
                page.chapter,
            ]
        )
    for candidate in candidates:
        normalized = normalize_section_title(candidate) if candidate else ""
        cleaned = _clean_text(normalized)
        if cleaned:
            return cleaned
    if page_num <= 4:
        return "Frontmatter"
    return f"Page {page_num}"


def _split_sentences(text: str) -> list[str]:
    """Split prose into sentences while preserving decimals and abbreviations."""
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []

    raw_parts = _SENTENCE_BREAK_RE.split(normalized)
    merged: list[str] = []
    for part in raw_parts:
        piece = part.strip()
        if not piece:
            continue
        if merged:
            prev_lower = merged[-1].lower()
            if any(prev_lower.endswith(abbr) for abbr in _ABBREV_ENDINGS):
                merged[-1] = f"{merged[-1]} {piece}"
                continue
            if re.search(r"(?:^|\s)[A-Za-z]\.$", merged[-1]):
                merged[-1] = f"{merged[-1]} {piece}"
                continue
        merged.append(piece)
    return merged


def _trailing_overlap(text: str, max_chars: int = PROSE_OVERLAP_CHARS) -> str:
    """Extract roughly one trailing sentence bounded by max_chars."""
    sentences = _split_sentences(text)
    if not sentences:
        return ""

    selected: list[str] = []
    total_len = 0
    for sentence in reversed(sentences):
        add_len = len(sentence) + (1 if selected else 0)
        if selected and total_len + add_len > max_chars:
            break
        if not selected and len(sentence) > max_chars:
            words = sentence.split()
            tail_words: list[str] = []
            tail_len = 0
            for word in reversed(words):
                step = len(word) + (1 if tail_words else 0)
                if tail_words and tail_len + step > max_chars:
                    break
                if not tail_words and len(word) > max_chars:
                    return word[-max_chars:]
                tail_words.append(word)
                tail_len += step
            return " ".join(reversed(tail_words)).strip()
        selected.append(sentence)
        total_len += add_len
        if len(selected) >= 1 and total_len >= int(max_chars * 0.55):
            break

    return " ".join(reversed(selected)).strip()


def _format_block_unit(block: TextBlock) -> str:
    """Format a regular prose block without duplicating its heading."""
    body = _clean_text(block.text)
    heading = _clean_text(block.heading)
    if not body:
        return heading
    if not heading:
        return body
    if body.lower().startswith(heading.lower()):
        return body
    if heading.endswith((":", ".", "!", "?")):
        return f"{heading} {body}"
    return f"{heading}: {body}"


def _build_chunk_record(
    chunk_id: str,
    text: str,
    section: str,
    page: int,
    chunk_type: str,
    label: str = "",
    preview_asset: str = "",
) -> ChunkRecord:
    """Create a style-cleaned, Pydantic-validated ChunkRecord."""
    cleaned_text = _clean_text(text)
    cleaned_section = _clean_text(section) or f"Page {page}"
    cleaned_label = _clean_text(label) if chunk_type in ("table", "figure") else ""
    if chunk_type in ("table", "figure") and not cleaned_label:
        cleaned_label = f"{chunk_type.title()} p.{page}"
    return ChunkRecord(
        chunk_id=chunk_id,
        text=cleaned_text,
        section=cleaned_section,
        page=page,
        type=chunk_type,  # type: ignore[arg-type]
        label=cleaned_label,
        token_count=_estimate_token_count(cleaned_text),
        char_count=len(cleaned_text),
        preview_asset=preview_asset.strip(),
    )


def _generate_markdown_fallback(table: TableRecord) -> str:
    """Build a Markdown table when table.markdown is empty."""
    if table.columns and table.rows:
        headers = [_clean_text(col) for col in table.columns]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for row in table.rows:
            cells = [_clean_text(str(row.get(col, ""))) for col in table.columns]
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)
    if len(table.raw_grid) >= 2:
        headers = [_clean_text(cell) for cell in table.raw_grid[0]]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for raw_row in table.raw_grid[1:]:
            padded = list(raw_row) + [""] * max(0, len(headers) - len(raw_row))
            cells = [_clean_text(cell) for cell in padded[: len(headers)]]
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)
    return ""


def _verbalize_table_rows(table: TableRecord) -> list[str]:
    """Emit row-column verbalization lines for lexical and semantic matching."""
    lines: list[str] = []
    if table.rows:
        columns = list(table.columns)
        if not columns:
            seen: list[str] = []
            for row in table.rows:
                for key in row:
                    if key not in seen:
                        seen.append(key)
            columns = seen
        if not columns:
            return lines

        first_col = columns[0]
        for idx, row in enumerate(table.rows, start=1):
            first_val = _clean_text(str(row.get(first_col, "")))
            pairs: list[str] = []
            for col_idx, col in enumerate(columns[1:], start=2):
                val = _clean_text(str(row.get(col, "")))
                if not val:
                    continue
                col_label = _clean_text(col) or f"Column {col_idx}"
                pairs.append(f"{col_label} = {val}")
            if first_val and pairs:
                lines.append(f"Row {first_val}: {'; '.join(pairs)}.")
            elif first_val:
                lines.append(f"Row {first_val}.")
            elif pairs:
                lines.append(f"Row {idx}: {'; '.join(pairs)}.")
        return lines

    if len(table.raw_grid) >= 2:
        headers = [_clean_text(h) for h in table.raw_grid[0]]
        for idx, raw_row in enumerate(table.raw_grid[1:], start=1):
            if not raw_row:
                continue
            first_val = _clean_text(raw_row[0])
            pairs = []
            for col_idx in range(1, min(len(headers), len(raw_row))):
                val = _clean_text(raw_row[col_idx])
                if not val:
                    continue
                col_label = headers[col_idx] or f"Column {col_idx + 1}"
                pairs.append(f"{col_label} = {val}")
            if first_val and pairs:
                lines.append(f"Row {first_val}: {'; '.join(pairs)}.")
            elif first_val:
                lines.append(f"Row {first_val}.")
            elif pairs:
                lines.append(f"Row {idx}: {'; '.join(pairs)}.")
    return lines


def _format_table_chunk(table: TableRecord, chunk_id: str) -> ChunkRecord:
    """Create one atomic table ChunkRecord with Markdown and row verbalizations."""
    label = _clean_text(table.label)
    section = resolve_section_from_label(label, fallback=table.section)
    section = _clean_text(section) or f"Page {table.page}"
    caption = _clean_text(table.caption)

    prefix = f"[{section} | PDF p.{table.page} | {label}]"
    header = f"Section: {section} | {label}: {caption}" if caption else f"Section: {section} | {label}"
    markdown = _clean_text(table.markdown) if table.markdown.strip() else _generate_markdown_fallback(table)
    verbalizations = _verbalize_table_rows(table)

    parts = [prefix, header]
    if markdown:
        parts.append(markdown)
    if verbalizations:
        parts.append("\n".join(verbalizations))

    return _build_chunk_record(
        chunk_id=chunk_id,
        text="\n\n".join(parts),
        section=section,
        page=table.page,
        chunk_type="table",
        label=label,
        preview_asset=table.preview_image,
    )


def _format_figure_chunk(figure: FigureRecord, chunk_id: str) -> ChunkRecord:
    """Create one atomic figure ChunkRecord containing verified description and labels."""
    label = _clean_text(figure.label)
    section = resolve_section_from_label(label, fallback=figure.section)
    section = _clean_text(section) or f"Page {figure.page}"
    caption = _clean_text(figure.caption)
    description = _clean_text(figure.description)

    prefix = f"[{section} | PDF p.{figure.page} | {label}]"
    header = f"Section: {section} | {label}: {caption}" if caption else f"Section: {section} | {label}"

    stated_lower = f"{caption} {description}".lower()
    extra_labels: list[str] = []
    seen_labels: set[str] = set()
    for raw_lbl in figure.extracted_labels:
        lbl = _clean_text(raw_lbl)
        lbl_key = lbl.lower()
        if not lbl or lbl_key in seen_labels:
            continue
        seen_labels.add(lbl_key)
        if lbl_key not in stated_lower:
            extra_labels.append(lbl)

    parts = [prefix, header]
    if description:
        parts.append(description)
    if extra_labels:
        parts.append(f"Extracted labels: {'; '.join(extra_labels)}.")

    return _build_chunk_record(
        chunk_id=chunk_id,
        text="\n\n".join(parts),
        section=section,
        page=figure.page,
        chunk_type="figure",
        label=label,
        preview_asset=figure.image_path,
    )


def _format_formula_chunk(
    formula: FormulaBlock,
    page_record: PageExtractionRecord | None,
    chunk_id: str,
) -> ChunkRecord:
    """Create one atomic formula ChunkRecord preserving equation and definitions."""
    section = _resolve_page_section(formula.section, page_record, formula.page)
    eq_id = _clean_text(formula.equation_id)
    expression = _clean_text(formula.expression)
    context = _clean_text(formula.context)

    prefix = f"[{section} | PDF p.{formula.page}]"
    header = f"Section: {section} | Equation {eq_id}" if eq_id else f"Section: {section} | Formula"
    lines = [prefix, header]
    if expression:
        lines.append(f"Formula: {expression}")
    if context:
        lines.append(f"Context: {context}")

    return _build_chunk_record(
        chunk_id=chunk_id,
        text="\n".join(lines),
        section=section,
        page=formula.page,
        chunk_type="formula",
        label="",
    )


def _format_formula_text_block(
    block: TextBlock,
    page_record: PageExtractionRecord | None,
    chunk_id: str,
) -> ChunkRecord:
    """Create one atomic formula ChunkRecord from a formula TextBlock."""
    section = _resolve_page_section(block.section, page_record, block.page)
    prefix = f"[{section} | PDF p.{block.page}]"
    content = _format_block_unit(block)
    return _build_chunk_record(
        chunk_id=chunk_id,
        text=f"{prefix}\nSection: {section} | Formula\n{content}",
        section=section,
        page=block.page,
        chunk_type="formula",
        label="",
    )


def _format_worked_example_chunk(
    example: WorkedExampleBlock,
    page_record: PageExtractionRecord | None,
    chunk_id: str,
) -> ChunkRecord:
    """Create one atomic worked-example ChunkRecord with type text."""
    section = _resolve_page_section(example.section, page_record, example.page)
    title = _clean_text(example.title)
    body = _clean_text(example.body)
    formula_hint = _clean_text(example.formula_hint)

    prefix = f"[{section} | PDF p.{example.page}]"
    lines = [prefix]
    if title:
        if "worked example" not in title.lower():
            lines.append(f"Worked Example: {title}")
        else:
            lines.append(title)
    if body:
        lines.append(body)
    if formula_hint and formula_hint.lower() not in body.lower():
        lines.append(f"Formula: {formula_hint}")

    return _build_chunk_record(
        chunk_id=chunk_id,
        text="\n".join(lines),
        section=section,
        page=example.page,
        chunk_type="text",
        label="",
    )


def _format_worked_example_text_block(
    block: TextBlock,
    page_record: PageExtractionRecord | None,
    chunk_id: str,
) -> ChunkRecord:
    """Create one atomic worked-example ChunkRecord from a TextBlock."""
    section = _resolve_page_section(block.section, page_record, block.page)
    prefix = f"[{section} | PDF p.{block.page}]"
    content = _format_block_unit(block)
    if "worked example" not in content.lower():
        content = f"Worked Example: {content}"
    return _build_chunk_record(
        chunk_id=chunk_id,
        text=f"{prefix}\n{content}",
        section=section,
        page=block.page,
        chunk_type="text",
        label="",
    )


def _matches_worked_example(block: TextBlock, example: WorkedExampleBlock) -> bool:
    """Check whether a worked_example TextBlock duplicates a WorkedExampleBlock."""
    block_combined = _normalize_match_key(f"{block.heading} {block.text}")
    ex_title = _normalize_match_key(example.title)
    ex_body = _normalize_match_key(example.body)

    if ex_title and len(ex_title) >= 6 and ex_title in block_combined:
        return True
    if ex_body and len(ex_body) >= 24:
        snippet = ex_body[:80]
        if snippet in block_combined:
            return True
    block_body = _normalize_match_key(block.text)
    if block_body and len(block_body) >= 24 and block_body[:80] in ex_body:
        return True

    block_tokens = _token_set(f"{block.heading} {block.text}")
    ex_tokens = _token_set(f"{example.title} {example.body}")
    if block_tokens and ex_tokens:
        overlap = len(block_tokens & ex_tokens) / min(len(block_tokens), len(ex_tokens))
        if overlap >= 0.6:
            return True
    return False


def _matches_formula(block: TextBlock, formula: FormulaBlock) -> bool:
    """Check whether a formula TextBlock duplicates a FormulaBlock."""
    block_norm = _normalize_match_key(f"{block.heading} {block.text}")
    eq_id = _normalize_match_key(formula.equation_id)
    expr_norm = _normalize_match_key(formula.expression)

    if eq_id and len(eq_id) >= 3 and eq_id in block_norm:
        return True
    if expr_norm and len(expr_norm) >= 6 and expr_norm in block_norm:
        return True
    if block_norm and len(block_norm) >= 6 and block_norm in expr_norm:
        return True

    block_tokens = _token_set(f"{block.heading} {block.text}")
    formula_tokens = _token_set(f"{formula.expression} {formula.context}")
    if block_tokens and formula_tokens:
        overlap = len(block_tokens & formula_tokens) / min(len(block_tokens), len(formula_tokens))
        if overlap >= 0.65:
            return True
    return False


def _pack_prose_group(
    blocks: list[TextBlock],
    section: str,
    page: int,
    next_id: Callable[[str], str],
) -> list[ChunkRecord]:
    """Pack adjacent prose blocks from one (page, section) into bounded chunks."""
    prefix = f"[{section} | PDF p.{page}]\n"
    effective_target = max(200, PROSE_TARGET_CHARS - len(prefix))
    effective_max = max(effective_target + 100, PROSE_MAX_CHARS - len(prefix))

    units: list[tuple[str, bool]] = []
    for block in blocks:
        formatted = _format_block_unit(block)
        if not formatted:
            continue
        keep_intact = block.block_kind in ("definition", "key_idea")
        units.append((formatted, keep_intact))

    if not units:
        return []

    raw_bodies: list[str] = []
    current_parts: list[str] = []
    current_has_new = False

    def current_text() -> str:
        return "\n\n".join(current_parts)

    def flush_with_overlap() -> None:
        nonlocal current_parts, current_has_new
        if not current_parts or not current_has_new:
            return
        completed = current_text()
        raw_bodies.append(completed)
        overlap = _trailing_overlap(completed, PROSE_OVERLAP_CHARS)
        current_parts = [overlap] if overlap else []
        current_has_new = False

    def append_sentence_stream(text: str) -> None:
        nonlocal current_parts, current_has_new
        sentences = _split_sentences(text)
        if not sentences:
            return
        sent_buf: list[str] = []

        def combined_len(extra_sentence: str) -> int:
            base = current_text()
            existing_sent = " ".join(sent_buf)
            parts_len = len(base)
            if existing_sent:
                parts_len += (2 if base else 0) + len(existing_sent)
            sep = 1 if existing_sent else (2 if base else 0)
            return parts_len + sep + len(extra_sentence)

        for sentence in sentences:
            if not current_parts and not sent_buf:
                sent_buf.append(sentence)
                current_has_new = True
                continue

            cand_len = combined_len(sentence)
            if cand_len <= effective_target:
                sent_buf.append(sentence)
                current_has_new = True
                continue

            current_total = len(current_text()) + (
                (2 if current_parts else 0) + len(" ".join(sent_buf)) if sent_buf else 0
            )
            if cand_len <= effective_max and (
                not current_has_new or current_total < int(effective_target * 0.75)
            ):
                sent_buf.append(sentence)
                current_has_new = True
                continue

            if sent_buf:
                current_parts.append(" ".join(sent_buf))
                sent_buf = []
            if current_has_new:
                flush_with_overlap()

            if current_parts and len(current_text()) + 2 + len(sentence) > effective_max:
                current_parts = []
            sent_buf.append(sentence)
            current_has_new = True

        if sent_buf:
            current_parts.append(" ".join(sent_buf))

    for unit_text, keep_intact in units:
        if len(unit_text) > effective_max:
            if keep_intact:
                if current_has_new:
                    raw_bodies.append(current_text())
                current_parts = []
                current_has_new = False
                raw_bodies.append(unit_text)
            else:
                append_sentence_stream(unit_text)
            continue

        if not current_parts:
            current_parts.append(unit_text)
            current_has_new = True
            continue

        cur_len = len(current_text())
        cand_len = cur_len + 2 + len(unit_text)
        if cand_len <= effective_target:
            current_parts.append(unit_text)
            current_has_new = True
        elif cand_len <= effective_max and (
            not current_has_new or cur_len < int(effective_target * 0.75)
        ):
            current_parts.append(unit_text)
            current_has_new = True
        else:
            if current_has_new:
                flush_with_overlap()
            if current_parts and len(current_text()) + 2 + len(unit_text) > effective_max:
                current_parts = []
            current_parts.append(unit_text)
            current_has_new = True

    if current_parts and current_has_new:
        raw_bodies.append(current_text())

    chunks: list[ChunkRecord] = []
    for body in raw_bodies:
        chunks.append(
            _build_chunk_record(
                chunk_id=next_id("text"),
                text=f"{prefix}{body}",
                section=section,
                page=page,
                chunk_type="text",
                label="",
            )
        )
    return chunks


def build_chunks(
    pages: list[PageExtractionRecord],
    tables: list[TableRecord],
    figures: list[FigureRecord],
) -> list[ChunkRecord]:
    """Convert extracted pages, tables, and figures into validated ChunkRecord units."""
    pages_by_num: dict[int, PageExtractionRecord] = {p.page: p for p in pages}
    tables_by_page: dict[int, list[TableRecord]] = {}
    for table in tables:
        tables_by_page.setdefault(table.page, []).append(table)
    figures_by_page: dict[int, list[FigureRecord]] = {}
    for figure in figures:
        figures_by_page.setdefault(figure.page, []).append(figure)

    all_page_nums = sorted(
        set(pages_by_num.keys()) | set(tables_by_page.keys()) | set(figures_by_page.keys())
    )

    chunks: list[ChunkRecord] = []

    for page_num in all_page_nums:
        counters: dict[str, int] = {}

        def next_chunk_id(kind: str, p_num: int = page_num) -> str:
            counters[kind] = counters.get(kind, 0) + 1
            return f"p{p_num:02d}_{kind}_{counters[kind]:02d}"

        page = pages_by_num.get(page_num)
        page_tables = tables_by_page.get(page_num, [])
        page_figures = figures_by_page.get(page_num, [])

        if page is not None:
            emitted_example_indices: set[int] = set()
            emitted_formula_indices: set[int] = set()

            prose_run: list[TextBlock] = []
            prose_section: str = ""

            def flush_prose() -> None:
                nonlocal prose_run, prose_section
                if prose_run and prose_section:
                    chunks.extend(
                        _pack_prose_group(
                            blocks=prose_run,
                            section=prose_section,
                            page=page_num,
                            next_id=next_chunk_id,
                        )
                    )
                prose_run = []
                prose_section = ""

            for block in page.blocks:
                if block.block_kind == "worked_example":
                    flush_prose()
                    matched_idx: int | None = None
                    for idx, ex in enumerate(page.worked_examples):
                        if _matches_worked_example(block, ex):
                            matched_idx = idx
                            break
                    if matched_idx is not None:
                        if matched_idx not in emitted_example_indices:
                            emitted_example_indices.add(matched_idx)
                            chunks.append(
                                _format_worked_example_chunk(
                                    page.worked_examples[matched_idx],
                                    page,
                                    next_chunk_id("example"),
                                )
                            )
                    elif _clean_text(block.text):
                        chunks.append(
                            _format_worked_example_text_block(
                                block,
                                page,
                                next_chunk_id("example"),
                            )
                        )
                    continue

                if block.block_kind == "formula":
                    flush_prose()
                    matched_f_idx: int | None = None
                    for idx, formula in enumerate(page.formulas):
                        if _matches_formula(block, formula):
                            matched_f_idx = idx
                            break
                    if matched_f_idx is not None:
                        if matched_f_idx not in emitted_formula_indices:
                            emitted_formula_indices.add(matched_f_idx)
                            chunks.append(
                                _format_formula_chunk(
                                    page.formulas[matched_f_idx],
                                    page,
                                    next_chunk_id("formula"),
                                )
                            )
                    elif _clean_text(block.text):
                        chunks.append(
                            _format_formula_text_block(
                                block,
                                page,
                                next_chunk_id("formula"),
                            )
                        )
                    continue

                block_section = _resolve_page_section(block.section, page, page_num)
                if _is_toc_block(block.text, block_section, block.heading, page_num):
                    continue
                if not _clean_text(block.text) and not _clean_text(block.heading):
                    continue

                if prose_run and block_section != prose_section:
                    flush_prose()
                prose_section = block_section
                prose_run.append(block)

            flush_prose()

            for idx, ex in enumerate(page.worked_examples):
                if idx in emitted_example_indices:
                    continue
                if not _clean_text(ex.body) and not _clean_text(ex.title):
                    continue
                emitted_example_indices.add(idx)
                chunks.append(
                    _format_worked_example_chunk(ex, page, next_chunk_id("example"))
                )

            for idx, formula in enumerate(page.formulas):
                if idx in emitted_formula_indices:
                    continue
                if not _clean_text(formula.expression) and not _clean_text(formula.context):
                    continue
                emitted_formula_indices.add(idx)
                chunks.append(
                    _format_formula_chunk(formula, page, next_chunk_id("formula"))
                )

            if (
                not page.blocks
                and not page.worked_examples
                and not page.formulas
                and not page_tables
                and not page_figures
                and _clean_text(page.clean_text)
                and not _is_toc_block(
                    page.clean_text,
                    page.active_section_start,
                    page.chapter,
                    page_num,
                )
            ):
                fallback_section = _resolve_page_section("", page, page_num)
                fallback_block = TextBlock(
                    block_kind="frontmatter" if page_num <= 4 else "paragraph",
                    text=page.clean_text,
                    section=fallback_section,
                    page=page_num,
                )
                chunks.extend(
                    _pack_prose_group(
                        blocks=[fallback_block],
                        section=fallback_section,
                        page=page_num,
                        next_id=next_chunk_id,
                    )
                )

        for table in page_tables:
            chunks.append(_format_table_chunk(table, next_chunk_id("table")))

        for figure in page_figures:
            chunks.append(_format_figure_chunk(figure, next_chunk_id("figure")))

    return chunks


def save_chunks(chunks: list[ChunkRecord], output_path: Path) -> None:
    """Serialize ChunkRecord objects to a UTF-8 JSON file."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = [chunk.model_dump(mode="json") for chunk in chunks]
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_chunks(path: Path) -> list[ChunkRecord]:
    """Load and validate ChunkRecord objects from a JSON file."""
    source = Path(path)
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected a JSON list in {source}, got {type(raw).__name__}.")
    return [ChunkRecord.model_validate(item) for item in raw]
