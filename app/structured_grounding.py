"""Deterministic relational table projection and decision-tree graph traversal helpers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.contracts import FigureRecord, RetrievedChunk, SourceItem, TableRecord, enforce_writing_style

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "with",
        "according",
        "table",
        "figure",
        "book",
        "model",
        "models",
        "compare",
        "compared",
        "versus",
        "differ",
        "between",
    }
)


@dataclass(frozen=True)
class StructuredEvidence:
    """Verified structured projection from a retrieved table or decision-tree figure."""

    kind: str
    prompt_block: str
    verified_answer: str
    required_any_groups: tuple[tuple[str, ...], ...]
    forbidden_terms: tuple[str, ...]
    source_item: SourceItem


def _tokenize_content(text: str) -> set[str]:
    """Tokenize text into canonical lowercase stems excluding common stopwords."""
    cleaned = re.sub(r"[^a-z0-9\.\-]+", " ", text.lower())
    tokens: set[str] = set()
    for tok in cleaned.split():
        tok = tok.strip(".-")
        if len(tok) >= 2 and tok not in _STOPWORDS:
            if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
                tokens.add(tok[:-1])
            else:
                tokens.add(tok)
    return tokens


@lru_cache(maxsize=4)
def _load_tables_by_label(tables_path_str: str) -> dict[str, TableRecord]:
    """Load and cache TableRecord entries keyed by canonical table label."""
    path = Path(tables_path_str)
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {item["label"]: TableRecord.model_validate(item) for item in raw}


@lru_cache(maxsize=4)
def _load_figures_by_label(figures_path_str: str) -> dict[str, FigureRecord]:
    """Load and cache FigureRecord entries keyed by canonical figure label."""
    path = Path(figures_path_str)
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {item["label"]: FigureRecord.model_validate(item) for item in raw}


def _eval_threshold_condition(question: str, condition: str) -> tuple[str | None, str]:
    """Evaluate a numeric threshold node condition such as 'Income above 40k?'."""
    match = re.match(
        r"^\s*([A-Za-z][A-Za-z0-9 \-]+?)\s+(above|greater than|exceeds|over|below|less than)\s+"
        r"(\d+(?:\.\d+)?)(k)?\s*\??\s*$",
        condition,
        re.IGNORECASE,
    )
    if not match:
        return None, ""

    metric = re.sub(r"\s+", " ", match.group(1)).strip().lower()
    comparator = match.group(2).lower()
    raw_num = match.group(3)
    k_suffix = match.group(4) or ""
    thresh_val = float(raw_num) * (1000.0 if k_suffix else 1.0)
    thresh_label = f"{raw_num}{k_suffix}"
    q_lower = question.lower()

    # Check explicit negation of the threshold phrase (for example, "income not above 40k").
    neg_pattern = re.compile(
        rf"\b{re.escape(metric)}\s+(?:is\s+)?(?:not\s+{re.escape(comparator)}|"
        rf"at\s+most|<=|under|below|less\s+than)\s+\$?{re.escape(thresh_label)}\b",
        re.IGNORECASE,
    )
    if comparator in {"above", "greater than", "exceeds", "over"} and neg_pattern.search(q_lower):
        return "no", f"node '{condition}' evaluates to no ({metric} is not {comparator} {thresh_label})"

    # Check explicit affirmation of the threshold phrase (for example, "income above 40k").
    pos_pattern = re.compile(
        rf"\b{re.escape(metric)}\s+(?:is\s+)?(?:{re.escape(comparator)}|over|exceeds|more\s+than|>)\s+"
        rf"\$?{re.escape(thresh_label)}\b",
        re.IGNORECASE,
    )
    if comparator in {"above", "greater than", "exceeds", "over"} and pos_pattern.search(q_lower):
        return "yes", f"node '{condition}' evaluates to yes ({metric} is {comparator} {thresh_label})"

    # Check explicit numeric assignment (for example, "debt ratio 0.5" or "income 50k").
    val_pattern = re.compile(
        rf"\b{re.escape(metric)}\s*(?:is|=|of|:)?\s*\$?(\d+(?:,\d{{3}})*(?:\.\d+)?)(k)?\b",
        re.IGNORECASE,
    )
    val_match = val_pattern.search(q_lower)
    if val_match:
        q_num = float(val_match.group(1).replace(",", ""))
        q_k = val_match.group(2) or ""
        q_val = q_num * (1000.0 if q_k else 1.0)
        q_label = f"{val_match.group(1)}{q_k}"
        if comparator in {"above", "greater than", "exceeds", "over"}:
            holds = q_val > thresh_val
            op = ">"
        else:
            holds = q_val < thresh_val
            op = "<"
        branch = "yes" if holds else "no"
        detail = (
            f"node '{condition}' evaluates to {branch} because {metric} {q_label} "
            f"satisfies {q_val:g} {op} {thresh_val:g} ({holds})"
        )
        return branch, detail

    return None, ""


def _eval_boolean_condition(question: str, condition: str) -> tuple[str | None, str]:
    """Evaluate a boolean attribute node condition such as 'Has guarantor?'."""
    match = re.match(r"^\s*has\s+([A-Za-z][A-Za-z0-9 \-]+?)\s*\??\s*$", condition, re.IGNORECASE)
    if not match:
        return None, ""
    attr = match.group(1).strip().lower()
    q_lower = question.lower()
    if attr not in q_lower:
        return None, ""

    neg_patterns = (
        rf"\b(?:no|without|lacks?|does\s+not\s+have(?:\s+a)?|doesn't\s+have(?:\s+a)?)\s+{re.escape(attr)}\b",
        rf"\b{re.escape(attr)}\s*(?:is|=|:)\s*(?:no|false|none|absent)\b",
    )
    for pat in neg_patterns:
        if re.search(pat, q_lower):
            return "no", f"{condition} evaluates to no (no {attr})"

    pos_patterns = (
        rf"\b(?:has(?:\s+a)?|with(?:\s+a)?)\s+{re.escape(attr)}\b",
        rf"\b{re.escape(attr)}\s*(?:is|=|:)\s*(?:yes|true|present)\b",
    )
    for pat in pos_patterns:
        if re.search(pat, q_lower):
            return "yes", f"{condition} evaluates to yes (has {attr})"

    return None, ""


def evaluate_decision_tree_query(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
) -> StructuredEvidence | None:
    """Traverse a retrieved decision-tree figure graph from root to leaf deterministically."""
    settings = get_settings()
    figures_map = _load_figures_by_label(str(settings.figure_descriptions_path))
    if not figures_map:
        return None

    q_low = question.lower()
    explicit_fig_codes = re.findall(
        r"\b(?:figure|fig\.?)\s+([a-z]\.\d+(?:\.\d+)*|\d+(?:\.\d+)+)\b",
        q_low,
    )
    explicit_fig_labels = {f"figure {code}" for code in explicit_fig_codes}

    for item in retrieved_chunks:
        chunk = item.chunk
        if chunk.type != "figure" or chunk.label not in figures_map:
            continue
        if explicit_fig_labels and chunk.label.lower() not in explicit_fig_labels:
            continue
        fig = figures_map[chunk.label]
        structured = fig.structured_elements or {}
        if structured.get("diagram_type") != "decision_tree":
            continue

        root = str(structured.get("root") or "").strip()
        edges = structured.get("edges") or []
        leaves = {str(leaf).strip() for leaf in (structured.get("leaves") or [])}
        if not root or not edges:
            continue

        edge_lookup: dict[tuple[str, str], str] = {}
        for edge in edges:
            src = str(edge.get("from") or "").strip()
            branch = str(edge.get("branch") or "").strip().lower()
            dst = str(edge.get("to") or "").strip()
            if src and branch and dst:
                edge_lookup[(src, branch)] = dst

        current = root
        trace: list[str] = []
        visited: set[str] = set()
        while current not in leaves and current not in visited:
            visited.add(current)
            branch, detail = _eval_threshold_condition(question, current)
            if branch is None:
                branch, detail = _eval_boolean_condition(question, current)
            if branch is None:
                break
            nxt = edge_lookup.get((current, branch))
            if not nxt:
                break
            trace.append(detail)
            current = nxt

        if current in leaves and trace:
            outcome = current
            outcome_lower = outcome.lower()
            q_asks_approve = "approve" in question.lower()
            if outcome_lower == "reject" and q_asks_approve:
                lead = "No, reject."
            elif outcome_lower == "approve" and q_asks_approve:
                lead = "Yes, approve."
            else:
                lead = f"The decision outcome is {outcome}."

            trace_text = "; then ".join(trace)
            verified_answer = enforce_writing_style(
                f"{lead} In {fig.label} (Section {fig.section}, page {fig.page}), "
                f"{trace_text}, reaching the {outcome} leaf."
            )
            prompt_block = (
                f"VERIFIED DECISION-TREE TRAVERSAL ({fig.label}, Section {fig.section}, page {fig.page}):\n"
                + "\n".join(f"- Step {idx}: {step}" for idx, step in enumerate(trace, start=1))
                + f"\n- Leaf Outcome: {outcome}\n"
                + f"- Direct Summary: {verified_answer}"
            )
            other_outcomes = tuple(
                leaf.lower() for leaf in leaves if leaf.lower() != outcome_lower
            )
            required_groups: list[tuple[str, ...]] = [(outcome_lower,)]
            if outcome_lower == "reject" and q_asks_approve:
                required_groups.append(("no", "reject"))
            return StructuredEvidence(
                kind="decision_tree",
                prompt_block=prompt_block,
                verified_answer=verified_answer,
                required_any_groups=tuple(required_groups),
                forbidden_terms=other_outcomes,
                source_item=SourceItem(
                    section=fig.section,
                    page=fig.page,
                    type="figure",
                    label=fig.label,
                ),
            )
    return None


def _entity_aliases(entity: str) -> tuple[str, ...]:
    """Build acceptable matching aliases for a row entity name."""
    low = entity.lower().strip()
    aliases = [low]
    if "k-nearest" in low:
        aliases.extend(["k-nn", "knn", "k-nearest neighbours", "k-nearest neighbors"])
    if "kernel svm" in low:
        aliases.extend(["kernel svm", "svm"])
    if "naïve bayes" in low or "naive bayes" in low:
        aliases.extend(["naive bayes", "naïve bayes"])
    if "overfit" in low:
        aliases.extend(["overfitting", "overfit", "high variance"])
    if "underfit" in low:
        aliases.extend(["underfitting", "underfit", "high bias"])
    return tuple(dict.fromkeys(aliases))


def _is_yes_no_question(question: str) -> bool:
    """Return True when the question opens with an auxiliary yes/no or presupposition verb."""
    return bool(
        re.match(
            r"^\s*(?:does|do|is|are|can|will|should|why\s+(?:does|do|is|are|can))\b",
            question,
            re.IGNORECASE,
        )
    )


_TABLE_NUM_TOKEN_RE = re.compile(r"^[a-z]?\d+(?:\.\d+)+$")


def _has_col_value_proximity(
    q_lower: str,
    col: str,
    cell_val: str,
    all_columns: list[str],
) -> bool:
    """Return True when a column keyword appears near a matching cell value in the question."""
    col_tokens = _tokenize_content(col)
    other_tokens: set[str] = set()
    for other_col in all_columns:
        if other_col != col:
            other_tokens.update(_tokenize_content(other_col))
    distinguishing = col_tokens - other_tokens
    col_words = sorted(distinguishing or col_tokens, key=len, reverse=True)
    val_words = sorted(_tokenize_content(cell_val), key=len, reverse=True)
    for cw in col_words:
        for vw in val_words:
            # Match cw ... vw within up to 5 words without crossing another column's distinguishing word.
            other_dist = [w for w in other_tokens - col_tokens if len(w) >= 3]
            for m in re.finditer(rf"\b{re.escape(cw)}\w*", q_lower):
                window = q_lower[m.end() : m.end() + 45]
                # Stop at punctuation or another column's distinguishing keyword unless preceded by "both".
                split_match = re.search(r"[,;]", window)
                if split_match:
                    window = window[: split_match.start()]
                has_both = bool(re.search(r"\bboth\b", q_lower[max(0, m.start() - 15) : m.start()]))
                if not has_both and other_dist:
                    other_hit = re.search(
                        r"\b(?:" + "|".join(re.escape(ow) for ow in other_dist) + r")\w*\b",
                        window,
                    )
                    if other_hit:
                        window = window[: other_hit.start()]
                if re.search(rf"\b{re.escape(vw)}\w*\b", window):
                    return True
            # Match vw directly modifying cw before it (e.g. "high validation error"), never across conjunctions.
            if re.search(
                rf"\b{re.escape(vw)}\w*(?:\s+(?!and\b|or\b|but\b|while\b|whereas\b)\w+){{0,2}}\s+{re.escape(cw)}\w*\b",
                q_lower,
            ):
                return True
    return False


def _project_property_comparison_table(
    question: str,
    table: TableRecord,
    explicit_table_named: bool = False,
) -> StructuredEvidence | None:
    """Project comparative Property-row tables such as Table 3.5.1 or Table 7.2.1."""
    if not table.columns or not table.rows:
        return None
    first_col = table.columns[0]
    if first_col.lower() != "property":
        return None

    q_lower = question.lower()
    q_tokens = _tokenize_content(question)
    if not q_tokens:
        return None

    value_cols = table.columns[1:]
    col_header_tokens: set[str] = set()
    for col in value_cols:
        col_header_tokens.update(_tokenize_content(col))
    q_non_header_tokens = {
        tok
        for tok in (q_tokens - col_header_tokens)
        if not _TABLE_NUM_TOKEN_RE.match(tok)
    }

    scored_rows: list[tuple[float, dict[str, str]]] = []
    for row in table.rows:
        prop_val = str(row.get(first_col, "")).strip()
        prop_tokens = _tokenize_content(prop_val)
        if not prop_tokens:
            continue
        prop_overlap = len(q_tokens & prop_tokens)
        if prop_overlap < 1:
            continue

        row_value_tokens: set[str] = set()
        for col in value_cols:
            row_value_tokens.update(_tokenize_content(str(row.get(col, ""))))
        cell_overlap = len(q_non_header_tokens & row_value_tokens)

        admitted = prop_overlap >= 2 or (
            prop_overlap == 1
            and (
                len(prop_tokens) <= 2
                or cell_overlap >= 1
                or explicit_table_named
            )
        )
        if admitted:
            score = (
                2.0 * (prop_overlap / max(1, len(prop_tokens)))
                + 0.5 * (cell_overlap / max(1, len(row_value_tokens)))
                + 0.15 * prop_overlap
                + 0.1 * cell_overlap
            )
            scored_rows.append((score, row))

    if not scored_rows:
        return None
    scored_rows.sort(key=lambda pair: pair[0], reverse=True)
    best_score, best_row = scored_rows[0]
    prop_name = str(best_row.get(first_col, "")).strip()
    col_pairs = [(col, str(best_row.get(col, "")).strip()) for col in value_cols]

    # Identify if a specific method column is queried in a yes/no or presupposition question.
    queried_cols = [
        (col, val)
        for col, val in col_pairs
        if any(tok in q_lower for tok in _tokenize_content(col))
    ]

    if _is_yes_no_question(question) and len(queried_cols) == 1:
        q_col, q_val = queried_cols[0]
        if q_val.lower() == "no":
            yes_cols = [col for col, val in col_pairs if val.lower() == "yes"]
            other_no_cols = [
                col.lower()
                for col, val in col_pairs
                if val.lower() == "no" and col != q_col
            ]
            if yes_cols:
                yes_str = ", ".join(yes_cols)
                verified_answer = enforce_writing_style(
                    f"No. According to {table.label} (Section {table.section}, page {table.page}), "
                    f"for '{prop_name}', {q_col} is 'no', whereas only {yes_str} is 'yes'."
                )
                req_groups = [("no",), ("only",), tuple(c.lower() for c in yes_cols)]
            else:
                summary_parts = "; ".join(f"{col}: {val}" for col, val in col_pairs)
                verified_answer = enforce_writing_style(
                    f"No. According to {table.label} (Section {table.section}, page {table.page}), "
                    f"for '{prop_name}', {q_col} is 'no' ({summary_parts})."
                )
                req_groups = [("no",), (q_col.lower(),)]
            prompt_block = (
                f"VERIFIED TABLE LOOKUP ({table.label}, Section {table.section}, page {table.page}):\n"
                f"- Property: {prop_name}\n"
                + "\n".join(f"- {col}: {val}" for col, val in col_pairs)
                + f"\n- Direct Summary: {verified_answer}"
            )
            return StructuredEvidence(
                kind="table",
                prompt_block=prompt_block,
                verified_answer=verified_answer,
                required_any_groups=tuple(req_groups),
                forbidden_terms=tuple(other_no_cols),
                source_item=SourceItem(
                    section=table.section,
                    page=table.page,
                    type="table",
                    label=table.label,
                ),
            )

    # General property-row comparison projection preserving exact cell clauses.
    top_rows = [
        row
        for score, row in scored_rows[:2]
        if score >= 0.70 * best_score
    ]
    lines = []
    req_groups_general: list[tuple[str, ...]] = []
    seen_clauses: set[str] = set()
    for row in top_rows:
        p = row.get(first_col, "")
        details = "; ".join(f"{col} = {row.get(col, '')}" for col in value_cols)
        lines.append(f"{p}: {details}")
        for col in value_cols:
            raw_cell = str(row.get(col, "")).strip()
            for clause in re.split(r"[,;]", raw_cell):
                cleaned_clause = clause.strip().lower()
                if len(cleaned_clause) >= 2 and cleaned_clause not in seen_clauses:
                    seen_clauses.add(cleaned_clause)
                    req_groups_general.append((cleaned_clause,))
    verified_answer = enforce_writing_style(
        f"According to {table.label} (Section {table.section}, page {table.page}), "
        + " ".join(f"{line}." for line in lines)
    )
    prompt_block = (
        f"VERIFIED TABLE LOOKUP ({table.label}, Section {table.section}, page {table.page}):\n"
        + "\n".join(f"- {line}" for line in lines)
        + f"\n- Direct Summary: {verified_answer}"
    )
    return StructuredEvidence(
        kind="table",
        prompt_block=prompt_block,
        verified_answer=verified_answer,
        required_any_groups=tuple(req_groups_general),
        forbidden_terms=(),
        source_item=SourceItem(
            section=table.section,
            page=table.page,
            type="table",
            label=table.label,
        ),
    )


def _project_entity_table(
    question: str,
    table: TableRecord,
    explicit_table_named: bool = False,
) -> StructuredEvidence | None:
    """Project entity-row tables (such as Table A.1.1, Table 5.5.1, Table 6.1.1, Table 8.2.1)."""
    if not table.columns or not table.rows:
        return None
    first_col = table.columns[0]
    if first_col.lower() == "property":
        return None

    q_lower = question.lower()
    q_tokens = _tokenize_content(question)
    if not q_tokens:
        return None

    first_col_vals = [
        str(r.get(first_col, "")).strip().lower()
        for r in table.rows
        if str(r.get(first_col, "")).strip()
    ]
    first_col_is_unique_key = (
        len(first_col_vals) == len(table.rows)
        and len(set(first_col_vals)) == len(table.rows)
    )

    # Pattern 1: Query names multiple specific row entities (e.g., "sigmoid, tanh, and ReLU").
    if first_col_is_unique_key:
        matched_entities: list[dict[str, str]] = []
        for row in table.rows:
            key_val = str(row.get(first_col, "")).strip()
            key_low = key_val.lower()
            key_tokens = _tokenize_content(key_val)
            if key_low and (
                re.search(rf"\b{re.escape(key_low)}\b", q_lower)
                or (len(key_tokens) == 1 and next(iter(key_tokens)) in q_tokens)
            ):
                matched_entities.append(row)

        if len(matched_entities) >= 2:
            # Project columns matching question tokens, or all non-key columns.
            target_cols = [
                col for col in table.columns[1:] if len(q_tokens & _tokenize_content(col)) >= 1
            ] or table.columns[1:]
            row_lines = []
            req_groups: list[tuple[str, ...]] = []
            for row in matched_entities:
                key_val = str(row.get(first_col, "")).strip()
                vals = ", ".join(f"{col}: {row.get(col, '')}" for col in target_cols)
                row_lines.append(f"{key_val} ({vals})")
                req_groups.append(_entity_aliases(key_val))
                for col in target_cols:
                    cell = str(row.get(col, "")).strip()
                    if cell:
                        req_groups.append((cell.lower(),))
            verified_answer = enforce_writing_style(
                f"According to {table.label} (Section {table.section}, page {table.page}), "
                + "; ".join(row_lines)
                + "."
            )
            prompt_block = (
                f"VERIFIED TABLE LOOKUP ({table.label}, Section {table.section}, page {table.page}):\n"
                + "\n".join(f"- {line}" for line in row_lines)
            )
            return StructuredEvidence(
                kind="table",
                prompt_block=prompt_block,
                verified_answer=verified_answer,
                required_any_groups=tuple(req_groups),
                forbidden_terms=(),
                source_item=SourceItem(
                    section=table.section,
                    page=table.page,
                    type="table",
                    label=table.label,
                ),
            )

    # Pattern 2: Relational multi-column condition filter across all columns including column 0.
    filter_matches: list[dict[str, str]] = []
    matched_row_cols: list[tuple[dict[str, str], list[str]]] = []

    interrogative_target_cols: set[str] = set()
    for col in table.columns:
        for ct in _tokenize_content(col):
            if re.search(
                rf"\b(?:what|which)\s+(?:[a-z]+\s+){{0,2}}{re.escape(ct)}\w*\b",
                q_lower,
            ):
                interrogative_target_cols.add(col)
                break

    def _score_condition_rows(allow_boolean: bool) -> list[tuple[tuple[int, int], dict[str, str], list[str]]]:
        candidates: list[tuple[tuple[int, int], dict[str, str], list[str]]] = []
        skip_targets = len(table.columns) - len(interrogative_target_cols) >= 1
        for row in table.rows:
            matched_cols: list[str] = []
            total_score = 0
            for col in table.columns:
                if skip_targets and col in interrogative_target_cols:
                    continue
                col_tokens = _tokenize_content(col)
                col_overlap = len(q_tokens & col_tokens)
                if col_overlap == 0:
                    continue
                cell_raw = str(row.get(col, "")).strip()
                cell_low = cell_raw.lower()
                cell_tokens = _tokenize_content(cell_raw)
                if not cell_tokens:
                    continue
                if not allow_boolean and cell_low in {"yes", "no"}:
                    continue
                val_overlap = len(q_tokens & cell_tokens)
                if val_overlap >= 1:
                    col_score = col_overlap * 2 + val_overlap * 3
                    if _has_col_value_proximity(q_lower, col, cell_raw, table.columns):
                        col_score += 2
                    matched_cols.append(col)
                    total_score += col_score
            if matched_cols:
                candidates.append(((len(matched_cols), total_score), row, matched_cols))
        return candidates

    cond_candidates = _score_condition_rows(allow_boolean=False)
    if not cond_candidates:
        cond_candidates = _score_condition_rows(allow_boolean=True)

    if cond_candidates:
        best_key = max(item[0] for item in cond_candidates)
        top_cond = [item for item in cond_candidates if item[0] == best_key]
        if best_key[0] >= 1 and 0 < len(top_cond) < len(table.rows):
            filter_matches = [item[1] for item in top_cond]
            matched_row_cols = [(item[1], item[2]) for item in top_cond]

    if filter_matches:
        filter_col_set = {col for _, cols in matched_row_cols for col in cols}
        filter_cols = [col for col in table.columns if col in filter_col_set]

        target_cols = [
            col
            for col in table.columns
            if col not in filter_col_set and (q_tokens & _tokenize_content(col))
        ]
        if not target_cols:
            if first_col not in filter_col_set and first_col_is_unique_key:
                target_cols = [first_col]
            else:
                target_cols = [col for col in table.columns if col not in filter_col_set] or [first_col]

        cond_parts: list[str] = []
        for col in filter_cols:
            distinct_vals = list(
                dict.fromkeys(str(r.get(col, "")).strip() for r in filter_matches if str(r.get(col, "")).strip())
            )
            if distinct_vals:
                cond_parts.append(f"{col} = {' or '.join(distinct_vals)}")
        cond_desc = " and ".join(cond_parts)

        if target_cols == [first_col] and len(filter_cols) == 1 and first_col_is_unique_key:
            matched_names = [str(r.get(first_col, "")).strip() for r in filter_matches]
            names_joined = (
                " and ".join(matched_names)
                if len(matched_names) == 2
                else ", ".join(matched_names)
            )
            verified_answer = enforce_writing_style(
                f"According to {table.label} (Section {table.section}, page {table.page}), "
                f"the entries with {cond_desc} are {names_joined}."
            )
            req_groups = tuple(_entity_aliases(name) for name in matched_names)
            matched_names_low = {name.lower() for name in matched_names}
            forbidden = tuple(
                str(r.get(first_col, "")).strip().lower()
                for r in table.rows
                if str(r.get(first_col, "")).strip().lower() not in matched_names_low
                and not any(
                    str(r.get(first_col, "")).strip().lower() in req_val
                    for req_val in matched_names_low
                )
            )
        else:
            row_target_summaries: list[str] = []
            req_groups_list: list[tuple[str, ...]] = []
            matched_target_vals_low: set[str] = set()
            for row in filter_matches:
                parts = []
                for col in target_cols:
                    cell_val = str(row.get(col, "")).strip()
                    if cell_val:
                        parts.append(f"{col} is {cell_val}")
                        req_groups_list.append(_entity_aliases(cell_val))
                        matched_target_vals_low.add(cell_val.lower())
                if parts:
                    row_target_summaries.append("; ".join(parts))
            target_summary = " | ".join(row_target_summaries)
            verified_answer = enforce_writing_style(
                f"According to {table.label} (Section {table.section}, page {table.page}), "
                f"when {cond_desc}, {target_summary}."
            )
            req_groups = tuple(req_groups_list)
            non_matching_vals: list[str] = []
            for row in table.rows:
                if row in filter_matches:
                    continue
                for col in target_cols:
                    other_val = str(row.get(col, "")).strip().lower()
                    if (
                        other_val
                        and other_val not in matched_target_vals_low
                        and not any(other_val in req_val for req_val in matched_target_vals_low)
                        and other_val not in non_matching_vals
                    ):
                        non_matching_vals.append(other_val)
            forbidden = tuple(non_matching_vals)

        prompt_block = (
            f"VERIFIED TABLE FILTER ({table.label}, Section {table.section}, page {table.page}):\n"
            + "\n".join(
                "- " + "; ".join(f"{col} = {row.get(col, '')}" for col in table.columns)
                for row in filter_matches
            )
            + f"\n- Direct Summary: {verified_answer}"
        )
        return StructuredEvidence(
            kind="table",
            prompt_block=prompt_block,
            verified_answer=verified_answer,
            required_any_groups=req_groups,
            forbidden_terms=forbidden,
            source_item=SourceItem(
                section=table.section,
                page=table.page,
                type="table",
                label=table.label,
            ),
        )

    # Fallback multi-column cell-token score branch (for example, Table 6.1.1 "text and embeddings").
    all_header_tokens: set[str] = set()
    for col in table.columns:
        all_header_tokens.update(_tokenize_content(col))
    q_cell_tokens = q_tokens - all_header_tokens
    row_scores: list[tuple[int, dict[str, str]]] = []
    for row in table.rows:
        score = 0
        for col in table.columns:
            cell_tokens = _tokenize_content(str(row.get(col, "")))
            col_tokens = _tokenize_content(col)
            overlap = len((q_cell_tokens or q_tokens) & cell_tokens)
            if overlap >= 1:
                if col_tokens & q_tokens:
                    score += overlap * 2
                else:
                    score += overlap
        if score >= 2 or (explicit_table_named and score >= 1):
            row_scores.append((score, row))

    if row_scores:
        max_score = max(s for s, _ in row_scores)
        top_matches = [r for s, r in row_scores if s == max_score]
        if (
            (max_score >= 2 and 0 < len(top_matches) <= 3 and len(top_matches) < len(table.rows))
            or (explicit_table_named and max_score == 1 and len(top_matches) == 1)
        ):
            row_summaries = [
                "; ".join(f"{col}: {row.get(col, '')}" for col in table.columns)
                for row in top_matches
            ]
            verified_answer = enforce_writing_style(
                f"According to {table.label} (Section {table.section}, page {table.page}), "
                + " | ".join(row_summaries)
                + "."
            )
            req_groups = tuple(
                _entity_aliases(str(r.get(table.columns[min(2, len(table.columns) - 1)], "")))
                if not first_col_is_unique_key
                else _entity_aliases(str(r.get(first_col, "")))
                for r in top_matches
            )
            prompt_block = (
                f"VERIFIED TABLE FILTER ({table.label}, Section {table.section}, page {table.page}):\n"
                + "\n".join(
                    "- " + "; ".join(f"{col} = {row.get(col, '')}" for col in table.columns)
                    for row in top_matches
                )
                + f"\n- Direct Summary: {verified_answer}"
            )
            return StructuredEvidence(
                kind="table",
                prompt_block=prompt_block,
                verified_answer=verified_answer,
                required_any_groups=req_groups,
                forbidden_terms=(),
                source_item=SourceItem(
                    section=table.section,
                    page=table.page,
                    type="table",
                    label=table.label,
                ),
            )

    return None


def extract_structured_table_evidence(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
) -> StructuredEvidence | None:
    """Project matching rows and columns from any retrieved TableRecord."""
    if not retrieved_chunks:
        return None
    q_low = question.lower()
    explicit_table_codes = re.findall(
        r"\btable\s+([a-z]\.\d+(?:\.\d+)*|\d+(?:\.\d+)+)\b",
        q_low,
    )
    explicit_table_labels = {f"table {code}" for code in explicit_table_codes}

    # Never let a secondary table override an explicit Figure question or top-ranked Figure hit.
    if not explicit_table_labels and "table" not in q_low and (
        re.search(r"\b(?:figure|fig\.?)\s+[a-z0-9]\.\d+(?:\.\d+)*\b", q_low)
        or retrieved_chunks[0].chunk.type == "figure"
    ):
        return None

    settings = get_settings()
    tables_map = _load_tables_by_label(str(settings.tables_json_path))
    if not tables_map:
        return None

    if explicit_table_labels:
        candidate_items = [
            item
            for item in retrieved_chunks
            if item.chunk.type == "table" and item.chunk.label.lower() in explicit_table_labels
        ]
    elif (
        "table" not in q_low
        and retrieved_chunks[0].chunk.type == "text"
        and re.match(r"^\s*(?:why|explain)\b", q_low)
    ):
        candidate_items = list(retrieved_chunks[:1])
    else:
        candidate_items = list(retrieved_chunks[:2])

    explicit_named = bool(explicit_table_labels)
    for item in candidate_items:
        chunk = item.chunk
        if chunk.type != "table" or chunk.label not in tables_map:
            continue
        table = tables_map[chunk.label]
        evidence = _project_property_comparison_table(
            question,
            table,
            explicit_table_named=explicit_named,
        )
        if evidence is not None:
            return evidence
        evidence = _project_entity_table(
            question,
            table,
            explicit_table_named=explicit_named,
        )
        if evidence is not None:
            return evidence
    return None


def evaluate_curve_metric_figure_query(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
) -> StructuredEvidence | None:
    """Compare numeric curve metrics stored in a retrieved FigureRecord's structured_elements."""
    settings = get_settings()
    figures_map = _load_figures_by_label(str(settings.figure_descriptions_path))
    if not figures_map:
        return None

    q_low = question.lower()
    explicit_fig_codes = re.findall(
        r"\b(?:figure|fig\.?)\s+([a-z]\.\d+(?:\.\d+)*|\d+(?:\.\d+)+)\b",
        q_low,
    )
    explicit_fig_labels = {f"figure {code}" for code in explicit_fig_codes}

    has_metric_intent = any(
        tok in q_low
        for tok in ("higher", "highest", "lower", "lowest", "compare", "both", "exact", "value", "values", "peak")
    )
    if not has_metric_intent:
        return None

    for item in retrieved_chunks[:2]:
        chunk = item.chunk
        if chunk.type != "figure" or chunk.label not in figures_map:
            continue
        if explicit_fig_labels and chunk.label.lower() not in explicit_fig_labels:
            continue
        fig = figures_map[chunk.label]
        structured = fig.structured_elements or {}
        curves = structured.get("curves")
        if not isinstance(curves, list) or len(curves) < 2:
            continue

        # Discover numeric metric keys shared across curves (for example, 'auc' or 'peak_value').
        metric_key: str | None = None
        for candidate_key in ("auc", "peak_value"):
            key_term = candidate_key.replace("_value", "")
            if key_term not in q_low:
                continue
            if all(isinstance(c, dict) and isinstance(c.get(candidate_key), (int, float)) for c in curves):
                metric_key = candidate_key
                break
        if metric_key is None:
            continue

        named_curves: list[tuple[str, float]] = []
        for entry in curves:
            label = str(entry.get("label") or "").strip()
            val = float(entry[metric_key])
            if not label:
                continue
            if "random" in label.lower() and "random" not in q_low:
                continue
            named_curves.append((label, val))

        if len(named_curves) < 2:
            continue

        named_curves.sort(key=lambda pair: pair[1], reverse=True)
        best_label, best_val = named_curves[0]
        metric_display = metric_key.upper() if metric_key == "auc" else metric_key.replace("_", " ")

        def _fmt_metric(v: float) -> str:
            return f"{v:.2f}" if metric_key == "auc" else f"{v:g}"

        val_summaries = "; ".join(f"{lbl} ({_fmt_metric(val)})" for lbl, val in named_curves)
        verified_answer = enforce_writing_style(
            f"In {fig.label} (Section {fig.section}, page {fig.page}), "
            f"{best_label} achieves the highest {metric_display} at {_fmt_metric(best_val)}. "
            f"The plotted curve values are {val_summaries}."
        )
        prompt_block = (
            f"VERIFIED FIGURE METRIC LOOKUP ({fig.label}, Section {fig.section}, page {fig.page}):\n"
            + "\n".join(f"- {lbl}: {metric_display} = {_fmt_metric(val)}" for lbl, val in named_curves)
            + f"\n- Highest {metric_display}: {best_label} ({_fmt_metric(best_val)})"
            + f"\n- Direct Summary: {verified_answer}"
        )
        req_groups: list[tuple[str, ...]] = []
        for lbl, val in named_curves:
            req_groups.append((_fmt_metric(val),))
            # Extract base classifier/curve name before parenthetical annotations.
            base_name = re.sub(r"\s*\(.*?\)", "", lbl).strip()
            if base_name:
                req_groups.append(_entity_aliases(base_name))
        return StructuredEvidence(
            kind="figure",
            prompt_block=prompt_block,
            verified_answer=verified_answer,
            required_any_groups=tuple(req_groups),
            forbidden_terms=(),
            source_item=SourceItem(
                section=fig.section,
                page=fig.page,
                type="figure",
                label=fig.label,
            ),
        )
    return None


def extract_structured_evidence(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
) -> StructuredEvidence | None:
    """Run decision-tree traversal, curve metric lookup, and table projection over retrieved chunks."""
    tree_ev = evaluate_decision_tree_query(question, retrieved_chunks)
    if tree_ev is not None:
        return tree_ev
    fig_ev = evaluate_curve_metric_figure_query(question, retrieved_chunks)
    if fig_ev is not None:
        return fig_ev
    return extract_structured_table_evidence(question, retrieved_chunks)


def answer_satisfies_evidence(answer: str, evidence: StructuredEvidence) -> bool:
    """Verify that a generated answer preserves verified structured facts without contradiction."""
    low = answer.lower().strip()
    if not low or len(low) < 12:
        return False
    for group in evidence.required_any_groups:
        if not group:
            continue
        matched = False
        for term in group:
            t_low = term.lower()
            if t_low.isalpha() and len(t_low) <= 4:
                if re.search(rf"\b{re.escape(t_low)}\b", low):
                    matched = True
                    break
            elif t_low in low:
                matched = True
                break
        if not matched:
            return False
    for bad in evidence.forbidden_terms:
        if bad and re.search(rf"\b{re.escape(bad.lower())}\b", low):
            return False
    return True
