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
    """Tokenize text into normalized lowercase words excluding common stopwords."""
    cleaned = re.sub(r"[^a-z0-9\.\-]+", " ", text.lower())
    tokens: set[str] = set()
    for tok in cleaned.split():
        tok = tok.strip(".-")
        if len(tok) >= 2 and tok not in _STOPWORDS:
            tokens.add(tok)
            if tok.endswith("s") and len(tok) > 3:
                tokens.add(tok[:-1])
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

    for item in retrieved_chunks:
        chunk = item.chunk
        if chunk.type != "figure" or chunk.label not in figures_map:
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
    """Return True when the question opens with an auxiliary yes/no verb."""
    return bool(re.match(r"^\s*(?:does|do|is|are|can|will|should)\b", question, re.IGNORECASE))


def _project_property_comparison_table(
    question: str,
    table: TableRecord,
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

    scored_rows: list[tuple[float, dict[str, str]]] = []
    for row in table.rows:
        prop_val = str(row.get(first_col, "")).strip()
        prop_tokens = _tokenize_content(prop_val)
        if not prop_tokens:
            continue
        overlap = len(q_tokens & prop_tokens)
        score = overlap / max(1, len(prop_tokens))
        if overlap >= 2 or (overlap == 1 and len(prop_tokens) == 1):
            scored_rows.append((score + 0.1 * overlap, row))

    if not scored_rows:
        return None
    scored_rows.sort(key=lambda pair: pair[0], reverse=True)
    best_row = scored_rows[0][1]
    prop_name = str(best_row.get(first_col, "")).strip()
    value_cols = table.columns[1:]
    col_pairs = [(col, str(best_row.get(col, "")).strip()) for col in value_cols]

    # Identify if a specific method column is queried in a yes/no question.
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

    # General property-row comparison projection.
    top_rows = [row for _, row in scored_rows[:2]]
    lines = []
    for row in top_rows:
        p = row.get(first_col, "")
        details = "; ".join(f"{col} = {row.get(col, '')}" for col in value_cols)
        lines.append(f"{p}: {details}")
    verified_answer = enforce_writing_style(
        f"According to {table.label} (Section {table.section}, page {table.page}), "
        + " ".join(f"{line}." for line in lines)
    )
    prompt_block = (
        f"VERIFIED TABLE LOOKUP ({table.label}, Section {table.section}, page {table.page}):\n"
        + "\n".join(f"- {line}" for line in lines)
    )
    return StructuredEvidence(
        kind="table",
        prompt_block=prompt_block,
        verified_answer=verified_answer,
        required_any_groups=(),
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

    # Pattern 1: Query names multiple specific row entities (e.g., "sigmoid, tanh, and ReLU").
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

    # Pattern 2: Column-value filter query (for example, "Scales to big data" == "slow",
    # "training error is low and validation error is high", or "typical use" contains "text" & "embeddings").
    filter_matches: list[dict[str, str]] = []
    matched_col_desc = ""

    # Check exact single-column header + cell-value match first (e.g. Table A.1.1 slow to scale).
    best_col_filter: tuple[int, str, str, list[dict[str, str]]] | None = None
    for col in table.columns[1:]:
        col_tokens = _tokenize_content(col)
        col_overlap = len(q_tokens & col_tokens)
        if col_overlap == 0:
            continue
        distinct_vals = {str(r.get(col, "")).strip() for r in table.rows if str(r.get(col, "")).strip()}
        for val in distinct_vals:
            val_low = val.lower()
            val_tokens = _tokenize_content(val)
            if not val_tokens or val_low in {"yes", "no"}:
                continue
            val_overlap = len(q_tokens & val_tokens)
            if val_overlap >= 1:
                matching = [r for r in table.rows if str(r.get(col, "")).strip().lower() == val_low]
                if 0 < len(matching) < len(table.rows):
                    score = col_overlap * 2 + val_overlap * 3
                    if best_col_filter is None or score > best_col_filter[0]:
                        best_col_filter = (score, col, val, matching)

    if best_col_filter is not None:
        _, col_name, cell_val, filter_matches = best_col_filter
        matched_col_desc = f"{col_name} = {cell_val}"
    else:
        # Check multi-column cell condition filter (for example, Table 5.5.1 or Table 6.1.1).
        row_scores: list[tuple[int, dict[str, str]]] = []
        for row in table.rows:
            score = 0
            for col in table.columns:
                cell_tokens = _tokenize_content(str(row.get(col, "")))
                col_tokens = _tokenize_content(col)
                overlap = len(q_tokens & cell_tokens)
                if overlap >= 1:
                    if col_tokens & q_tokens:
                        score += overlap * 2
                    else:
                        score += overlap
            if score >= 2:
                row_scores.append((score, row))
        if row_scores:
            max_score = max(s for s, _ in row_scores)
            top_matches = [r for s, r in row_scores if s == max_score]
            if 0 < len(top_matches) <= 3 and len(top_matches) < len(table.rows):
                filter_matches = top_matches

    if filter_matches:
        matched_names = [str(r.get(first_col, "")).strip() for r in filter_matches]
        non_matched_names = [
            str(r.get(first_col, "")).strip().lower()
            for r in table.rows
            if str(r.get(first_col, "")).strip() not in matched_names
        ]
        if matched_col_desc:
            names_joined = " and ".join(matched_names) if len(matched_names) == 2 else ", ".join(matched_names)
            verified_answer = enforce_writing_style(
                f"According to {table.label} (Section {table.section}, page {table.page}), "
                f"the entries with {matched_col_desc} are {names_joined}."
            )
            req_groups = tuple(_entity_aliases(name) for name in matched_names)
            forbidden = tuple(non_matched_names)
        else:
            row_summaries = [
                "; ".join(f"{col}: {row.get(col, '')}" for col in table.columns)
                for row in filter_matches
            ]
            verified_answer = enforce_writing_style(
                f"According to {table.label} (Section {table.section}, page {table.page}), "
                + " | ".join(row_summaries)
                + "."
            )
            req_groups = tuple(
                _entity_aliases(str(r.get(table.columns[min(2, len(table.columns) - 1)], "")))
                if first_col.lower().startswith("training")
                else _entity_aliases(str(r.get(first_col, "")))
                for r in filter_matches
            )
            forbidden = ()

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

    return None


def extract_structured_table_evidence(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
) -> StructuredEvidence | None:
    """Project matching rows and columns from any retrieved TableRecord."""
    if not retrieved_chunks:
        return None
    q_low = question.lower()
    # Never let a secondary table override an explicit Figure question or top-ranked Figure hit.
    if "table" not in q_low and (
        re.search(r"\bfigure\s+[1-9a]\.\d+\.\d+\b", q_low)
        or retrieved_chunks[0].chunk.type == "figure"
    ):
        return None
    settings = get_settings()
    tables_map = _load_tables_by_label(str(settings.tables_json_path))
    if not tables_map:
        return None

    for item in retrieved_chunks[:2]:
        chunk = item.chunk
        if chunk.type != "table" or chunk.label not in tables_map:
            continue
        table = tables_map[chunk.label]
        evidence = _project_property_comparison_table(question, table)
        if evidence is not None:
            return evidence
        evidence = _project_entity_table(question, table)
        if evidence is not None:
            return evidence
    return None


def extract_structured_evidence(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
) -> StructuredEvidence | None:
    """Run decision-tree traversal and relational table projection over retrieved chunks."""
    tree_ev = evaluate_decision_tree_query(question, retrieved_chunks)
    if tree_ev is not None:
        return tree_ev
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
