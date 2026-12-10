"""Grounded answer synthesizer with false-premise checking, math injection, and style enforcement."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from app.contracts import (
    AskResponse,
    MathComputation,
    RetrievedChunk,
    SourceItem,
    SynthesisMetrics,
    SynthesisResult,
    enforce_writing_style,
)
from app.llm import LLMClient
from app.math_engine import detect_and_compute
from app.structured_grounding import (
    StructuredEvidence,
    answer_satisfies_evidence,
    extract_structured_evidence,
)

REFUSAL_ANSWER = "Machine Learning Essentials does not cover this topic."

MIN_DENSE_SCORE_THRESHOLD = 0.42
MIN_BM25_SCORE_THRESHOLD = 2.0

_OUT_OF_SCOPE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bdiffusion\s+models?\b", re.IGNORECASE),
    re.compile(r"\bstable\s+diffusion\b", re.IGNORECASE),
    re.compile(r"\bddpm\b", re.IGNORECASE),
    re.compile(r"\blora\b", re.IGNORECASE),
    re.compile(r"\bqlora\b", re.IGNORECASE),
    re.compile(r"\blow[- ]rank\s+adaptation\b", re.IGNORECASE),
    re.compile(r"\bgraph\s+neural\s+networks?\b", re.IGNORECASE),
    re.compile(r"\bgnns?\b", re.IGNORECASE),
    re.compile(r"\bkubernetes\b", re.IGNORECASE),
    re.compile(r"\bdocker\b", re.IGNORECASE),
    re.compile(r"\bquantum\s+computing\b", re.IGNORECASE),
    re.compile(r"\bqubits?\b", re.IGNORECASE),
    re.compile(r"\bstock\s+ticker\b", re.IGNORECASE),
    re.compile(r"\bstock\s+prices?\b", re.IGNORECASE),
    re.compile(r"\bticker\s+symbol\b", re.IGNORECASE),
    re.compile(r"\bbitcoin\b", re.IGNORECASE),
    re.compile(r"\bcryptocurrenc(?:y|ies)\b", re.IGNORECASE),
    re.compile(r"\bcooking\s+recipes?\b", re.IGNORECASE),
    re.compile(r"\brecipe\s+for\b", re.IGNORECASE),
    re.compile(r"\bweather\s+forecast\b", re.IGNORECASE),
    re.compile(r"\bbert\b", re.IGNORECASE),
    re.compile(r"\bgpt-?\d+\b", re.IGNORECASE),
    re.compile(r"\brlhf\b", re.IGNORECASE),
    re.compile(r"\bgenerative\s+adversarial\b", re.IGNORECASE),
    re.compile(r"\bgans?\b", re.IGNORECASE),
    re.compile(r"\blstm\b", re.IGNORECASE),
    re.compile(r"\bmamba\b", re.IGNORECASE),
    re.compile(r"\bfederated\s+learning\b", re.IGNORECASE),
)

_REFUSAL_PHRASE_PATTERN = re.compile(
    r"\b("
    r"does\s+not\s+cover|"
    r"not\s+covered\s+in|"
    r"not\s+mentioned\s+in|"
    r"not\s+discussed\s+in|"
    r"not\s+addressed\s+in|"
    r"no\s+information\s+(?:about|on|regarding)|"
    r"cannot\s+be\s+answered\s+from|"
    r"outside\s+the\s+scope\s+of|"
    r"not\s+found\s+in\s+the\s+(?:book|excerpts|provided)"
    r")\b",
    re.IGNORECASE,
)

_FILLER_OPENER_PATTERN = re.compile(
    r"(?:^|(?<=[.!?]\s))(?:furthermore|moreover|needless\s+to\s+say|"
    r"it\s+is\s+worth\s+noting\s+that|in\s+essence|by\s+and\s+large),?\s*",
    re.IGNORECASE,
)

_PRONOUN_PHRASE_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bwe\s+can\s+see\s+that\s+", re.IGNORECASE), ""),
    (re.compile(r"\bwe\s+see\s+that\s+", re.IGNORECASE), ""),
    (re.compile(r"\bwe\s+find\s+that\s+", re.IGNORECASE), ""),
    (re.compile(r"\bwe\s+obtain\b", re.IGNORECASE), "the calculation yields"),
    (re.compile(r"\bwe\s+get\b", re.IGNORECASE), "the calculation yields"),
    (re.compile(r"\bwe\s+compute\b", re.IGNORECASE), "the procedure computes"),
    (re.compile(r"\bwe\s+calculate\b", re.IGNORECASE), "the procedure calculates"),
    (re.compile(r"\bwe\s+substitute\b", re.IGNORECASE), "substitution applies"),
    (re.compile(r"\bwe\s+use\b", re.IGNORECASE), "the method uses"),
    (re.compile(r"\bwe\s+have\b", re.IGNORECASE), "the data provide"),
    (re.compile(r"\bwe're\b", re.IGNORECASE), "the method is"),
    (re.compile(r"\bwe've\b", re.IGNORECASE), "the data have"),
    (re.compile(r"\byou\s+can\b", re.IGNORECASE), "the workflow can"),
    (re.compile(r"\byou\s+should\b", re.IGNORECASE), "the workflow should"),
    (re.compile(r"\byou\s+must\b", re.IGNORECASE), "the procedure must"),
    (re.compile(r"\byou\s+need\s+to\b", re.IGNORECASE), "the procedure requires"),
    (re.compile(r"\byou're\b", re.IGNORECASE), "the practitioner is"),
    (re.compile(r"\byou've\b", re.IGNORECASE), "the workflow has"),
    (re.compile(r"\bi\s+cannot\b", re.IGNORECASE), "Machine Learning Essentials does not"),
    (re.compile(r"\bi\s+do\s+not\b", re.IGNORECASE), "Machine Learning Essentials does not"),
    (re.compile(r"\bi'm\b", re.IGNORECASE), "the system is"),
    (re.compile(r"\bi've\b", re.IGNORECASE), "the system has"),
    (re.compile(r"\b(?:our|your|my)\b", re.IGNORECASE), "the"),
    (re.compile(r"\byours\b", re.IGNORECASE), "the corresponding value"),
    (re.compile(r"\bwe\b", re.IGNORECASE), "the method"),
    (re.compile(r"\byou\b", re.IGNORECASE), "the practitioner"),
    (re.compile(r"\bus\b", re.IGNORECASE), "the analysis"),
    (re.compile(r"\bI\b"), "the system"),
)

_SYNTHESIS_SYSTEM_PROMPT = (
    "Answer questions strictly from the provided excerpts of Machine Learning Essentials. "
    "Return ONLY a single valid JSON object with exact keys: "
    '{"answerable": true, "reasoning": "brief factual verification from the excerpts", '
    '"answer": "2 to 4 complete objective sentences stating the exact answer and evidence", '
    '"cited_chunk_indices": [1]}. '
    "Grounding rule: Read every excerpt carefully, including Markdown tables, row summaries, "
    "figure descriptions, formulas, and worked examples. Set answerable to false with an empty "
    "cited_chunk_indices list only when none of the excerpts contain information related to "
    "the question. "
    "Completeness rule: Never reply with a single word or bare number. State exact algorithm "
    "names, table values, figure decision paths, or calculation steps found in the excerpts. "
    "False-premise rule: Check every premise in the question against comparative tables and "
    "text (such as Table 3.5.1 and Table A.1.1). When a question assumes something false, "
    'begin directly with "No." and explain what the textbook states, citing the relevant table '
    "or section. "
    "Deterministic math rule: When a VERIFIED PYTHON COMPUTATION or VERIFIED NUMERIC "
    "COMPARISON block appears, obey those exact numbers and comparisons without changing them, "
    "and include the formula, step-by-step substitution, and final result in the answer. "
    "Citation rule: Include every 1-based excerpt index that supports the answer in "
    "cited_chunk_indices, especially matching tables and figures. "
    "Style rule: Write in strict third-person objective prose. Omit all first-person pronouns "
    "(I, we, our, us, my) and second-person pronouns (you, your). Keep sentences concise at "
    "15 to 20 words with one idea per sentence. Never use em-dashes."
)


def _has_populated_scores(retrieved_chunks: list[RetrievedChunk]) -> bool:
    """Check whether retrieval chunks carry populated similarity or rank metadata."""
    return any(
        item.dense_score > 0.0
        or item.bm25_score > 0.0
        or item.rrf_score > 0.0
        or item.dense_rank is not None
        or item.bm25_rank is not None
        for item in retrieved_chunks
    )


def _is_low_relevance_retrieval(retrieved_chunks: list[RetrievedChunk]) -> bool:
    """Return True when populated dense and BM25, meaning lexical, scores fall below floors."""
    if not _has_populated_scores(retrieved_chunks):
        return False
    max_dense = max(item.dense_score for item in retrieved_chunks)
    max_bm25 = max(item.bm25_score for item in retrieved_chunks)
    return max_dense < MIN_DENSE_SCORE_THRESHOLD and max_bm25 < MIN_BM25_SCORE_THRESHOLD


def _is_out_of_scope_question(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
) -> bool:
    """Return True when the question targets an out-of-book topic absent from retrieved chunks."""
    combined_chunks = "\n".join(item.chunk.text for item in retrieved_chunks)
    for pattern in _OUT_OF_SCOPE_PATTERNS:
        if pattern.search(question) and not pattern.search(combined_chunks):
            return True
    return False


def _looks_like_refusal(answer: str) -> bool:
    """Detect refusal phrasing indicating the textbook does not cover the topic."""
    return bool(_REFUSAL_PHRASE_PATTERN.search(answer))


_NON_SENTENCE_ABBREVS = frozenset({"eq", "fig", "sec", "p", "pp", "vs", "e.g", "i.e"})


def _capitalize_sentences(text: str) -> str:
    """Capitalize the first character and words after genuine sentence endings."""
    if not text:
        return ""
    result = text[0].upper() + text[1:]

    def _cap_match(match: re.Match[str]) -> str:
        prefix = match.group(1)
        punct = match.group(2)
        spaces = match.group(3)
        letter = match.group(4)
        if punct == "." and (
            prefix[-1:].isdigit() or prefix.lower() in _NON_SENTENCE_ABBREVS
        ):
            return match.group(0)
        return f"{prefix}{punct}{spaces}{letter.upper()}"

    return re.sub(r"([A-Za-z0-9.]+)([.!?])(\s+)([a-z])", _cap_match, result)


def _enforce_objective_third_person(text: str) -> str:
    """Enforce strict third-person objective prose without em-dashes or personal pronouns."""
    cleaned = enforce_writing_style(text)
    if not cleaned:
        return ""
    cleaned = _FILLER_OPENER_PATTERN.sub("", cleaned)
    for pattern, replacement in _PRONOUN_PHRASE_REPLACEMENTS:
        cleaned = pattern.sub(replacement, cleaned)
    cleaned = re.sub(r"\bthe\s+the\b", "the", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    cleaned = _capitalize_sentences(cleaned)
    return enforce_writing_style(cleaned)


def _extract_numeric_comparisons(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
) -> list[str]:
    """Compare numeric values in the question against explicit 'above X' figure thresholds."""
    comparisons: list[str] = []
    seen: set[str] = set()
    threshold_pattern = re.compile(
        r"\b([A-Za-z][A-Za-z ]{2,25}?)\s+(above|greater than|exceeds|over|below|less than)\s+"
        r"(\d+(?:\.\d+)?)(k)?\b",
        re.IGNORECASE,
    )
    q_lower = question.lower()
    for item in retrieved_chunks:
        if item.chunk.type != "figure":
            continue
        for match in threshold_pattern.finditer(item.chunk.text):
            metric = re.sub(r"\s+", " ", match.group(1)).strip().lower()
            # Keep the last 1-2 meaningful words of the metric phrase (e.g. "debt ratio", "income").
            metric_words = [w for w in metric.split() if w not in {"node", "condition", "from", "labeled", "tests", "the", "threshold"}]
            if not metric_words:
                continue
            key_metric = " ".join(metric_words[-2:]) if len(metric_words) >= 2 else metric_words[-1]
            comparator = match.group(2).lower()
            thresh_val = float(match.group(3)) * (1000.0 if match.group(4) else 1.0)
            thresh_label = f"{match.group(3)}{match.group(4) or ''}"

            # Check if the question explicitly affirms the threshold (e.g. "income above 40k")
            if re.search(rf"\b{re.escape(key_metric)}\s+(?:is\s+)?{re.escape(comparator)}\s+{re.escape(thresh_label)}\b", q_lower):
                line = f"{key_metric} {comparator} {thresh_label} is explicitly stated as True (yes)."
                if line not in seen:
                    seen.add(line)
                    comparisons.append(line)
                continue

            # Otherwise look for a numeric value assigned to the metric in the question.
            val_match = re.search(
                rf"\b{re.escape(key_metric)}\s*(?:is|=|of|:)?\s*(\d+(?:\.\d+)?)(k)?\b",
                q_lower,
            )
            if val_match:
                q_val = float(val_match.group(1)) * (1000.0 if val_match.group(2) else 1.0)
                q_label = f"{val_match.group(1)}{val_match.group(2) or ''}"
                if comparator in {"above", "greater than", "exceeds", "over"}:
                    holds = q_val > thresh_val
                    op = ">"
                else:
                    holds = q_val < thresh_val
                    op = "<"
                branch = "yes" if holds else "no"
                line = (
                    f"{key_metric} = {q_label}; Python check {q_val:g} {op} {thresh_val:g} "
                    f"is {holds} ({key_metric} {comparator} {thresh_label} -> {branch})."
                )
                if line not in seen:
                    seen.add(line)
                    comparisons.append(line)
    return comparisons


_LOCAL_PLAIN_SYSTEM_PROMPT = (
    "Answer questions strictly from the provided excerpts of Machine Learning Essentials. "
    "Write 2 to 3 concise sentences in third-person objective prose using only facts in the excerpts. "
    "Never use first-person pronouns (I, we, our), second-person pronouns (you, your), or em-dashes. "
    "If a VERIFIED block is supplied, follow its exact facts, numbers, and outcome without changes. "
    "If the excerpts do not contain the answer, output exactly: UNANSWERABLE. "
    "End with a final line in the format CITED: 1 (listing comma-separated 1-based excerpt numbers used)."
)


def _compact_chunk_text_for_local(text: str, chunk_type: str) -> str:
    """Remove duplicate Markdown pipe tables when structured Row lines are already present."""
    if chunk_type == "table" and "\nRow " in text:
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("|")]
        return "\n".join(ln for ln in lines if ln.strip())
    return text


def _build_user_prompt(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
    math_result: MathComputation,
    structured_evidence: StructuredEvidence | None = None,
    compact_tables: bool = False,
) -> str:
    """Build the grounded user prompt with numbered excerpts and verified Python traces."""
    excerpt_blocks: list[str] = []
    for idx, item in enumerate(retrieved_chunks, start=1):
        chunk = item.chunk
        label_part = f" | Label: {chunk.label}" if chunk.label else ""
        header = (
            f"[{idx}] Section: {chunk.section} | Page: {chunk.page} | "
            f"Type: {chunk.type}{label_part}"
        )
        body = (
            _compact_chunk_text_for_local(chunk.text, chunk.type)
            if compact_tables
            else chunk.text
        )
        excerpt_blocks.append(f"{header}\n{body}")

    sections = [
        f"Question:\n{question}",
        "Retrieved Excerpts from Machine Learning Essentials:\n\n"
        + "\n\n".join(excerpt_blocks),
    ]

    if structured_evidence is not None:
        sections.append(structured_evidence.prompt_block)
    else:
        comparisons = _extract_numeric_comparisons(question, retrieved_chunks)
        if comparisons:
            comp_lines = "\n".join(f"- {c}" for c in comparisons)
            sections.append(
                "VERIFIED PYTHON NUMERIC COMPARISONS (FOLLOW THESE EXACT BRANCH OUTCOMES):\n"
                + comp_lines
            )

    if math_result.is_calculation:
        label_note = f", {math_result.source_label}" if math_result.source_label else ""
        steps_block = "\n".join(f"- {step}" for step in math_result.steps)
        math_block = (
            "VERIFIED PYTHON COMPUTATION (DO NOT ALTER ANY COMPUTED NUMBER):\n"
            f"Formula Name: {math_result.formula_name}\n"
            f"Formula: {math_result.formula_display}\n"
            f"Source: {math_result.source_section}, page {math_result.source_page} "
            f"({math_result.source_type}{label_note})\n"
            f"Steps:\n{steps_block}\n"
            f"Exact Verified Result: {math_result.formatted_result}"
        )
        sections.append(math_block)

    return "\n\n".join(sections)


def _parse_synthesis_payload(raw_text: str) -> tuple[bool, str, list[int]]:
    """Parse strict JSON synthesis output with resilient fallbacks for small local models."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    parsed: dict[str, Any] | None = None
    try:
        candidate = json.loads(cleaned)
        if isinstance(candidate, dict):
            parsed = candidate
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                candidate = json.loads(cleaned[start : end + 1])
                if isinstance(candidate, dict):
                    parsed = candidate
            except json.JSONDecodeError:
                parsed = None

    if parsed is not None:
        answerable = bool(parsed.get("answerable", True))
        raw_val = parsed.get("answer")
        if isinstance(raw_val, dict):
            answer = str(raw_val.get("answer") or "").strip()
        else:
            answer = str(raw_val or "").strip()
        raw_indices = parsed.get("cited_chunk_indices") or []
        indices: list[int] = []
        if isinstance(raw_indices, list):
            for entry in raw_indices:
                if isinstance(entry, int) and not isinstance(entry, bool):
                    indices.append(entry)
                elif isinstance(entry, str) and entry.strip().isdigit():
                    indices.append(int(entry.strip()))
        return answerable, answer, indices

    # Regex fallback when JSON contains minor escaping defects.
    ans_bool_match = re.search(
        r'"answerable"\s*:\s*(true|false)',
        cleaned,
        re.IGNORECASE,
    )
    answer_match = re.search(
        r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"',
        cleaned,
        re.DOTALL,
    )
    if ans_bool_match or answer_match:
        answerable = (
            ans_bool_match.group(1).lower() == "true" if ans_bool_match else True
        )
        answer = (
            answer_match.group(1).replace('\\"', '"').replace("\\n", "\n").strip()
            if answer_match
            else ""
        )
        idx_match = re.search(r'"cited_chunk_indices"\s*:\s*\[([^\]]*)\]', cleaned)
        indices = (
            [int(tok) for tok in re.findall(r"\d+", idx_match.group(1))]
            if idx_match
            else []
        )
        return answerable, answer, indices

    # Plain-text fallback parsing UNANSWERABLE and optional trailing CITED: 1, 2 line.
    if re.match(r"^\s*UNANSWERABLE\b", cleaned, re.IGNORECASE):
        return False, "", []
    cited_indices: list[int] = []
    cited_match = re.search(r"(?:^|\n)\s*CITED\s*:\s*([^\n]+)\s*$", cleaned, re.IGNORECASE)
    if cited_match:
        cited_indices = [int(tok) for tok in re.findall(r"\d+", cited_match.group(1))]
        cleaned = cleaned[: cited_match.start()].strip()
    is_refusal = _looks_like_refusal(cleaned)
    return (not is_refusal), cleaned, cited_indices


def _answer_preserves_math(answer: str, math_result: MathComputation) -> bool:
    """Verify that the synthesized answer retains exact Python results and calculation steps."""
    if not answer.strip():
        return False

    # Require substantive numeric working and prevent prompt-boilerplate leaks.
    if len(answer.strip()) < 35 or not any(sym in answer for sym in ("=", "+", "-", "*", "/")):
        return False
    if "verified python" in answer.lower() or "python computation" in answer.lower():
        return False
    if "predicted_thousands" in math_result.parameters:
        thousands_str = f"{math_result.parameters['predicted_thousands']:g}"
        if thousands_str not in answer:
            return False

    normalized = answer.replace(" ", "")
    formatted = math_result.formatted_result

    # Check exact dollar figures when present (for example, $179,500).
    dollar_tokens = re.findall(r"\$[\d,]+(?:\.\d+)?", formatted)
    if dollar_tokens:
        for token in dollar_tokens:
            plain_digits = token.lstrip("$")
            if token not in normalized and plain_digits not in normalized:
                return False
        return True

    # Check bracketed vector outputs (for example, softmax class probabilities).
    if formatted.startswith("[") and formatted.endswith("]"):
        items = [seg.strip() for seg in formatted[1:-1].split(",") if seg.strip()]
        if items:
            for seg in items:
                seg_nums = re.findall(r"-?\d+(?:\.\d+)?%?", seg)
                if seg_nums and not any(num in answer for num in seg_nums):
                    return False
            return True

    # Check labeled multi-value outputs (for example, precision and recall or entropy and Gini).
    segments = [seg.strip() for seg in formatted.split(";") if seg.strip()]
    if len(segments) > 1:
        for seg in segments:
            seg_nums = re.findall(r"-?\d+(?:\.\d+)?%?", seg)
            if seg_nums and not any(num in answer for num in seg_nums):
                return False
        return True

    # Check single scalar or probability/percentage output.
    tokens = re.findall(r"-?\d+(?:\.\d+)?%?", formatted)
    if tokens:
        return any(tok in answer for tok in tokens)

    if math_result.numeric_result is not None:
        rounded = f"{math_result.numeric_result:.2f}".rstrip("0").rstrip(".")
        return rounded in answer
    return True


def _compose_deterministic_math_answer(math_result: MathComputation) -> str:
    """Compose a verified third-person step-by-step answer directly from MathComputation."""
    label_note = f" ({math_result.source_label})" if math_result.source_label else ""
    source_ref = (
        f"Section {math_result.source_section}, page {math_result.source_page}{label_note}"
        if math_result.source_page is not None
        else math_result.source_section
    )
    sentences = [
        f"The {math_result.formula_name} in {source_ref} yields {math_result.formatted_result}."
    ]
    for step in math_result.steps:
        cleaned_step = step.strip().rstrip(".")
        if cleaned_step:
            sentences.append(f"{cleaned_step}.")
    return _enforce_objective_third_person(" ".join(sentences))


def _collect_sources(
    retrieved_chunks: list[RetrievedChunk],
    cited_indices: list[int],
    math_result: MathComputation,
    structured_evidence: StructuredEvidence | None = None,
    question: str = "",
    answer: str = "",
) -> list[SourceItem]:
    """Assemble deduplicated SourceItem citations grounded in retrieved chunks."""
    ordered: list[SourceItem] = []
    seen: set[tuple[str, int, str, str]] = set()

    def _add(item: SourceItem) -> None:
        key = (item.section, item.page, item.type, item.label)
        if key not in seen:
            seen.add(key)
            ordered.append(item)

    if math_result.is_calculation and math_result.source_page is not None:
        matched_chunk = next(
            (
                item.chunk
                for item in retrieved_chunks
                if item.chunk.page == math_result.source_page
                and item.chunk.section == math_result.source_section
                and item.chunk.type == math_result.source_type
                and item.chunk.label == math_result.source_label
            ),
            None,
        )
        if matched_chunk is not None:
            _add(matched_chunk.to_source_item())
        elif math_result.source_section:
            _add(
                SourceItem(
                    section=math_result.source_section,
                    page=math_result.source_page,
                    type=math_result.source_type,
                    label=math_result.source_label,
                )
            )

    if structured_evidence is not None:
        _add(structured_evidence.source_item)

    # Match explicit Table/Figure labels referenced in the question or answer.
    combined_ref_text = f"{question}\n{answer}".lower()
    for item in retrieved_chunks:
        if item.chunk.label and item.chunk.label.lower() in combined_ref_text:
            _add(item.chunk.to_source_item())

    for idx in cited_indices:
        if 1 <= idx <= len(retrieved_chunks):
            cand = retrieved_chunks[idx - 1].chunk
            # Skip unworked exercise prompt chunks when a worked formula chunk already answered math.
            if math_result.is_calculation and "Exercises" in cand.section and ordered:
                continue
            _add(cand.to_source_item())

    if not ordered and retrieved_chunks:
        _add(retrieved_chunks[0].chunk.to_source_item())

    return ordered


class GroundedSynthesizer:
    """Synthesize strictly grounded textbook answers with deterministic math verification."""

    def __init__(self, llm_client: LLMClient) -> None:
        self._llm_client = llm_client

    def synthesize(
        self,
        question: str,
        retrieved_chunks: list[RetrievedChunk],
        retrieval_ms: float = 0.0,
    ) -> SynthesisResult:
        """Generate a verified AskResponse and telemetry from retrieved textbook chunks."""
        start = time.perf_counter()

        if (
            not retrieved_chunks
            or _is_low_relevance_retrieval(retrieved_chunks)
            or _is_out_of_scope_question(question, retrieved_chunks)
        ):
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return SynthesisResult(
                response=AskResponse(answer=REFUSAL_ANSWER, sources=[]),
                metrics=SynthesisMetrics(
                    provider=self._llm_client.provider_name,
                    model=self._llm_client.model_name,
                    latency_ms=round(retrieval_ms + elapsed_ms, 2),
                    retrieval_ms=round(retrieval_ms, 2),
                    llm_ms=0.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                    estimated_cost_usd=0.0,
                    used_math_engine=False,
                ),
                math_detail=None,
            )

        math_result = detect_and_compute(
            question=question,
            retrieved_chunks=retrieved_chunks,
            llm_client=self._llm_client,
        )
        structured_evidence = (
            None
            if math_result.is_calculation
            else extract_structured_evidence(question, retrieved_chunks)
        )

        is_local = self._llm_client.provider_name == "local_hf"
        prompt_chunks = list(retrieved_chunks)
        max_tokens = 420
        system_prompt = _SYNTHESIS_SYSTEM_PROMPT

        if is_local:
            system_prompt = _LOCAL_PLAIN_SYSTEM_PROMPT
            max_tokens = 140
            prompt_chunks = list(retrieved_chunks[:2])
            for target_src in (
                (math_result.source_page, math_result.source_section)
                if math_result.is_calculation and math_result.source_page is not None
                else None,
                (structured_evidence.source_item.page, structured_evidence.source_item.section)
                if structured_evidence is not None
                else None,
            ):
                if target_src is None:
                    continue
                if not any(
                    item.chunk.page == target_src[0] and item.chunk.section == target_src[1]
                    for item in prompt_chunks
                ):
                    for extra in retrieved_chunks[2:]:
                        if (
                            extra.chunk.page == target_src[0]
                            and extra.chunk.section == target_src[1]
                        ):
                            prompt_chunks.append(extra)
                            break

        user_prompt = _build_user_prompt(
            question=question,
            retrieved_chunks=prompt_chunks,
            math_result=math_result,
            structured_evidence=structured_evidence,
            compact_tables=is_local,
        )
        generation = self._llm_client.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
            temperature=0.0,
        )

        answerable, raw_answer, cited_indices = _parse_synthesis_payload(generation.text)

        if math_result.is_calculation:
            if (
                not answerable
                or not raw_answer.strip()
                or _looks_like_refusal(raw_answer)
                or not _answer_preserves_math(raw_answer, math_result)
            ):
                final_answer = _compose_deterministic_math_answer(math_result)
            else:
                final_answer = _enforce_objective_third_person(raw_answer)
            sources = _collect_sources(
                prompt_chunks,
                cited_indices,
                math_result,
                structured_evidence=None,
                question=question,
                answer=final_answer,
            )
        elif structured_evidence is not None and (
            not answerable
            or not raw_answer.strip()
            or _looks_like_refusal(raw_answer)
            or not answer_satisfies_evidence(raw_answer, structured_evidence)
        ):
            final_answer = _enforce_objective_third_person(structured_evidence.verified_answer)
            sources = _collect_sources(
                prompt_chunks,
                cited_indices,
                math_result,
                structured_evidence=structured_evidence,
                question=question,
                answer=final_answer,
            )
        elif not answerable or not raw_answer.strip() or _looks_like_refusal(raw_answer):
            final_answer = REFUSAL_ANSWER
            sources = []
        else:
            final_answer = _enforce_objective_third_person(raw_answer)
            sources = _collect_sources(
                prompt_chunks,
                cited_indices,
                math_result,
                structured_evidence=structured_evidence,
                question=question,
                answer=final_answer,
            )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        metrics = SynthesisMetrics(
            provider=generation.provider,
            model=generation.model,
            latency_ms=round(retrieval_ms + elapsed_ms, 2),
            retrieval_ms=round(retrieval_ms, 2),
            llm_ms=round(generation.latency_ms, 2),
            prompt_tokens=generation.prompt_tokens,
            completion_tokens=generation.completion_tokens,
            estimated_cost_usd=generation.estimated_cost_usd,
            used_math_engine=math_result.is_calculation,
        )
        return SynthesisResult(
            response=AskResponse(answer=final_answer, sources=sources),
            metrics=metrics,
            math_detail=math_result if math_result.is_calculation else None,
        )
