"""End-to-end integration tests verifying built data artifacts, retrieval, math, and contracts."""

from __future__ import annotations

import json
from pathlib import Path

from app.config import get_settings
from app.contracts import EXPECTED_FIGURE_LABELS, EXPECTED_TABLE_LABELS, SourceItem
from app.math_engine import detect_and_compute
from app.retriever import HybridRetriever
from app.structured_grounding import extract_structured_evidence


def test_persisted_data_artifacts_counts_and_style() -> None:
    """Verify 48 pages, 15 tables, 18 figures, and zero em-dashes in saved artifacts."""
    settings = get_settings()
    pages = json.loads(settings.extracted_pages_path.read_text(encoding="utf-8"))
    tables = json.loads(settings.tables_json_path.read_text(encoding="utf-8"))
    figures = json.loads(settings.figure_descriptions_path.read_text(encoding="utf-8"))
    chunks = json.loads(settings.chunks_json_path.read_text(encoding="utf-8"))

    assert len(pages) == 48
    assert [p["page"] for p in pages] == list(range(1, 49))
    assert [t["label"] for t in tables] == list(EXPECTED_TABLE_LABELS)
    assert [f["label"] for f in figures] == list(EXPECTED_FIGURE_LABELS)
    assert len(chunks) >= 200

    for artifact_path in (
        settings.extracted_pages_path,
        settings.tables_json_path,
        settings.figure_descriptions_path,
        settings.chunks_json_path,
    ):
        raw = artifact_path.read_text(encoding="utf-8")
        assert "\u2014" not in raw, f"Em-dash found in {artifact_path.name}"


def test_persisted_hybrid_index_core_four_retrieval_and_math() -> None:
    """Verify persisted FAISS and BM25 index retrieves all four core verification targets."""
    settings = get_settings()
    retriever = HybridRetriever(
        embedding_model=settings.embedding_model,
        rrf_k=settings.rrf_k,
    )
    retriever.load(settings.index_dir)
    assert retriever.is_ready
    assert len(retriever.chunks) >= 200

    # 1. Slow-to-scale algorithms -> Table A.1.1, page 47
    r1 = retriever.search("Which algorithms are slow to scale to big data?", top_k=6)
    assert any(
        item.chunk.label == "Table A.1.1"
        and item.chunk.page == 47
        and item.chunk.section == "A.1 Algorithm Selection Guide"
        and item.chunk.type == "table"
        for item in r1[:3]
    )

    # 2. Loan tree -> Figure 7.1.1, page 33
    r2 = retriever.search("Loan tree: income above 40k, debt ratio 0.5. Approve?", top_k=6)
    assert any(
        item.chunk.label == "Figure 7.1.1"
        and item.chunk.page == 33
        and item.chunk.section == "7.1 Decision Trees"
        and item.chunk.type == "figure"
        for item in r2[:2]
    )

    # 3. House-price model -> page 16 + deterministic AST calculation = $179,500
    q3 = "House-price model: 70 m^2, 5 years old. Price?"
    r3 = retriever.search(q3, top_k=6)
    assert any(
        item.chunk.page == 16 and item.chunk.section == "3.2 Fitting by Least Squares"
        for item in r3[:3]
    )
    math_res = detect_and_compute(q3, r3)
    assert math_res.is_calculation is True
    assert abs((math_res.numeric_result or 0.0) - 179500.0) < 1e-6
    assert abs(math_res.parameters["predicted_thousands"] - 179.5) < 1e-6
    assert "$179,500" in math_res.formatted_result
    assert math_res.source_page == 16

    # 4. Ridge regression setting weights to zero -> Table 3.5.1, page 18
    r4 = retriever.search("Does ridge regression set weights to exactly zero?", top_k=6)
    assert any(
        item.chunk.label == "Table 3.5.1"
        and item.chunk.page == 18
        and item.chunk.section == "3.5 Regularisation"
        and item.chunk.type == "table"
        for item in r4[:3]
    )

    # Validate every retrieved chunk converts cleanly to SourceItem
    for group in (r1, r2, r3, r4):
        for item in group:
            src = item.chunk.to_source_item()
            assert isinstance(src, SourceItem)
            assert 1 <= src.page <= 48

    # Verify general structured table and decision-tree evidence extraction
    ev1 = extract_structured_evidence("Which algorithms are slow to scale to big data?", r1)
    assert ev1 is not None
    assert "k-nearest neighbours" in ev1.verified_answer.lower()
    assert "kernel svm" in ev1.verified_answer.lower()
    assert ev1.source_item.label == "Table A.1.1" and ev1.source_item.page == 47

    ev2 = extract_structured_evidence("Loan tree: income above 40k, debt ratio 0.5. Approve?", r2)
    assert ev2 is not None
    assert ev2.verified_answer.lower().startswith("no, reject.")
    assert ev2.source_item.label == "Figure 7.1.1" and ev2.source_item.page == 33

    ev2_alt = extract_structured_evidence(
        "In Figure 7.1.1, what is the decision if income is not above 40k and the applicant has a guarantor?",
        r2,
    )
    assert ev2_alt is not None
    assert "approve" in ev2_alt.verified_answer.lower()

    ev4 = extract_structured_evidence("Does ridge regression set weights to exactly zero?", r4)
    assert ev4 is not None
    assert ev4.verified_answer.startswith("No.")
    assert "lasso" in ev4.verified_answer.lower()
    assert ev4.source_item.label == "Table 3.5.1" and ev4.source_item.page == 18

    # Regression check: explicit Figure query is never overridden by a secondary table
    r_f4 = retriever.search(
        "How many inputs, hidden layers, hidden units per layer, and outputs are drawn in Figure 8.1.1?",
        top_k=6,
    )
    assert r_f4[0].chunk.label == "Figure 8.1.1"
    assert extract_structured_evidence(
        "How many inputs, hidden layers, hidden units per layer, and outputs are drawn in Figure 8.1.1?",
        r_f4,
    ) is None
