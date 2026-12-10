"""Regression tests for generalizable retrieval, table grounding, math, and refusal fixes."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest

from app.config import get_settings
from app.contracts import ChunkRecord, RetrievedChunk
from app.llm import LLMGeneration
from app.math_engine import detect_and_compute
from app.retriever import EXERCISE_SECTION_PENALTY, HybridRetriever
from app.structured_grounding import (
    _tokenize_content,
    answer_satisfies_evidence,
    evaluate_decision_tree_query,
    extract_structured_evidence,
)
from app.synthesizer import (
    REFUSAL_ANSWER,
    GroundedSynthesizer,
    _enforce_objective_third_person,
    _has_ungrounded_technical_terms,
    _is_out_of_scope_question,
    _load_folded_corpus_text,
    _parse_synthesis_payload,
)


class _StubLLM:
    """Deterministic stub matching the LLMClient interface for unit testing."""

    def __init__(
        self,
        responses: list[str],
        provider: str = "mock",
        model: str = "stub-model",
    ) -> None:
        self._responses = list(responses)
        self._provider = provider
        self._model = model
        self.calls: list[dict[str, Any]] = []

    @property
    def provider_name(self) -> str:
        return self._provider

    @property
    def model_name(self) -> str:
        return self._model

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 420,
        temperature: float = 0.0,
    ) -> LLMGeneration:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        text = self._responses.pop(0) if self._responses else "UNANSWERABLE"
        return LLMGeneration(
            text=text,
            provider=self._provider,
            model=self._model,
            prompt_tokens=100,
            completion_tokens=30,
            estimated_cost_usd=0.0,
            latency_ms=5.0,
        )


def _make_retrieved(
    *,
    chunk_id: str,
    text: str,
    section: str,
    page: int,
    chunk_type: str = "text",
    label: str = "",
    dense_score: float = 0.78,
    bm25_score: float = 18.0,
    rrf_score: float = 0.032,
) -> RetrievedChunk:
    """Construct a validated RetrievedChunk fixture."""
    chunk = ChunkRecord(
        chunk_id=chunk_id,
        text=text,
        section=section,
        page=page,
        type=chunk_type,  # type: ignore[arg-type]
        label=label,
        token_count=max(1, len(text.split())),
        char_count=max(1, len(text)),
    )
    return RetrievedChunk(
        chunk=chunk,
        dense_rank=1 if dense_score > 0.0 else None,
        bm25_rank=1 if bm25_score > 0.0 else None,
        dense_score=dense_score,
        bm25_score=bm25_score,
        rrf_score=rrf_score,
    )


def _table_chunk(label: str, section: str, page: int, text: str = "Table excerpt.") -> RetrievedChunk:
    """Construct a table RetrievedChunk matching a committed TableRecord label."""
    return _make_retrieved(
        chunk_id=label.lower().replace(" ", "_"),
        text=text,
        section=section,
        page=page,
        chunk_type="table",
        label=label,
    )


def test_tokenize_content_emits_single_canonical_stem() -> None:
    """Verify plural words produce one stem while -ss, -us, and -is endings stay intact."""
    tokens = _tokenize_content("features trees loss focus diagnosis values")
    assert "feature" in tokens and "features" not in tokens
    assert "tree" in tokens and "trees" not in tokens
    assert "value" in tokens and "values" not in tokens
    assert "loss" in tokens
    assert "focus" in tokens
    assert "diagnosis" in tokens


def test_explicit_table_and_figure_label_scoping_and_prose_protection() -> None:
    """Verify explicit labels block fallback to unrelated tables and causal prose stays protected."""
    t721 = _table_chunk("Table 7.2.1", "7.2 Ensemble Methods", 35)
    ta11 = _table_chunk("Table A.1.1", "A.1 Algorithm Selection Guide", 47)

    # Explicit Table 7.2.1 query never falls through to Table A.1.1 even if A.1.1 appears first.
    ev_721 = extract_structured_evidence(
        "According to Table 7.2.1, how do bagging (random forest) and gradient boosting "
        "differ in how trees are trained and in typical tree depth?",
        [ta11, t721],
    )
    assert ev_721 is not None
    assert ev_721.source_item.label == "Table 7.2.1"
    assert ev_721.source_item.page == 35
    ans_low = ev_721.verified_answer.lower()
    assert "independently, in parallel" in ans_low
    assert "one after another" in ans_low
    assert "deep trees" in ans_low
    assert "shallow trees" in ans_low
    assert "key settings" not in ans_low

    # Explicit Table 7.2.1 query with no matching chunk returns None rather than hijacking Table A.1.1.
    ev_missing = extract_structured_evidence(
        "According to Table 7.2.1, how do random forest and gradient boosting compare?",
        [ta11],
    )
    assert ev_missing is None

    # Explicit Figure 8.1.1 query must not traverse Figure 7.1.1 decision tree.
    fig711 = _make_retrieved(
        chunk_id="p33_fig711",
        text="Figure 7.1.1 decision tree for loan approval.",
        section="7.1 Decision Trees",
        page=33,
        chunk_type="figure",
        label="Figure 7.1.1",
    )
    tree_mismatch = evaluate_decision_tree_query(
        "In Figure 8.1.1, if income is above 40k and debt ratio is 0.5, what happens?",
        [fig711],
    )
    assert tree_mismatch is None

    # Causal prose question ranked #1 must not be hijacked by rank-2 Table 3.5.1.
    p18_prose = _make_retrieved(
        chunk_id="p18_text_03",
        text=(
            "Key Idea: Always standardise features before applying ridge or lasso. "
            "Otherwise the penalty falls unequally on features merely because of units."
        ),
        section="3.5 Regularisation",
        page=18,
        chunk_type="text",
    )
    t351 = _table_chunk("Table 3.5.1", "3.5 Regularisation", 18)
    assert (
        extract_structured_evidence(
            "Why must features be standardised before applying ridge or lasso regularisation?",
            [p18_prose, t351],
        )
        is None
    )


def test_property_table_preserves_exact_cell_clauses_and_drops_rejected_llm_citations() -> None:
    """Verify paraphrased property answers trigger deterministic fallback with clean citations."""
    t351 = _table_chunk("Table 3.5.1", "3.5 Regularisation", 18)
    ta11 = _table_chunk("Table A.1.1", "A.1 Algorithm Selection Guide", 47)
    question = (
        "According to Table 3.5.1, how do ordinary least squares, ridge regression, "
        "and lasso regression handle correlated features?"
    )
    ev = extract_structured_evidence(question, [t351, ta11])
    assert ev is not None
    assert ("poorly",) in ev.required_any_groups
    assert ("well",) in ev.required_any_groups
    assert ("keeps one",) in ev.required_any_groups
    assert ("drops others",) in ev.required_any_groups

    paraphrased = (
        "Ordinary least squares struggles with correlated features, ridge handles them well, "
        "and lasso retains one variable while eliminating others."
    )
    assert answer_satisfies_evidence(paraphrased, ev) is False

    stub = _StubLLM(
        responses=[
            json.dumps(
                {
                    "answerable": True,
                    "answer": paraphrased,
                    "cited_chunk_indices": [1, 2],
                }
            )
        ]
    )
    synth = GroundedSynthesizer(stub)  # type: ignore[arg-type]
    result = synth.synthesize(question, [t351, ta11])
    final_low = result.response.answer.lower()
    assert "poorly" in final_low
    assert "keeps one" in final_low
    assert "drops others" in final_low
    # Rejected LLM citation index 2 (Table A.1.1) must not pollute fallback sources.
    assert [s.label for s in result.response.sources] == ["Table 3.5.1"]


def test_entity_table_multi_column_relational_filter_and_target_projection() -> None:
    """Verify multi-column condition matching across column 0 and requested column projection."""
    t551 = _table_chunk("Table 5.5.1", "5.5 Diagnosing Problems", 28)
    ta11 = _table_chunk("Table A.1.1", "A.1 Algorithm Selection Guide", 47)
    t611 = _table_chunk("Table 6.1.1", "6.1 k-Nearest Neighbours", 30)

    ev_high_high = extract_structured_evidence(
        "According to Table 5.5.1, what diagnosis applies when both training error and validation error are high?",
        [t551],
    )
    assert ev_high_high is not None
    assert "underfitting (high bias)" in ev_high_high.verified_answer.lower()
    assert "training error = high" in ev_high_high.verified_answer.lower()
    assert "validation error = high" in ev_high_high.verified_answer.lower()
    assert answer_satisfies_evidence("The diagnosis is Underfitting (high bias).", ev_high_high)
    assert not answer_satisfies_evidence("The entries are High and Low.", ev_high_high)

    ev_low_high = extract_structured_evidence(
        "According to Table 5.5.1, what diagnosis applies when training error is low and validation error is high?",
        [t551],
    )
    assert ev_low_high is not None
    assert "overfitting (high variance)" in ev_low_high.verified_answer.lower()
    assert "good fit" not in ev_low_high.verified_answer.lower()

    ev_remedies = extract_structured_evidence(
        "According to Table 5.5.1, what remedies apply when training error is low and validation error is high?",
        [t551],
    )
    assert ev_remedies is not None
    assert "regularisation" in ev_remedies.verified_answer.lower()
    assert "early stopping" in ev_remedies.verified_answer.lower()

    ev_slow = extract_structured_evidence(
        "Which algorithms are slow to scale to big data?",
        [ta11],
    )
    assert ev_slow is not None
    assert "k-nearest neighbours" in ev_slow.verified_answer.lower()
    assert "kernel svm" in ev_slow.verified_answer.lower()

    ev_cosine = extract_structured_evidence(
        "Which distance measure in Table 6.1.1 is typically used for text and embeddings?",
        [t611],
    )
    assert ev_cosine is not None
    assert "cosine" in ev_cosine.verified_answer.lower()


def test_retriever_demotes_exercises_unless_explicitly_requested() -> None:
    """Verify HybridRetriever penalizes unanswered Exercises chunks on conceptual queries."""
    settings = get_settings()
    retriever = HybridRetriever(
        embedding_model=settings.embedding_model,
        rrf_k=settings.rrf_k,
    )
    retriever.load(settings.index_dir)
    assert EXERCISE_SECTION_PENALTY > 0.0

    svm_hits = retriever.search(
        "If a training example located far outside the margin is deleted, "
        "does a linear SVM decision boundary shift significantly?",
        top_k=4,
    )
    assert svm_hits[0].chunk.section == "7.3 Support Vector Machines"
    assert all("Exercises" not in hit.chunk.section for hit in svm_hits[:3])

    std_hits = retriever.search(
        "Why must features be standardised before applying ridge or lasso regularisation?",
        top_k=4,
    )
    assert std_hits[0].chunk.section == "3.5 Regularisation"
    assert all("Exercises" not in hit.chunk.section for hit in std_hits[:3])

    ex_hits = retriever.search("What does Exercise 3.4 ask about regularisation?", top_k=4)
    assert any("Exercises" in hit.chunk.section for hit in ex_hits[:2])


def test_deterministic_vector_regression_metrics_and_scalar_fallback_preserved() -> None:
    """Verify MSE, RMSE, and MAE vector AST computation while preserving scalar LLM fallback."""
    sec36_chunk = _make_retrieved(
        chunk_id="p18_formula_03",
        text=(
            "Section: 3.6 Measuring Regression Quality | Formula\n"
            "Formula: RMSE = sqrt(MSE) = sqrt((1 / n) * sum((y_i - y_hat_i)^2))\n"
            "Context: The root mean squared error (RMSE) is the square root of the MSE. "
            "The mean absolute error (MAE) is (1 / n) * sum(|y_i - y_hat_i|)."
        ),
        section="3.6 Measuring Regression Quality",
        page=18,
        chunk_type="formula",
    )

    # Leading numeric count '4' must never be included in residual vector.
    res_count_digit = detect_and_compute(
        "Using Section 3.6, calculate MSE, RMSE, and MAE for 4 residuals: 2, -4, 4, and -2.",
        [sec36_chunk],
    )
    assert res_count_digit.is_calculation is True
    assert math.isclose(res_count_digit.numeric_result or 0.0, 10.0, rel_tol=1e-9)
    assert "MSE = 10" in res_count_digit.formatted_result
    assert "RMSE = 3.1623" in res_count_digit.formatted_result
    assert "MAE = 3" in res_count_digit.formatted_result
    assert res_count_digit.parameters["n"] == 4.0
    assert res_count_digit.source_page == 18
    assert res_count_digit.source_section == "3.6 Measuring Regression Quality"

    # Paired actual and predicted target vectors.
    res_paired = detect_and_compute(
        "Given actual targets [10, 20, 30] and predicted values [12, 18, 33], compute MSE and MAE.",
        [sec36_chunk],
    )
    assert res_paired.is_calculation is True
    # Residuals: -2, 2, -3 -> squared: 4, 4, 9 -> MSE = 17/3 = 5.6667; MAE = 7/3 = 2.3333.
    assert math.isclose(res_paired.numeric_result or 0.0, 17.0 / 3.0, rel_tol=1e-6)
    assert "5.6667" in res_paired.formatted_result
    assert "2.3333" in res_paired.formatted_result

    # Single-scalar "RMSE when MSE is 25" must NOT trigger vector detector and must use LLM fallback.
    fallback_stub = _StubLLM(
        responses=[
            json.dumps(
                {
                    "can_compute": True,
                    "formula_name": "Root Mean Squared Error",
                    "formula_display": "RMSE = sqrt(mse)",
                    "expression": "sqrt(mse)",
                    "variables": {"mse": 25.0},
                    "unit": "",
                    "source_chunk_index": 1,
                }
            )
        ]
    )
    scalar_res = detect_and_compute(
        "Calculate the RMSE when MSE is 25.",
        [sec36_chunk],
        llm_client=fallback_stub,  # type: ignore[arg-type]
    )
    assert scalar_res.is_calculation is True
    assert scalar_res.numeric_result == 5.0
    assert len(fallback_stub.calls) == 1

    # Ungrounded chunk without regression metrics must refuse calculation.
    unrelated = _make_retrieved(
        chunk_id="p06_text",
        text="Supervised learning uses labelled examples.",
        section="1.3 Types of Learning",
        page=6,
    )
    assert (
        detect_and_compute(
            "Calculate MSE and RMSE for residuals: 2, -4, 4, and -2.",
            [unrelated],
        ).is_calculation
        is False
    )


def test_corpus_grounded_technical_identifier_check_and_word_problem_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ungrounded acronyms and mixed-case methods refuse while safe terms pass."""
    gd_chunk = _make_retrieved(
        chunk_id="p13_gd",
        text="Gradient descent updates weights using learning rate and Adam optimizer.",
        section="2.3 Optimisation",
        page=13,
    )

    # Out-of-book identifiers absent from real textbook corpus.
    for ungrounded_q in (
        "What is the clipped surrogate objective in Proximal Policy Optimization (PPO)?",
        "What default beta1 and beta2 hyperparameters define the AdamW optimizer?",
        "How does RMSprop adapt per-parameter learning rates during training?",
        "How does PyTorch compute autograd graphs for ResNet models?",
        "Explain Proximal Policy Optimization for reinforcement learning.",
    ):
        assert _has_ungrounded_technical_terms(ungrounded_q, [gd_chunk]) is True
        assert _is_out_of_scope_question(ungrounded_q, [gd_chunk]) is True

    # Isolated corpus test: unseen mixed-case XGBoost is flagged when absent from corpus.
    monkeypatch.setattr("app.synthesizer._load_folded_corpus_text", lambda _p: "")
    assert (
        _has_ungrounded_technical_terms(
            "How does XGBoost compute second-order leaf weights?",
            [gd_chunk],
        )
        is True
    )
    _load_folded_corpus_text.cache_clear()

    # In-book terms, allowlisted abbreviations, and word-problem proper names must pass safely.
    for safe_q in (
        "Alice builds a linear regression model for a 70 m2 house in London. What is the price?",
        "Compare OLS, L1, and L2 regularisation in Table 3.5.1.",
        "How do k-NN, SVM, PCA, ReLU, and DBSCAN behave on US housing datasets?",
        "In Figure 5.3.1, compare ROC and AUC values using TPR and FPR.",
    ):
        assert _has_ungrounded_technical_terms(safe_q, [gd_chunk]) is False
        assert _is_out_of_scope_question(safe_q, [gd_chunk]) is False

    # Case-sensitive pronoun replacement preserves uppercase US.
    styled = _enforce_objective_third_person("US housing prices help us compare models.")
    assert "US housing prices" in styled
    assert "the analysis" in styled


def test_local_hf_false_premise_contradiction_retry_and_unpopulated_mock_guard() -> None:
    """Verify local_hf retries once on high-relevance false abstention and preserves mock safety."""
    svm_chunks = [
        _make_retrieved(
            chunk_id="p35_text_05",
            text=(
                "Only support vectors determine the position of the boundary; "
                "all other examples could be removed without changing the model."
            ),
            section="7.3 Support Vector Machines",
            page=35,
            dense_score=0.81,
            bm25_score=22.7,
        ),
        _make_retrieved(
            chunk_id="p35_text_04",
            text="Definition 7.3.2 (Support vector). The support vectors lie closest to the boundary.",
            section="7.3 Support Vector Machines",
            page=35,
            dense_score=0.74,
            bm25_score=20.7,
        ),
        _make_retrieved(
            chunk_id="p36_text_01",
            text="Parameter C balances margin width against training violations.",
            section="7.3 Support Vector Machines",
            page=36,
            dense_score=0.72,
            bm25_score=18.3,
        ),
    ]
    question = (
        "If a training example located far outside the margin is deleted, "
        "does a linear SVM decision boundary shift significantly?"
    )

    local_stub = _StubLLM(
        responses=[
            "UNANSWERABLE",
            (
                "No. Only support vectors determine the position of a linear SVM boundary, "
                "so removing an example outside the margin leaves the model unchanged.\n"
                "CITED: 1, 2"
            ),
        ],
        provider="local_hf",
        model="Qwen/Qwen2.5-1.5B-Instruct",
    )
    synth = GroundedSynthesizer(local_stub)  # type: ignore[arg-type]
    result = synth.synthesize(question, svm_chunks)

    assert len(local_stub.calls) == 2
    assert "[3]" in local_stub.calls[0]["user_prompt"]
    assert local_stub.calls[0]["max_tokens"] == 160
    assert result.response.answer.startswith("No.")
    assert "support vector" in result.response.answer.lower()
    assert any(src.page == 35 and src.section == "7.3 Support Vector Machines" for src in result.response.sources)

    # Unpopulated mock scores must never execute a second retry call.
    unscored_chunk = _make_retrieved(
        chunk_id="p35_unscored",
        text="Only support vectors determine the boundary.",
        section="7.3 Support Vector Machines",
        page=35,
        dense_score=0.0,
        bm25_score=0.0,
        rrf_score=0.0,
    )
    no_retry_stub = _StubLLM(
        responses=["UNANSWERABLE"],
        provider="local_hf",
        model="Qwen/Qwen2.5-1.5B-Instruct",
    )
    no_retry_res = GroundedSynthesizer(no_retry_stub).synthesize(question, [unscored_chunk])  # type: ignore[arg-type]
    assert len(no_retry_stub.calls) == 1
    assert no_retry_res.response.answer == REFUSAL_ANSWER
    assert no_retry_res.response.sources == []


def test_curve_metric_figure_grounding_inline_cited_strip_and_local_label_scoping() -> None:
    """Verify structured figure curve comparison, inline CITED stripping, and local label focus."""
    fig531 = _make_retrieved(
        chunk_id="p27_figure_01",
        text="Figure 5.3.1 plots ROC curves for k-NN (k=15) (AUC=0.95) and Logistic regression (AUC=0.86).",
        section="5.3 Measuring Classification Performance",
        page=27,
        chunk_type="figure",
        label="Figure 5.3.1",
    )
    distractor_fig = _make_retrieved(
        chunk_id="p34_figure_01",
        text="Figure 7.1.2 plots impurity curves for decision trees.",
        section="7.1 Decision Trees",
        page=34,
        chunk_type="figure",
        label="Figure 7.1.2",
    )
    question = (
        "In Figure 5.3.1, which classifier achieves the higher AUC on the ROC curves, "
        "and what are the exact AUC values for both classifiers?"
    )
    ev = extract_structured_evidence(question, [fig531, distractor_fig])
    assert ev is not None
    assert ev.kind == "figure"
    assert ev.source_item.label == "Figure 5.3.1"
    assert "0.95" in ev.verified_answer
    assert "0.86" in ev.verified_answer
    assert "k-nn" in ev.verified_answer.lower()
    assert "logistic regression" in ev.verified_answer.lower()
    # Omitting 0.95 must fail verification and fall back to verified_answer.
    assert answer_satisfies_evidence("Logistic regression has AUC 0.86.", ev) is False

    local_stub = _StubLLM(
        responses=["Logistic regression achieves 0.86. CITED: 1."],
        provider="local_hf",
        model="Qwen/Qwen2.5-1.5B-Instruct",
    )
    res = GroundedSynthesizer(local_stub).synthesize(question, [fig531, distractor_fig])  # type: ignore[arg-type]
    # Local prompt scoping must exclude cross-chapter distractor Figure 7.1.2.
    assert "Figure 7.1.2" not in local_stub.calls[0]["user_prompt"]
    assert "0.95" in res.response.answer
    assert "0.86" in res.response.answer
    assert [s.label for s in res.response.sources] == ["Figure 5.3.1"]

    # Inline trailing CITED clause must be stripped and parsed cleanly.
    ans_flag, parsed_ans, parsed_idx = _parse_synthesis_payload(
        "No. The test set is used only once after tuning finishes. CITED: 1, 2."
    )
    assert ans_flag is True
    assert "CITED" not in parsed_ans
    assert parsed_idx == [1, 2]


def test_tuned_modules_and_regression_tests_contain_zero_raw_em_dashes() -> None:
    """Verify zero raw em-dash characters exist in all tuned modules and regression tests."""
    for rel_path in (
        "app/retriever.py",
        "app/structured_grounding.py",
        "app/math_engine.py",
        "app/synthesizer.py",
        "tests/test_regression_fixes.py",
    ):
        content = (PROJECT_ROOT / rel_path).read_text(encoding="utf-8")
        assert "\u2014" not in content, f"Raw em-dash found in {rel_path}."
