"""Unit tests for LLMClient, deterministic AST math engine, and GroundedSynthesizer."""

from __future__ import annotations

import json
import math
import re
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx
import pytest

from app.config import Settings, get_settings
from app.contracts import (
    AskResponse,
    ChunkRecord,
    RetrievedChunk,
    SourceItem,
    SynthesisResult,
)
from app.llm import (
    LLMClient,
    LLMConfigurationError,
    LLMGeneration,
    LLMProviderError,
    LLMTimeoutError,
)
from app.math_engine import (
    detect_and_compute,
    safe_eval_expr,
    verify_expr_with_sympy,
)
from app.synthesizer import REFUSAL_ANSWER, GroundedSynthesizer


class MockLLMClient:
    """Lightweight deterministic mock compatible with LLMClient for fast unit tests."""

    def __init__(
        self,
        responses: list[str] | None = None,
        provider: str = "mock",
        model: str = "mock-deterministic-v1",
    ) -> None:
        self._responses = list(responses or [])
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
        text = self._responses.pop(0) if self._responses else '{"answerable": false, "answer": "", "cited_chunk_indices": []}'
        return LLMGeneration(
            text=text,
            provider=self._provider,
            model=self._model,
            prompt_tokens=120,
            completion_tokens=45,
            estimated_cost_usd=0.0,
            latency_ms=4.5,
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
    bm25_score: float = 6.5,
    rrf_score: float = 0.032,
) -> RetrievedChunk:
    """Build a validated RetrievedChunk fixture."""
    chunk = ChunkRecord(
        chunk_id=chunk_id,
        text=text,
        section=section,
        page=page,
        type=chunk_type,  # type: ignore[arg-type]
        label=label,
        token_count=max(1, len(text.split())),
        char_count=len(text),
    )
    return RetrievedChunk(
        chunk=chunk,
        dense_rank=1,
        bm25_rank=1,
        dense_score=dense_score,
        bm25_score=bm25_score,
        rrf_score=rrf_score,
    )


def _base_settings(**overrides: Any) -> Settings:
    """Create an isolated Settings instance with blank cloud keys by default."""
    base = get_settings()
    defaults: dict[str, Any] = {
        "llm_provider": "auto",
        "gemini_api_key": "",
        "groq_api_key": "",
        "ollama_base_url": "http://localhost:11434",
        "ollama_model": "qwen2.5:3b",
        "local_hf_model": "Qwen/Qwen2.5-1.5B-Instruct",
        "llm_timeout_seconds": 5.0,
    }
    defaults.update(overrides)
    return replace(base, **defaults)


# ---------------------------------------------------------------------------
# Book Chunk Fixtures Grounded in Machine_Learning_Essentials.pdf
# ---------------------------------------------------------------------------


def _chunk_page16_house_price() -> RetrievedChunk:
    return _make_retrieved(
        chunk_id="p16_house_price",
        text=(
            "Worked Example: Reading a fitted model. A model for house prices "
            "(in thousands of dollars) is fitted on area and age. It learns an "
            "intercept of 40, a weight of 2.1 on area in square metres, and a "
            "weight of -1.5 on age in years. A 100 m2 house aged 20 years is "
            "therefore predicted at 40 + 210 - 30 = 220 thousand dollars. "
            "If the house actually sold for 235, the residual is +15."
        ),
        section="3.2 Fitting by Least Squares",
        page=16,
        chunk_type="text",
        label="",
    )


def _chunk_page11_bayes() -> RetrievedChunk:
    return _make_retrieved(
        chunk_id="p11_bayes",
        text=(
            "Definition 2.2.1 (Bayes' theorem). P(hypothesis | evidence) = "
            "P(evidence | hypothesis) * P(hypothesis) / P(evidence) (2.2.1). "
            "Worked Example: A medical test. A disease affects 1% of a population. "
            "A test detects it in 95% of people who have it, but also wrongly "
            "signals it in 5% of people who do not."
        ),
        section="2.2 Probability and Uncertainty",
        page=11,
        chunk_type="formula",
        label="Eq. 2.2.1",
    )


def _chunk_page13_gd() -> RetrievedChunk:
    return _make_retrieved(
        chunk_id="p13_gd",
        text=(
            "Definition 2.3.2 (Gradient descent). new weights = old weights - "
            "learning rate * gradient (2.3.1)."
        ),
        section="2.3 Optimisation",
        page=13,
        chunk_type="formula",
        label="Eq. 2.3.1",
    )


def _chunk_page16_fig321() -> RetrievedChunk:
    return _make_retrieved(
        chunk_id="p16_fig321",
        text=(
            "Figure 3.2.1. A least-squares line fitted to 30 noisy observations. "
            "Fit: y_hat = 1.91x + 3.43. Residual is true target minus predicted value."
        ),
        section="3.2 Fitting by Least Squares",
        page=16,
        chunk_type="figure",
        label="Figure 3.2.1",
    )


def _chunk_page20_sigmoid() -> RetrievedChunk:
    return _make_retrieved(
        chunk_id="p20_sigmoid",
        text=(
            "Sigmoid function. sigmoid(z) = 1 / (1 + e^-z) (4.1.1). "
            "Odds and log-odds. The odds of an event are its probability divided "
            "by the probability that it does not happen. In logistic regression "
            "each weight describes how a feature multiplies the odds."
        ),
        section="4.1 Logistic Regression",
        page=20,
        chunk_type="formula",
        label="Eq. 4.1.1",
    )


def _chunk_page22_softmax() -> RetrievedChunk:
    return _make_retrieved(
        chunk_id="p22_softmax",
        text=(
            "Softmax function turns a list of scores into probabilities that sum to one. "
            "Worked Example: From scores to probabilities. Scores of 2.0 for cat, "
            "1.0 for dog and 0.1 for rabbit convert to about 66%, 24% and 10%."
        ),
        section="4.3 More Than Two Classes",
        page=22,
        chunk_type="text",
        label="",
    )


def _chunk_page26_confusion() -> RetrievedChunk:
    return _make_retrieved(
        chunk_id="p26_table532",
        text=(
            "Table 5.3.2. Classification measures derived from the confusion matrix. "
            "Accuracy: (TP + TN) / all. Precision: TP / (TP + FP). "
            "Recall: TP / (TP + FN). Specificity: TN / (TN + FP). "
            "F1 score: harmonic mean of precision and recall. "
            "Worked Example: A fraud detector is tested on 10 000 transactions, "
            "100 of which are fraudulent. It flags 120 transactions, 80 of them truly fraudulent."
        ),
        section="5.3 Measuring Classification Performance",
        page=26,
        chunk_type="table",
        label="Table 5.3.2",
    )


def _chunk_page30_distances() -> RetrievedChunk:
    return _make_retrieved(
        chunk_id="p30_table611",
        text=(
            "Table 6.1.1. Common distance measures and where they are used. "
            "Euclidean: straight-line distance. Manhattan: sum of differences along each axis."
        ),
        section="6.1 k-Nearest Neighbours",
        page=30,
        chunk_type="table",
        label="Table 6.1.1",
    )


def _chunk_page34_impurity() -> RetrievedChunk:
    return _make_retrieved(
        chunk_id="p34_impurity",
        text=(
            "Impurity measures how mixed the classes are within a group of examples. "
            "The two most common measures are entropy and the Gini index. "
            "Figure 7.1.2 shows Entropy (bits) and Gini index for two classes."
        ),
        section="7.1 Decision Trees",
        page=34,
        chunk_type="text",
        label="",
    )


def _chunk_table_a11() -> RetrievedChunk:
    return _make_retrieved(
        chunk_id="p47_table_a11",
        text=(
            "Table A.1.1. A practical guide to the algorithms in this book.\n"
            "| Algorithm | Interpretability | Needs scaling | Scales to big data | Best suited for |\n"
            "| Linear / logistic regression | high | yes | yes | baselines, explanation |\n"
            "| k-nearest neighbours | medium | yes | slow | small, low-dimensional data |\n"
            "| Naive Bayes | medium | no | yes | text classification |\n"
            "| Decision tree | high | no | yes | readable rules, mixed feature types |\n"
            "| Random forest | medium | no | yes | robust default for tables |\n"
            "| Gradient boosting | low | no | yes | highest accuracy on tables |\n"
            "| Kernel SVM | low | yes | slow | medium-sized, high-dimensional data |\n"
            "| Neural network | low | yes | yes | images, audio, text, very large data |"
        ),
        section="A.1 Algorithm Selection Guide",
        page=47,
        chunk_type="table",
        label="Table A.1.1",
    )


def _chunk_figure_711() -> RetrievedChunk:
    return _make_retrieved(
        chunk_id="p33_fig711",
        text=(
            "Figure 7.1.1. A two-level decision tree for loan approval. "
            "Root node asks: Income above 40k? "
            "If no, left branch asks: Has guarantor? If yes -> Approve; if no -> Reject. "
            "If yes, right branch asks: Debt ratio above 0.45? If yes -> Reject; if no -> Approve."
        ),
        section="7.1 Decision Trees",
        page=33,
        chunk_type="figure",
        label="Figure 7.1.1",
    )


def _chunk_table_351() -> RetrievedChunk:
    return _make_retrieved(
        chunk_id="p18_table351",
        text=(
            "Table 3.5.1. Ordinary, ridge and lasso regression compared.\n"
            "| Property | Ordinary least squares | Ridge | Lasso |\n"
            "| Penalty on weights | none | sum of squares | sum of absolute values |\n"
            "| Direct formula available | yes | yes | no |\n"
            "| Sets weights exactly to zero | no | no | yes |\n"
            "| Handles correlated features | poorly | well | keeps one, drops others |\n"
            "| Main benefit | simplicity | stability | feature selection |"
        ),
        section="3.5 Regularisation",
        page=18,
        chunk_type="table",
        label="Table 3.5.1",
    )


# ---------------------------------------------------------------------------
# 1. LLMClient Provider Resolution and HTTP Error Tests
# ---------------------------------------------------------------------------


def test_llm_auto_provider_resolution_cascade(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.llm._probe_ollama", lambda _url: False)

    client_gemini = LLMClient(_base_settings(gemini_api_key="test-gem-key", groq_api_key="test-groq-key"))
    assert client_gemini.provider_name == "gemini"
    assert client_gemini.model_name == "gemini-2.5-flash"

    client_groq = LLMClient(_base_settings(groq_api_key="test-groq-key"))
    assert client_groq.provider_name == "groq"
    assert client_groq.model_name == "llama-3.3-70b-versatile"

    monkeypatch.setattr("app.llm._probe_ollama", lambda _url: True)
    client_ollama = LLMClient(_base_settings())
    assert client_ollama.provider_name == "ollama"
    assert client_ollama.model_name == "qwen2.5:3b"

    monkeypatch.setattr("app.llm._probe_ollama", lambda _url: False)
    client_local = LLMClient(_base_settings())
    assert client_local.provider_name == "local_hf"
    assert client_local.model_name == "Qwen/Qwen2.5-1.5B-Instruct"


def test_llm_configuration_errors() -> None:
    with pytest.raises(LLMConfigurationError):
        LLMClient(_base_settings(llm_provider="unknown_backend"))
    with pytest.raises(LLMConfigurationError):
        LLMClient(_base_settings(llm_provider="gemini", gemini_api_key=""))
    with pytest.raises(LLMConfigurationError):
        LLMClient(_base_settings(llm_provider="groq", groq_api_key=""))


def test_llm_groq_generation_and_timeout_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeResponse:
        status_code = 200
        text = "ok"

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "choices": [{"message": {"content": '{"answerable": true, "answer": "OK", "cited_chunk_indices": [1]}'}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 100},
            }

    class _FakeHttpxClient:
        def __init__(self, timeout: float) -> None:
            self.timeout = timeout

        def __enter__(self) -> _FakeHttpxClient:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def post(self, _url: str, headers: dict[str, str], json: dict[str, Any]) -> _FakeResponse:
            assert "Bearer test-groq" in headers["Authorization"]
            assert json["model"] == "llama-3.3-70b-versatile"
            return _FakeResponse()

    monkeypatch.setattr(httpx, "Client", _FakeHttpxClient)
    client = LLMClient(_base_settings(llm_provider="groq", groq_api_key="test-groq"))
    gen = client.generate("sys", "user")
    assert gen.provider == "groq"
    assert gen.prompt_tokens == 500
    assert gen.completion_tokens == 100
    assert gen.estimated_cost_usd > 0.0

    class _TimeoutHttpxClient(_FakeHttpxClient):
        def post(self, _url: str, headers: dict[str, str], json: dict[str, Any]) -> _FakeResponse:
            raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(httpx, "Client", _TimeoutHttpxClient)
    with pytest.raises(LLMTimeoutError):
        client.generate("sys", "user")


def test_llm_ollama_zero_cost_and_provider_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeOllamaResponse:
        status_code = 200
        text = "ok"

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "message": {"content": "Grounded output."},
                "prompt_eval_count": 210,
                "eval_count": 32,
            }

    class _FakeHttpxClient:
        def __init__(self, timeout: float) -> None:
            self.timeout = timeout

        def __enter__(self) -> _FakeHttpxClient:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def post(self, _url: str, json: dict[str, Any]) -> _FakeOllamaResponse:
            return _FakeOllamaResponse()

    monkeypatch.setattr(httpx, "Client", _FakeHttpxClient)
    client = LLMClient(_base_settings(llm_provider="ollama"))
    gen = client.generate("sys", "user")
    assert gen.provider == "ollama"
    assert gen.estimated_cost_usd == 0.0
    assert gen.prompt_tokens == 210
    assert gen.completion_tokens == 32

    class _ErrHttpxClient(_FakeHttpxClient):
        def post(self, _url: str, json: dict[str, Any]) -> _FakeOllamaResponse:
            raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx, "Client", _ErrHttpxClient)
    with pytest.raises(LLMProviderError):
        client.generate("sys", "user")


def test_llm_gemini_and_local_hf_mocked_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    # Mock Gemini client response and timeout error.
    class _FakeUsage:
        prompt_token_count = 320
        candidates_token_count = 80

    class _FakeGeminiResp:
        text = '{"answerable": true, "answer": "Grounded.", "cited_chunk_indices": [1]}'
        usage_metadata = _FakeUsage()

    class _FakeModelsAPI:
        def __init__(self, fail_timeout: bool = False) -> None:
            self._fail_timeout = fail_timeout

        def generate_content(self, **_kwargs: Any) -> _FakeGeminiResp:
            if self._fail_timeout:
                raise TimeoutError("deadline exceeded")
            return _FakeGeminiResp()

    class _FakeGeminiClient:
        def __init__(self, fail_timeout: bool = False) -> None:
            self.models = _FakeModelsAPI(fail_timeout=fail_timeout)

    gem_client = LLMClient(_base_settings(llm_provider="gemini", gemini_api_key="gem-key"))
    monkeypatch.setattr(gem_client, "_get_gemini_client", lambda: _FakeGeminiClient(False))
    gem_gen = gem_client.generate("sys", "user")
    assert gem_gen.provider == "gemini"
    assert gem_gen.prompt_tokens == 320
    assert gem_gen.completion_tokens == 80
    assert gem_gen.estimated_cost_usd > 0.0

    monkeypatch.setattr(gem_client, "_get_gemini_client", lambda: _FakeGeminiClient(True))
    with pytest.raises(LLMTimeoutError):
        gem_client.generate("sys", "user")

    # Mock local_hf inference without downloading weights.
    class _FakeTensor:
        def __init__(self, values: list[int]) -> None:
            self._values = values
            self.shape = (1, len(values))

        def __getitem__(self, idx: Any) -> Any:
            if isinstance(idx, int):
                return _FakeRow(self._values)
            return self._values[idx]

    class _FakeRow:
        def __init__(self, values: list[int]) -> None:
            self._values = values

        def __getitem__(self, slc: slice) -> _FakeSlice:
            return _FakeSlice(self._values[slc])

    class _FakeSlice:
        def __init__(self, values: list[int]) -> None:
            self._values = values
            self.shape = (len(values),)

    class _FakeTorch:
        @staticmethod
        def inference_mode() -> Any:
            return nullcontext()

    class _FakeTokenizer:
        chat_template = None
        eos_token_id = 0
        pad_token_id = 0

        def __call__(self, _prompt: str, return_tensors: str = "pt") -> dict[str, Any]:
            assert return_tensors == "pt"
            return {"input_ids": _FakeTensor([10, 11, 12, 13])}

        def decode(self, token_slice: _FakeSlice, skip_special_tokens: bool = True) -> str:
            assert skip_special_tokens is True
            assert token_slice.shape == (3,)
            return '{"answerable": true, "answer": "Deterministic local reply.", "cited_chunk_indices": [1]}'

    class _FakeModel:
        def generate(self, **kwargs: Any) -> _FakeTensor:
            assert kwargs["do_sample"] is False
            return _FakeTensor([10, 11, 12, 13, 21, 22, 23])

    local_client = LLMClient(_base_settings(llm_provider="local_hf"))
    monkeypatch.setattr(
        local_client,
        "_load_local_hf",
        lambda: (_FakeTorch(), _FakeTokenizer(), _FakeModel()),
    )
    local_gen = local_client.generate("sys", "user", max_tokens=64)
    assert local_gen.provider == "local_hf"
    assert local_gen.prompt_tokens == 4
    assert local_gen.completion_tokens == 3
    assert local_gen.estimated_cost_usd == 0.0
    assert "Deterministic local reply." in local_gen.text


# ---------------------------------------------------------------------------
# 2. safe_eval_expr Security and Accuracy Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "unsafe_expr",
    [
        "__import__('os').system('dir')",
        "(1).__class__.__base__",
        "(lambda x: x + 1)(2)",
        "2 ** 1001",
        "10 ** -1001",
        "[1, 2, 3][0]",
        "True + 1",
        "'hello'",
        "unknown_symbol + 2",
        "math.sqrt(4)",
        "1 / 0",
        "eval('1+1')",
        "round(1.5, ndigits=1)",
    ],
)
def test_safe_eval_expr_rejects_unsafe_constructs(unsafe_expr: str) -> None:
    with pytest.raises(ValueError):
        safe_eval_expr(unsafe_expr)


def test_safe_eval_expr_accuracy_and_sympy_verification() -> None:
    house_val = safe_eval_expr("40 + 2.1 * 70 - 1.5 * 5")
    assert math.isclose(house_val, 179.5, rel_tol=1e-9)
    assert verify_expr_with_sympy("40 + 2.1 * area - 1.5 * age", {"area": 70.0, "age": 5.0}, expected=179.5)

    sigmoid_val = safe_eval_expr("1 / (1 + exp(-z))", {"z": 2.0})
    assert math.isclose(sigmoid_val, 1.0 / (1.0 + math.exp(-2.0)), rel_tol=1e-9)
    assert verify_expr_with_sympy("1 / (1 + exp(-z))", {"z": 2.0}, expected=sigmoid_val)

    bayes_val = safe_eval_expr("(0.95 * 0.10) / (0.95 * 0.10 + 0.05 * (1 - 0.10))")
    assert math.isclose(bayes_val, 0.095 / 0.14, rel_tol=1e-9)

    precision_val = safe_eval_expr("95 / 300")
    recall_val = safe_eval_expr("95 / 100")
    f1_val = safe_eval_expr(
        "2 * p * r / (p + r)",
        {"p": precision_val, "r": recall_val},
    )
    assert math.isclose(precision_val, 95.0 / 300.0, rel_tol=1e-9)
    assert math.isclose(f1_val, 2 * precision_val * recall_val / (precision_val + recall_val), rel_tol=1e-9)

    entropy_val = safe_eval_expr("-(p * log2(p) + (1 - p) * log2(1 - p))", {"p": 0.5})
    assert math.isclose(entropy_val, 1.0, rel_tol=1e-9)
    assert verify_expr_with_sympy("-(p * log2(p) + (1 - p) * log2(1 - p))", {"p": 0.5}, expected=1.0)

    gini_val = safe_eval_expr("1 - (0.7 ** 2 + 0.3 ** 2)")
    assert math.isclose(gini_val, 0.42, rel_tol=1e-9)


# ---------------------------------------------------------------------------
# 3. detect_and_compute Grounding and Formula Tests
# ---------------------------------------------------------------------------


def test_house_price_grounded_vs_ungrounded() -> None:
    question = "House-price model: 70 m^2, 5 years old. Price?"

    # Ungrounded: empty chunks or unrelated chunks must never compute from memory.
    empty_res = detect_and_compute(question, [])
    assert empty_res.is_calculation is False

    unrelated_res = detect_and_compute(question, [_chunk_table_a11()])
    assert unrelated_res.is_calculation is False

    # Grounded on Page 16 chunk: computes exact $179,500.
    grounded_res = detect_and_compute(question, [_chunk_page16_house_price()])
    assert grounded_res.is_calculation is True
    assert grounded_res.numeric_result is not None
    assert math.isclose(grounded_res.numeric_result, 179500.0, rel_tol=1e-9)
    assert "$179,500" in grounded_res.formatted_result
    assert grounded_res.source_page == 16
    assert grounded_res.source_section == "3.2 Fitting by Least Squares"


def test_house_price_with_residual() -> None:
    question = (
        "For a 100 m^2 house aged 20 years that actually sold for 235 thousand dollars, "
        "predict the price and calculate the residual."
    )
    res = detect_and_compute(question, [_chunk_page16_house_price()])
    assert res.is_calculation is True
    assert "$220,000" in res.formatted_result
    assert "+15" in res.formatted_result
    assert math.isclose(res.parameters["residual_thousands"], 15.0, rel_tol=1e-9)


def test_gradient_descent_and_bayes_and_univariate_detectors() -> None:
    gd_res = detect_and_compute(
        "In gradient descent, old weight = 2.5, learning rate = 0.1, gradient = 4.0. Find the new weight.",
        [_chunk_page13_gd()],
    )
    assert gd_res.is_calculation is True
    assert gd_res.numeric_result is not None
    assert math.isclose(gd_res.numeric_result, 2.1, rel_tol=1e-9)
    assert gd_res.source_page == 13

    bayes_res = detect_and_compute(
        "In the medical-test example, what fraction of positive results are true cases if the disease affects 10% of people?",
        [_chunk_page11_bayes()],
    )
    assert bayes_res.is_calculation is True
    assert bayes_res.numeric_result is not None
    assert math.isclose(bayes_res.numeric_result, 0.095 / 0.14, rel_tol=1e-6)
    assert "67.86%" in bayes_res.formatted_result

    fig_res = detect_and_compute(
        "Using the fitted line in Figure 3.2.1, evaluate y when x = 5.",
        [_chunk_page16_fig321()],
    )
    assert fig_res.is_calculation is True
    assert fig_res.numeric_result is not None
    assert math.isclose(fig_res.numeric_result, 12.98, rel_tol=1e-9)


def test_sigmoid_odds_softmax_confusion_distance_impurity_detectors() -> None:
    sig_res = detect_and_compute(
        "Compute sigmoid(2.0).",
        [_chunk_page20_sigmoid()],
    )
    assert sig_res.is_calculation is True
    assert sig_res.numeric_result is not None
    assert math.isclose(sig_res.numeric_result, 1.0 / (1.0 + math.exp(-2.0)), rel_tol=1e-6)

    odds_mult_res = detect_and_compute(
        "In logistic regression, a feature has weight 0.4. What is the odds multiplier?",
        [_chunk_page20_sigmoid()],
    )
    assert odds_mult_res.is_calculation is True
    assert odds_mult_res.numeric_result is not None
    assert math.isclose(odds_mult_res.numeric_result, math.exp(0.4), rel_tol=1e-6)

    soft_res = detect_and_compute(
        "Compute softmax probabilities for scores [2.0, 1.0, 0.1].",
        [_chunk_page22_softmax()],
    )
    assert soft_res.is_calculation is True
    assert "65.90%" in soft_res.formatted_result
    assert "24.24%" in soft_res.formatted_result
    assert "9.86%" in soft_res.formatted_result

    fraud_res = detect_and_compute(
        "The fraud model flags 300 transactions, 95 of them fraudulent. Calculate its precision and recall.",
        [_chunk_page26_confusion()],
    )
    assert fraud_res.is_calculation is True
    assert "31.67%" in fraud_res.formatted_result
    assert "95.00%" in fraud_res.formatted_result

    dist_res = detect_and_compute(
        "Calculate the Euclidean and Manhattan distance between (1, 2) and (4, 6).",
        [_chunk_page30_distances()],
    )
    assert dist_res.is_calculation is True
    assert "Euclidean = 5" in dist_res.formatted_result
    assert "Manhattan = 7" in dist_res.formatted_result

    imp_res = detect_and_compute(
        "Calculate entropy and Gini impurity for class proportions [0.7, 0.3].",
        [_chunk_page34_impurity()],
    )
    assert imp_res.is_calculation is True
    assert "0.8813" in imp_res.formatted_result
    assert "0.4200" in imp_res.formatted_result


def test_llm_assisted_json_formula_fallback_uses_python_ast() -> None:
    chunk = _make_retrieved(
        chunk_id="p18_rmse",
        text="The root mean squared error (RMSE) is the square root of the MSE.",
        section="3.6 Measuring Regression Quality",
        page=18,
        chunk_type="text",
    )
    mock_llm = MockLLMClient(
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
    res = detect_and_compute(
        "Calculate the RMSE when MSE is 25.",
        [chunk],
        llm_client=mock_llm,  # type: ignore[arg-type]
    )
    assert res.is_calculation is True
    assert res.numeric_result == 5.0
    assert res.source_page == 18
    assert len(mock_llm.calls) == 1

    # Fallback rejects expressions smuggling ungrounded constants absent from the chunk.
    hallucinating_llm = MockLLMClient(
        responses=[
            json.dumps(
                {
                    "can_compute": True,
                    "formula_name": "Invented House Model",
                    "formula_display": "40 + 2.1 * area - 1.5 * age",
                    "expression": "40 + 2.1 * area - 1.5 * age",
                    "variables": {"area": 70.0, "age": 5.0},
                    "unit": "thousand dollars",
                    "source_chunk_index": 1,
                }
            )
        ]
    )
    rejected = detect_and_compute(
        "House-price model: 70 m^2, 5 years old. Price?",
        [chunk],
        llm_client=hallucinating_llm,  # type: ignore[arg-type]
    )
    assert rejected.is_calculation is False


def test_additional_math_detectors_full_coverage() -> None:
    # Full confusion matrix counts across all five classification metrics.
    cm_res = detect_and_compute(
        "Given TP = 80, FP = 40, FN = 20, and TN = 9860, calculate precision, recall, F1, accuracy, and specificity.",
        [_chunk_page26_confusion()],
    )
    assert cm_res.is_calculation is True
    assert "precision = 0.6667" in cm_res.formatted_result
    assert "recall = 0.8000" in cm_res.formatted_result
    assert "f1 = 0.7273" in cm_res.formatted_result
    assert "accuracy = 0.9940" in cm_res.formatted_result
    assert "specificity = 0.9960" in cm_res.formatted_result

    # Precision-only when fraud worked example total count is NOT in retrieved chunks.
    table_only = _make_retrieved(
        chunk_id="p26_table_only",
        text="Table 5.3.2. Precision: TP / (TP + FP). Recall: TP / (TP + FN).",
        section="5.3 Measuring Classification Performance",
        page=26,
        chunk_type="table",
        label="Table 5.3.2",
    )
    prec_only = detect_and_compute(
        "A model flags 300 transactions, 95 of them fraudulent. Calculate its precision and recall.",
        [table_only],
    )
    assert prec_only.is_calculation is True
    assert "31.67%" in prec_only.formatted_result
    assert "recall" not in prec_only.formatted_result

    # Direct F1 from precision and recall.
    f1_res = detect_and_compute(
        "Compute F1 when precision = 0.8 and recall = 0.6.",
        [table_only],
    )
    assert f1_res.is_calculation is True
    assert f1_res.numeric_result is not None
    assert math.isclose(f1_res.numeric_result, 2 * 0.8 * 0.6 / 1.4, rel_tol=1e-6)

    # Direct Bayes formula inputs.
    direct_bayes = detect_and_compute(
        "Using Bayes' theorem with P(E|H) = 0.8, P(H) = 0.2, and P(E) = 0.4, compute posterior.",
        [_chunk_page11_bayes()],
    )
    assert direct_bayes.is_calculation is True
    assert direct_bayes.numeric_result is not None
    assert math.isclose(direct_bayes.numeric_result, 0.4, rel_tol=1e-9)

    # Odds and log-odds from probability.
    odds_res = detect_and_compute(
        "Compute the odds and log-odds for probability 0.75.",
        [_chunk_page20_sigmoid()],
    )
    assert odds_res.is_calculation is True
    assert "odds = 3.0000" in odds_res.formatted_result
    assert f"{math.log(3.0):.4f}" in odds_res.formatted_result

    # General univariate linear model Eq. 3.1.1.
    eq311_chunk = _make_retrieved(
        chunk_id="p15_eq311",
        text="Equation 3.1.1: predicted value = intercept + weight * feature.",
        section="3.1 The Linear Model",
        page=15,
        chunk_type="formula",
        label="Eq. 3.1.1",
    )
    uni_res = detect_and_compute(
        "Predict the value for intercept = 10, weight = 2.5, and feature x = 4.",
        [eq311_chunk],
    )
    assert uni_res.is_calculation is True
    assert uni_res.numeric_result == 20.0


# ---------------------------------------------------------------------------
# 4. GroundedSynthesizer End-to-End Scenarios
# ---------------------------------------------------------------------------


def test_synthesizer_table_a11_slow_algorithms() -> None:
    mock_llm = MockLLMClient(
        responses=[
            json.dumps(
                {
                    "answerable": True,
                    "answer": (
                        "Table A.1.1 lists k-nearest neighbours and Kernel SVM as algorithms "
                        "whose scaling to big data is slow."
                    ),
                    "cited_chunk_indices": [1],
                }
            )
        ]
    )
    synthesizer = GroundedSynthesizer(mock_llm)  # type: ignore[arg-type]
    result = synthesizer.synthesize(
        "Which algorithms scale slowly to big data according to Table A.1.1?",
        [_chunk_table_a11()],
        retrieval_ms=12.4,
    )
    assert isinstance(result, SynthesisResult)
    assert isinstance(result.response, AskResponse)
    assert "k-nearest neighbours" in result.response.answer
    assert "Kernel SVM" in result.response.answer
    assert len(result.response.sources) == 1
    assert result.response.sources[0] == SourceItem(
        section="A.1 Algorithm Selection Guide",
        page=47,
        type="table",
        label="Table A.1.1",
    )
    assert result.metrics.retrieval_ms == 12.4
    assert result.metrics.used_math_engine is False


def test_synthesizer_figure_711_loan_tree_rejection() -> None:
    mock_llm = MockLLMClient(
        responses=[
            json.dumps(
                {
                    "answerable": True,
                    "answer": (
                        "Figure 7.1.1 rejects a loan application when income is not above 40k "
                        "and the applicant has no guarantor, or when income is above 40k and "
                        "the debt ratio exceeds 0.45."
                    ),
                    "cited_chunk_indices": [1],
                }
            )
        ]
    )
    synthesizer = GroundedSynthesizer(mock_llm)  # type: ignore[arg-type]
    result = synthesizer.synthesize(
        "Under what conditions does the loan decision tree in Figure 7.1.1 reject an applicant?",
        [_chunk_figure_711()],
    )
    assert "reject" in result.response.answer.lower()
    assert "0.45" in result.response.answer
    assert result.response.sources[0].label == "Figure 7.1.1"
    assert result.response.sources[0].page == 33
    assert result.response.sources[0].type == "figure"


def test_synthesizer_house_price_preserves_exact_python_result_even_if_llm_corrupts() -> None:
    # Simulate a weak local model corrupting $179,500 into $185,000.
    corrupted_llm = MockLLMClient(
        responses=[
            json.dumps(
                {
                    "answerable": True,
                    "answer": "The predicted price is $185,000.",
                    "cited_chunk_indices": [1],
                }
            )
        ]
    )
    synthesizer = GroundedSynthesizer(corrupted_llm)  # type: ignore[arg-type]
    result = synthesizer.synthesize(
        "House-price model: 70 m^2, 5 years old. Price?",
        [_chunk_page16_house_price()],
    )
    assert "$179,500" in result.response.answer
    assert "179.5" in result.response.answer
    assert "$185,000" not in result.response.answer
    assert result.metrics.used_math_engine is True
    assert result.math_detail is not None
    assert result.math_detail.numeric_result == 179500.0
    assert result.response.sources[0].page == 16
    assert "VERIFIED PYTHON COMPUTATION" in corrupted_llm.calls[0]["user_prompt"]


def test_synthesizer_table_351_ridge_false_premise_correction() -> None:
    mock_llm = MockLLMClient(
        responses=[
            json.dumps(
                {
                    "answerable": True,
                    "answer": (
                        "No. Table 3.5.1 states that ridge regression does not set weights "
                        "exactly to zero. Lasso regression sets weights exactly to zero and "
                        "performs feature selection."
                    ),
                    "cited_chunk_indices": [1],
                }
            )
        ]
    )
    synthesizer = GroundedSynthesizer(mock_llm)  # type: ignore[arg-type]
    result = synthesizer.synthesize(
        "Why does ridge regression set feature weights to exactly zero?",
        [_chunk_table_351()],
    )
    assert result.response.answer.startswith("No.")
    assert "Table 3.5.1" in result.response.answer
    assert "Lasso" in result.response.answer
    assert result.response.sources[0].label == "Table 3.5.1"
    assert result.response.sources[0].page == 18


def test_synthesizer_out_of_book_refusals_return_empty_sources() -> None:
    mock_llm = MockLLMClient()
    synthesizer = GroundedSynthesizer(mock_llm)  # type: ignore[arg-type]

    # 1) Empty chunks.
    res_empty = synthesizer.synthesize("What is regularisation?", [])
    assert res_empty.response.answer == REFUSAL_ANSWER
    assert res_empty.response.sources == []
    assert len(mock_llm.calls) == 0

    # 2) Low dense and low BM25 scores.
    low_score_chunk = _make_retrieved(
        chunk_id="low_chunk",
        text="Linear regression predicts a continuous target.",
        section="3.1 The Linear Model",
        page=15,
        dense_score=0.28,
        bm25_score=0.7,
        rrf_score=0.01,
    )
    res_low = synthesizer.synthesize("Explain planetary orbital mechanics.", [low_score_chunk])
    assert res_low.response.answer == REFUSAL_ANSWER
    assert res_low.response.sources == []
    assert len(mock_llm.calls) == 0

    # 3) Explicit out-of-scope topic (LoRA / Kubernetes / diffusion models).
    res_oos = synthesizer.synthesize(
        "How does LoRA fine-tuning work on diffusion models in Kubernetes?",
        [_chunk_table_a11()],
    )
    assert res_oos.response.answer == REFUSAL_ANSWER
    assert res_oos.response.sources == []
    assert len(mock_llm.calls) == 0

    # 4) LLM marks question unanswerable.
    mock_refusal_llm = MockLLMClient(
        responses=[
            json.dumps(
                {
                    "answerable": False,
                    "answer": "Machine Learning Essentials does not cover this topic.",
                    "cited_chunk_indices": [1],
                }
            )
        ]
    )
    synth_refusal = GroundedSynthesizer(mock_refusal_llm)  # type: ignore[arg-type]
    res_llm_refusal = synth_refusal.synthesize(
        "What is the capital city of Mars?",
        [_chunk_table_a11()],
    )
    assert res_llm_refusal.response.answer == REFUSAL_ANSWER
    assert res_llm_refusal.response.sources == []


def test_synthesizer_enforces_zero_em_dashes_and_third_person_style() -> None:
    leaky_answer = (
        "Furthermore, we can see that Table 3.5.1 \u2014 on page 18 \u2014 shows "
        "that your ridge model shrinks weights smoothly, while our lasso model "
        "sets weights to zero."
    )
    mock_llm = MockLLMClient(
        responses=[
            json.dumps(
                {
                    "answerable": True,
                    "answer": leaky_answer,
                    "cited_chunk_indices": [1, 1],
                }
            )
        ]
    )
    synthesizer = GroundedSynthesizer(mock_llm)  # type: ignore[arg-type]
    result = synthesizer.synthesize(
        "Compare ridge and lasso in Table 3.5.1.",
        [_chunk_table_351()],
    )
    answer = result.response.answer
    assert "\u2014" not in answer
    assert not re.search(r"\b(I|we|our|us|my|you|your|yours)\b", answer, re.IGNORECASE)
    assert "Table 3.5.1" in answer
    # Duplicate citation index [1, 1] must be deduplicated.
    assert len(result.response.sources) == 1


def test_owned_modules_contain_zero_raw_em_dashes() -> None:
    for rel_path in ("app/llm.py", "app/math_engine.py", "app/synthesizer.py"):
        content = (PROJECT_ROOT / rel_path).read_text(encoding="utf-8")
        assert "\u2014" not in content, f"Raw em-dash found in {rel_path}."
