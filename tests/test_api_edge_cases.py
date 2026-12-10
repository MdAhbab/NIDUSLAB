"""Edge-case validation, error mapping, and schema compliance tests for the FastAPI service."""

from __future__ import annotations

import logging
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings, get_settings
from app.contracts import (
    EXPECTED_FIGURE_LABELS,
    EXPECTED_TABLE_LABELS,
    AskResponse,
    SourceItem,
    SynthesisMetrics,
    SynthesisResult,
)
from app.main import (
    LLMConfigurationError,
    LLMProviderError,
    LLMTimeoutError,
    ServiceRuntime,
    bootstrap_runtime,
    create_app,
    inspect_pdf,
)

_VALID_SOURCE_TYPES = frozenset({"text", "table", "figure", "formula"})
_VALID_BOOK_LABELS = frozenset(EXPECTED_TABLE_LABELS) | frozenset(EXPECTED_FIGURE_LABELS)
_PERSONAL_PRONOUN_PATTERN = re.compile(r"\b(I|we|our|us|my|you|your|yours)\b", re.IGNORECASE)


class _StubRetriever:
    """Deterministic stub retriever that records calls and returns canned chunks."""

    def __init__(self, chunks: list[dict[str, Any]] | None = None) -> None:
        self.chunks = chunks or [{"chunk_id": "stub-1"}]
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, question: str, top_k: int = 6) -> list[dict[str, Any]]:
        """Record retrieval arguments and return configured chunk stubs."""
        self.calls.append((question, top_k))
        return list(self.chunks)


class _StubSynthesizer:
    """Deterministic stub synthesizer returning a preset result or raising an error."""

    def __init__(
        self,
        result: SynthesisResult | None = None,
        error: Exception | None = None,
    ) -> None:
        self._result = result
        self._error = error
        self.received_questions: list[str] = []

    def synthesize(
        self, question: str, retrieved_chunks: list[Any]
    ) -> SynthesisResult:
        """Record the incoming question and return the configured outcome."""
        self.received_questions.append(question)
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return self._result


def _default_synthesis_result(
    *,
    answer: str = "Principal component analysis projects high-dimensional data onto orthogonal axes.",
    sources: list[SourceItem] | None = None,
    used_math_engine: bool = False,
    provider: str = "gemini",
    model: str = "gemini-2.5-flash",
) -> SynthesisResult:
    """Build a valid SynthesisResult fixture for FastAPI endpoint tests."""
    resolved_sources = (
        [
            SourceItem(
                section="9.3 Dimensionality Reduction",
                page=44,
                type="text",
                label="",
            )
        ]
        if sources is None
        else sources
    )
    return SynthesisResult(
        response=AskResponse(answer=answer, sources=resolved_sources),
        metrics=SynthesisMetrics(
            provider=provider,
            model=model,
            latency_ms=84.25,
            retrieval_ms=11.5,
            llm_ms=72.75,
            prompt_tokens=340,
            completion_tokens=28,
            estimated_cost_usd=0.000068,
            used_math_engine=used_math_engine,
        ),
    )


def _build_runtime(
    *,
    settings: Settings | None = None,
    synthesizer: Any = None,
    retriever: Any = None,
    pdf_exists: bool = True,
    pdf_readable: bool = True,
    pdf_pages: int = 48,
    index_ready: bool | None = True,
    chunks_indexed: int = 240,
) -> ServiceRuntime:
    """Construct an isolated ServiceRuntime for deterministic dependency injection."""
    active_settings = settings or get_settings()
    return ServiceRuntime(
        settings=active_settings,
        pdf_exists=pdf_exists,
        pdf_readable=pdf_readable,
        pdf_pages=pdf_pages,
        index_ready=index_ready,
        chunks_indexed=chunks_indexed,
        llm_provider="gemini",
        llm_model="gemini-2.5-flash",
        retriever=retriever if retriever is not None else _StubRetriever(),
        synthesizer=synthesizer,
    )


def _assert_clean_third_person_detail(detail: Any) -> None:
    """Verify an HTTP error detail uses third-person prose without em-dashes."""
    assert isinstance(detail, str)
    assert detail.strip() != ""
    assert "\u2014" not in detail
    assert _PERSONAL_PRONOUN_PATTERN.search(detail) is None


def _assert_strict_ask_payload_schema(
    body: dict[str, Any], *, expect_empty_sources: bool = False
) -> None:
    """Validate exact JSON keys, types, page bounds, and book labels on POST /ask."""
    assert set(body.keys()) == {"answer", "sources"}
    assert isinstance(body["answer"], str)
    assert body["answer"].strip() != ""
    assert "\u2014" not in body["answer"]
    assert isinstance(body["sources"], list)

    if expect_empty_sources:
        assert body["sources"] == []
        return

    assert len(body["sources"]) >= 1
    for item in body["sources"]:
        assert isinstance(item, dict)
        assert set(item.keys()) == {"section", "page", "type", "label"}
        assert isinstance(item["section"], str) and item["section"].strip() != ""
        assert type(item["page"]) is int
        assert 1 <= item["page"] <= 48
        assert item["type"] in _VALID_SOURCE_TYPES
        assert isinstance(item["label"], str)
        assert item["label"] == "" or item["label"] in _VALID_BOOK_LABELS


def _make_isolated_settings(tmp_path: Path, pdf_path: Path) -> Settings:
    """Create isolated settings pointing at a temporary directory and custom PDF path."""
    base = get_settings()
    data_dir = tmp_path / "data"
    return replace(
        base,
        pdf_path=pdf_path,
        data_dir=data_dir,
        index_dir=data_dir / "index",
        figures_dir=data_dir / "figures",
        tables_dir=data_dir / "tables",
        extracted_pages_path=data_dir / "extracted_pages.json",
        tables_json_path=data_dir / "tables.json",
        figure_descriptions_path=data_dir / "figure_descriptions.json",
        chunks_json_path=data_dir / "chunks.json",
        llm_provider="ollama",
        gemini_api_key="",
        groq_api_key="",
    )


def test_rejects_empty_string_question() -> None:
    """POST /ask rejects an empty question string with HTTP 422."""
    synthesizer = _StubSynthesizer(result=_default_synthesis_result())
    app = create_app(runtime=_build_runtime(synthesizer=synthesizer))

    with TestClient(app) as client:
        response = client.post("/ask", json={"question": ""})

    assert response.status_code == 422
    assert synthesizer.received_questions == []


@pytest.mark.parametrize("raw_question", ["   ", "\t\n  ", " \r\n\t "])
def test_rejects_whitespace_only_questions(raw_question: str) -> None:
    """POST /ask rejects whitespace-only question strings with HTTP 422."""
    synthesizer = _StubSynthesizer(result=_default_synthesis_result())
    app = create_app(runtime=_build_runtime(synthesizer=synthesizer))

    with TestClient(app) as client:
        response = client.post("/ask", json={"question": raw_question})

    assert response.status_code == 422
    assert synthesizer.received_questions == []


@pytest.mark.parametrize("payload", [{}, {"question": None}])
def test_rejects_missing_and_null_question_key(payload: dict[str, Any]) -> None:
    """POST /ask rejects missing and null question keys with HTTP 422."""
    synthesizer = _StubSynthesizer(result=_default_synthesis_result())
    app = create_app(runtime=_build_runtime(synthesizer=synthesizer))

    with TestClient(app) as client:
        response = client.post("/ask", json=payload)

    assert response.status_code == 422
    assert synthesizer.received_questions == []


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "What is PCA?", "extra": 1},
        {"question": "What is PCA?", "top_k": 5},
    ],
)
def test_rejects_unexpected_extra_json_keys(payload: dict[str, Any]) -> None:
    """POST /ask forbids unexpected JSON keys and returns HTTP 422."""
    synthesizer = _StubSynthesizer(result=_default_synthesis_result())
    app = create_app(runtime=_build_runtime(synthesizer=synthesizer))

    with TestClient(app) as client:
        response = client.post("/ask", json=payload)

    assert response.status_code == 422
    assert synthesizer.received_questions == []


@pytest.mark.parametrize(
    "bad_value",
    [123, 45.6, True, ["list"], {"nested": "obj"}],
)
def test_rejects_non_string_question_types(bad_value: Any) -> None:
    """POST /ask rejects non-string question field types with HTTP 422."""
    synthesizer = _StubSynthesizer(result=_default_synthesis_result())
    app = create_app(runtime=_build_runtime(synthesizer=synthesizer))

    with TestClient(app) as client:
        response = client.post("/ask", json={"question": bad_value})

    assert response.status_code == 422
    assert synthesizer.received_questions == []


def test_rejects_oversized_question_and_accepts_boundary_length() -> None:
    """POST /ask rejects 2001-character input with HTTP 422 and accepts 2000 characters."""
    synthesizer = _StubSynthesizer(result=_default_synthesis_result())
    app = create_app(runtime=_build_runtime(synthesizer=synthesizer))

    with TestClient(app) as client:
        oversized_resp = client.post("/ask", json={"question": "a" * 2001})
        assert oversized_resp.status_code == 422
        assert synthesizer.received_questions == []

        boundary_question = "a" * 2000
        boundary_resp = client.post("/ask", json={"question": boundary_question})
        assert boundary_resp.status_code == 200
        _assert_strict_ask_payload_schema(boundary_resp.json())
        assert synthesizer.received_questions == [boundary_question]

        padded_boundary_resp = client.post(
            "/ask", json={"question": f"  {boundary_question}  "}
        )
        assert padded_boundary_resp.status_code == 200
        assert synthesizer.received_questions[-1] == boundary_question


@pytest.mark.parametrize(
    "raw_body",
    [
        b'{"question": "unterminated',
        b"not valid json",
        b"",
        b'{"question": "What is PCA?",}',
    ],
)
def test_rejects_malformed_json_request_body(raw_body: bytes) -> None:
    """POST /ask rejects malformed JSON request bodies with HTTP 422."""
    synthesizer = _StubSynthesizer(result=_default_synthesis_result())
    app = create_app(runtime=_build_runtime(synthesizer=synthesizer))

    with TestClient(app) as client:
        response = client.post(
            "/ask",
            content=raw_body,
            headers={"Content-Type": "application/json"},
        )

    assert response.status_code == 422
    assert synthesizer.received_questions == []


def test_simulated_llm_timeout_returns_504_with_clean_third_person_detail() -> None:
    """Simulated LLMTimeoutError maps to HTTP 504 with third-person detail."""
    leaked_secret = "AIzaSyTimeoutSecretToken12345678901234"
    synthesizer = _StubSynthesizer(
        error=LLMTimeoutError(f"Request timed out with token {leaked_secret}")
    )
    app = create_app(runtime=_build_runtime(synthesizer=synthesizer))

    with TestClient(app) as client:
        response = client.post("/ask", json={"question": "What is cross-validation?"})

    assert response.status_code == 504
    body = response.json()
    assert set(body.keys()) == {"detail"}
    _assert_clean_third_person_detail(body["detail"])
    assert leaked_secret not in response.text


def test_simulated_llm_provider_error_returns_502_without_credential_leakage(
    caplog: Any,
) -> None:
    """Simulated LLMProviderError maps to HTTP 502 with zero credential leakage."""
    fake_gemini_key = "AIzaSyFakeGeminiCredential12345678901"
    fake_groq_key = "gsk_FakeGroqCredential123456789012345"
    secret_settings = replace(
        get_settings(),
        gemini_api_key=fake_gemini_key,
        groq_api_key=fake_groq_key,
    )
    synthesizer = _StubSynthesizer(
        error=LLMProviderError(
            f"Upstream failure Bearer {fake_groq_key} api_key={fake_gemini_key}"
        )
    )
    app = create_app(
        runtime=_build_runtime(settings=secret_settings, synthesizer=synthesizer),
        settings=secret_settings,
    )

    caplog.set_level(logging.INFO, logger="app.api")
    with TestClient(app) as client:
        response = client.post("/ask", json={"question": "What is gradient descent?"})

    assert response.status_code == 502
    body = response.json()
    assert set(body.keys()) == {"detail"}
    _assert_clean_third_person_detail(body["detail"])
    assert fake_gemini_key not in response.text
    assert fake_groq_key not in response.text
    for record in caplog.records:
        assert fake_gemini_key not in record.message
        assert fake_groq_key not in record.message


def test_simulated_llm_configuration_error_returns_503() -> None:
    """Simulated LLMConfigurationError maps to HTTP 503 with third-person detail."""
    leaked_secret = "gsk_FakeConfigCredential9876543210987"
    synthesizer = _StubSynthesizer(
        error=LLMConfigurationError(f"Invalid provider key {leaked_secret}")
    )
    app = create_app(runtime=_build_runtime(synthesizer=synthesizer))

    with TestClient(app) as client:
        response = client.post("/ask", json={"question": "What is overfitting?"})

    assert response.status_code == 503
    body = response.json()
    assert set(body.keys()) == {"detail"}
    _assert_clean_third_person_detail(body["detail"])
    assert leaked_secret not in response.text


@pytest.mark.parametrize(
    ("mode", "expected_exists"),
    [
        ("missing", False),
        ("corrupt", True),
        ("empty", True),
    ],
)
def test_unreadable_missing_or_corrupt_pdf_degrades_health_and_returns_503(
    tmp_path: Path, mode: str, expected_exists: bool
) -> None:
    """Missing, corrupt, and empty PDFs start cleanly, degrade health, and return HTTP 503."""
    pdf_path = tmp_path / f"{mode}.pdf"
    if mode == "corrupt":
        pdf_path.write_bytes(b"%PDF-corrupt-unreadable-stream")
    elif mode == "empty":
        pdf_path.write_bytes(b"")

    isolated_settings = _make_isolated_settings(tmp_path, pdf_path)
    runtime = bootstrap_runtime(isolated_settings)

    assert runtime.pdf_exists is expected_exists
    assert runtime.pdf_readable is False
    assert runtime.pdf_pages == 0
    assert runtime.index_ready is False

    app = create_app(runtime=runtime, settings=isolated_settings)
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_body = health_resp.json()
        assert health_body["status"] == "degraded"
        assert health_body["pdf_exists"] is expected_exists
        assert health_body["pdf_readable"] is False
        assert health_body["pdf_pages"] == 0

        ask_resp = client.post("/ask", json={"question": "What is ridge regression?"})
        assert ask_resp.status_code == 503
        ask_body = ask_resp.json()
        assert set(ask_body.keys()) == {"detail"}
        _assert_clean_third_person_detail(ask_body["detail"])


def test_strict_response_schema_abstention_and_telemetry_headers() -> None:
    """POST /ask enforces strict JSON schema, valid sources, abstentions, and telemetry headers."""
    multi_source_result = _default_synthesis_result(
        answer=(
            "Table A.1.1 lists k-NN as slow \u2014 while Figure 7.1.1 shows loan splits "
            "and Equation 4.1.1 defines the sigmoid."
        ),
        sources=[
            SourceItem(section="1.1 Defining Machine Learning", page=1, type="text", label=""),
            SourceItem(
                section="A.1 Algorithm Selection Guide",
                page=47,
                type="table",
                label="Table A.1.1",
            ),
            SourceItem(
                section="7.1 Decision Trees",
                page=33,
                type="figure",
                label="Figure 7.1.1",
            ),
            SourceItem(
                section="4.1 Logistic Regression",
                page=20,
                type="formula",
                label="",
            ),
        ],
        used_math_engine=False,
        provider="gemini",
        model="gemini-2.5-flash",
    )
    app = create_app(
        runtime=_build_runtime(synthesizer=_StubSynthesizer(result=multi_source_result))
    )

    with TestClient(app) as client:
        response = client.post(
            "/ask", json={"question": "Summarize scaling, loan trees, and sigmoid."}
        )
        assert response.status_code == 200
        body = response.json()
        _assert_strict_ask_payload_schema(body, expect_empty_sources=False)
        assert len(body["sources"]) == 4
        assert response.headers["X-Latency-Ms"] == "84.25"
        assert response.headers["X-LLM-Provider"] == "gemini"
        assert response.headers["X-Math-Engine-Used"] == "false"
        assert "X-LLM-Model" in response.headers
        assert "X-Retrieval-Latency-Ms" in response.headers
        assert "X-LLM-Latency-Ms" in response.headers

        math_result = _default_synthesis_result(
            answer="Predicted price equals $179,500 using 40 + 2.1 * 70 - 1.5 * 5.",
            sources=[
                SourceItem(
                    section="3.2 Fitting by Least Squares",
                    page=16,
                    type="text",
                    label="",
                )
            ],
            used_math_engine=True,
            provider="groq",
            model="llama-3.3-70b-versatile",
        )
        app.state.runtime = _build_runtime(
            synthesizer=_StubSynthesizer(result=math_result)
        )
        math_resp = client.post(
            "/ask", json={"question": "House-price model: 70 m^2, 5 years old. Price?"}
        )
        assert math_resp.status_code == 200
        _assert_strict_ask_payload_schema(math_resp.json(), expect_empty_sources=False)
        assert math_resp.headers["X-Math-Engine-Used"] == "true"
        assert math_resp.headers["X-LLM-Provider"] == "groq"

        abstention_result = _default_synthesis_result(
            answer="Machine Learning Essentials does not cover Kubernetes pod scheduling.",
            sources=[],
            used_math_engine=False,
            provider="gemini",
            model="gemini-2.5-flash",
        )
        app.state.runtime = _build_runtime(
            synthesizer=_StubSynthesizer(result=abstention_result)
        )
        abstain_resp = client.post(
            "/ask", json={"question": "How does Kubernetes schedule pods?"}
        )
        assert abstain_resp.status_code == 200
        _assert_strict_ask_payload_schema(abstain_resp.json(), expect_empty_sources=True)
        assert abstain_resp.headers["X-Latency-Ms"] == "84.25"
        assert abstain_resp.headers["X-LLM-Provider"] == "gemini"
        assert abstain_resp.headers["X-Math-Engine-Used"] == "false"


def test_pydantic_contracts_enforce_page_bounds_and_forbid_extra_fields() -> None:
    """SourceItem and AskResponse reject invalid pages, unknown types, and extra fields."""
    with pytest.raises(ValidationError):
        SourceItem(section="1.1 Defining Machine Learning", page=0, type="text", label="")

    with pytest.raises(ValidationError):
        SourceItem(section="A.4 Further Reading", page=49, type="text", label="")

    with pytest.raises(ValidationError):
        SourceItem.model_validate(
            {
                "section": "1.1 Defining Machine Learning",
                "page": 3,
                "type": "audio",
                "label": "",
            }
        )

    with pytest.raises(ValidationError):
        SourceItem.model_validate(
            {
                "section": "1.1 Defining Machine Learning",
                "page": 3,
                "type": "text",
                "label": "",
                "extra_key": "forbidden",
            }
        )

    with pytest.raises(ValidationError):
        AskResponse.model_validate(
            {
                "answer": "Valid answer.",
                "sources": [],
                "latency_ms": 10.0,
            }
        )


def test_live_service_runtime_injection_reports_real_pdf_diagnostics() -> None:
    """ServiceRuntime dependency injection pairs real textbook diagnostics with strict /ask."""
    settings = get_settings()
    pdf_exists, pdf_readable, pdf_pages = inspect_pdf(settings.pdf_path)
    assert pdf_exists is True
    assert pdf_readable is True
    assert pdf_pages == 48

    runtime = _build_runtime(
        settings=settings,
        synthesizer=_StubSynthesizer(result=_default_synthesis_result()),
        pdf_exists=pdf_exists,
        pdf_readable=pdf_readable,
        pdf_pages=pdf_pages,
    )
    app = create_app(runtime=runtime, settings=settings)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["pdf_pages"] == 48

        ask_resp = client.post("/ask", json={"question": "What is PCA?"})
        assert ask_resp.status_code == 200
        _assert_strict_ask_payload_schema(ask_resp.json(), expect_empty_sources=False)
