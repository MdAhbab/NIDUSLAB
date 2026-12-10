"""Automated tests for FastAPI routes, error handling, telemetry, and web assets."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.config import PROJECT_ROOT, Settings, get_settings
from app.contracts import (
    AskResponse,
    FigureRecord,
    SourceItem,
    SynthesisMetrics,
    SynthesisResult,
    TableRecord,
)
from app.main import (
    LLMConfigurationError,
    LLMProviderError,
    LLMTimeoutError,
    ServiceRuntime,
    bootstrap_runtime,
    create_app,
    inspect_pdf,
    redact_secrets,
)


class _StubRetriever:
    """Deterministic stub retriever returning canned chunks for API testing."""

    def __init__(self, chunks: list[dict[str, Any]] | None = None) -> None:
        self.chunks = chunks or [{"chunk_id": "c1"}]
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, question: str, top_k: int = 6) -> list[dict[str, Any]]:
        self.calls.append((question, top_k))
        return list(self.chunks)


class _StubSynthesizer:
    """Deterministic stub synthesizer returning configured results or errors."""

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
        self.received_questions.append(question)
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return self._result


def _sample_visuals() -> dict[str, TableRecord | FigureRecord]:
    """Create sample figure and table records matching textbook contracts."""
    figure = FigureRecord(
        label="Figure 7.1.1",
        caption="A simple decision tree for loan approval.",
        section="7.1 Decision Trees",
        page=33,
        image_path="data/figures/figure_7_1_1.png",
        extracted_labels=["Income > $50k?", "Credit Score > 680?", "Approve", "Reject"],
        description="Root splits on Income > $50k and lower branch tests Credit Score > 680.",
    )
    table = TableRecord(
        label="Table A.1.1",
        caption="Algorithm selection comparison across scaling and interpretability.",
        section="A.1 Algorithm Selection Guide",
        page=45,
        columns=["Algorithm", "Scales Well", "Interpretable"],
        rows=[
            {
                "Algorithm": "k-NN",
                "Scales Well": "Slow",
                "Interpretable": "Moderate",
            },
            {
                "Algorithm": "SVM (RBF)",
                "Scales Well": "Slow",
                "Interpretable": "Low",
            },
        ],
        raw_grid=[
            ["Algorithm", "Scales Well", "Interpretable"],
            ["k-NN", "Slow", "Moderate"],
            ["SVM (RBF)", "Slow", "Low"],
        ],
        markdown="| Algorithm | Scales Well | Interpretable |\n| --- | --- | --- |",
        preview_image="data/tables/table_a_1_1.png",
    )
    return {
        "Figure 7.1.1": figure,
        "Table A.1.1": table,
    }


def _make_runtime(
    *,
    synthesizer: Any = None,
    retriever: Any = None,
    pdf_exists: bool = True,
    pdf_readable: bool = True,
    pdf_pages: int = 48,
    index_ready: bool | None = True,
    chunks_indexed: int = 120,
) -> ServiceRuntime:
    """Construct an isolated ServiceRuntime for deterministic FastAPI testing."""
    return ServiceRuntime(
        settings=get_settings(),
        pdf_exists=pdf_exists,
        pdf_readable=pdf_readable,
        pdf_pages=pdf_pages,
        index_ready=index_ready,
        chunks_indexed=chunks_indexed,
        llm_provider="gemini",
        llm_model="gemini-2.5-flash",
        retriever=retriever if retriever is not None else _StubRetriever(),
        synthesizer=synthesizer,
        visuals_catalog=_sample_visuals(),
    )


def test_post_ask_valid_contract_headers_and_structured_log(caplog: Any) -> None:
    """POST /ask returns exact 2-key JSON, 4-key sources, telemetry headers, and JSON logs."""
    synthesis_result = SynthesisResult(
        response=AskResponse(
            answer="The applicant is approved \u2014 following the lower income branch to Credit Score > 680.",
            sources=[
                SourceItem(
                    section="7.1 Decision Trees",
                    page=33,
                    type="figure",
                    label="Figure 7.1.1",
                )
            ],
        ),
        metrics=SynthesisMetrics(
            provider="gemini",
            model="gemini-2.5-flash",
            latency_ms=142.5,
            retrieval_ms=18.25,
            llm_ms=124.25,
            prompt_tokens=612,
            completion_tokens=48,
            estimated_cost_usd=0.000185,
            used_math_engine=False,
        ),
    )
    retriever = _StubRetriever()
    synthesizer = _StubSynthesizer(result=synthesis_result)
    runtime = _make_runtime(retriever=retriever, synthesizer=synthesizer)
    app = create_app(runtime=runtime)

    caplog.set_level(logging.INFO, logger="app.api")
    with TestClient(app) as client:
        response = client.post(
            "/ask",
            json={
                "question": "In Figure 7.1.1, what happens for income $45k and credit score 700?"
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"answer", "sources"}
    assert "\u2014" not in body["answer"]
    assert len(body["sources"]) == 1
    assert set(body["sources"][0].keys()) == {"section", "page", "type", "label"}
    assert body["sources"][0] == {
        "section": "7.1 Decision Trees",
        "page": 33,
        "type": "figure",
        "label": "Figure 7.1.1",
    }

    assert response.headers["X-Latency-Ms"] == "142.50"
    assert response.headers["X-Retrieval-Latency-Ms"] == "18.25"
    assert response.headers["X-LLM-Latency-Ms"] == "124.25"
    assert response.headers["X-LLM-Provider"] == "gemini"
    assert response.headers["X-LLM-Model"] == "gemini-2.5-flash"
    assert response.headers["X-Prompt-Tokens"] == "612"
    assert response.headers["X-Completion-Tokens"] == "48"
    assert response.headers["X-Estimated-Cost-USD"] == "0.000185"
    assert response.headers["X-Math-Engine-Used"] == "false"

    log_records = [
        json.loads(record.message)
        for record in caplog.records
        if record.name == "app.api"
    ]
    completed_logs = [entry for entry in log_records if entry.get("event") == "ask_completed"]
    assert len(completed_logs) == 1
    assert completed_logs[0]["provider"] == "gemini"
    assert completed_logs[0]["prompt_tokens"] == 612
    assert completed_logs[0]["completion_tokens"] == 48
    assert completed_logs[0]["source_count"] == 1


def test_post_ask_math_engine_header_true() -> None:
    """POST /ask sets X-Math-Engine-Used to true when math verification executes."""
    synthesis_result = SynthesisResult(
        response=AskResponse(
            answer="Predicted price equals $380,000 using 50,000 + 150 * 2,200.",
            sources=[
                SourceItem(
                    section="3.1 The Linear Model",
                    page=16,
                    type="formula",
                    label="Worked Example",
                )
            ],
        ),
        metrics=SynthesisMetrics(
            provider="groq",
            model="llama-3.3-70b-versatile",
            latency_ms=89.0,
            retrieval_ms=11.0,
            llm_ms=78.0,
            prompt_tokens=420,
            completion_tokens=35,
            estimated_cost_usd=0.000112,
            used_math_engine=True,
        ),
    )
    app = create_app(runtime=_make_runtime(synthesizer=_StubSynthesizer(result=synthesis_result)))

    with TestClient(app) as client:
        response = client.post(
            "/ask",
            json={"question": "What is the predicted price for a 2200 sq ft house on page 16?"},
        )

    assert response.status_code == 200
    assert set(response.json().keys()) == {"answer", "sources"}
    assert response.headers["X-Math-Engine-Used"] == "true"
    assert response.headers["X-LLM-Provider"] == "groq"


def test_post_ask_rejects_empty_whitespace_and_missing_question() -> None:
    """Empty, whitespace-only, missing, and extra-field payloads return HTTP 422."""
    synthesizer = _StubSynthesizer(
        result=SynthesisResult(
            response=AskResponse(answer="Unused.", sources=[]),
            metrics=SynthesisMetrics(),
        )
    )
    app = create_app(runtime=_make_runtime(synthesizer=synthesizer))

    with TestClient(app) as client:
        for payload in (
            {"question": ""},
            {"question": "   \t\n"},
            {},
            {"question": "Valid question?", "unexpected": True},
        ):
            response = client.post("/ask", json=payload)
            assert response.status_code == 422

    assert synthesizer.received_questions == []


def test_post_ask_maps_llm_errors_and_unreadable_pdf() -> None:
    """LLM timeout, provider, config, and missing PDF states return exact HTTP error codes."""
    app = create_app(runtime=_make_runtime(synthesizer=None, index_ready=False))

    with TestClient(app) as client:
        app.state.runtime = _make_runtime(
            synthesizer=_StubSynthesizer(error=LLMTimeoutError("Timed out after 30s"))
        )
        timeout_resp = client.post("/ask", json={"question": "What is ridge regression?"})
        assert timeout_resp.status_code == 504
        assert timeout_resp.json() == {"detail": "Language model request timed out."}

        app.state.runtime = _make_runtime(
            synthesizer=_StubSynthesizer(error=LLMProviderError("Upstream 500"))
        )
        provider_resp = client.post("/ask", json={"question": "What is ridge regression?"})
        assert provider_resp.status_code == 502
        assert provider_resp.json() == {
            "detail": "Language model provider returned an error."
        }

        app.state.runtime = _make_runtime(
            synthesizer=_StubSynthesizer(error=LLMConfigurationError("Missing API key"))
        )
        config_resp = client.post("/ask", json={"question": "What is ridge regression?"})
        assert config_resp.status_code == 503
        assert config_resp.json() == {
            "detail": "Language model provider configuration is incomplete."
        }

        app.state.runtime = _make_runtime(
            synthesizer=None,
            retriever=None,
            pdf_exists=False,
            pdf_readable=False,
            pdf_pages=0,
            index_ready=False,
            chunks_indexed=0,
        )
        pdf_resp = client.post("/ask", json={"question": "What is ridge regression?"})
        assert pdf_resp.status_code == 503
        assert pdf_resp.json() == {
            "detail": "Reference PDF file is missing or unreadable."
        }

        health_degraded = client.get("/health")
        assert health_degraded.status_code == 200
        assert health_degraded.json()["status"] == "degraded"
        assert health_degraded.json()["pdf_readable"] is False


def test_corrupt_pdf_bootstraps_without_crashing_server(tmp_path: Path) -> None:
    """A corrupt or unreadable PDF file degrades health cleanly without crashing startup."""
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"not a valid pdf header")

    exists, readable, pages = inspect_pdf(corrupt_pdf)
    assert exists is True
    assert readable is False
    assert pages == 0

    base = get_settings()
    isolated_settings = Settings(
        project_root=base.project_root,
        pdf_path=corrupt_pdf,
        data_dir=tmp_path / "data",
        index_dir=tmp_path / "data" / "index",
        figures_dir=tmp_path / "data" / "figures",
        tables_dir=tmp_path / "data" / "tables",
        extracted_pages_path=tmp_path / "data" / "extracted_pages.json",
        tables_json_path=tmp_path / "data" / "tables.json",
        figure_descriptions_path=tmp_path / "data" / "figure_descriptions.json",
        chunks_json_path=tmp_path / "data" / "chunks.json",
        embedding_model=base.embedding_model,
        llm_provider="ollama",
        gemini_api_key="",
        gemini_model=base.gemini_model,
        groq_api_key="",
        groq_model=base.groq_model,
        ollama_base_url=base.ollama_base_url,
        ollama_model=base.ollama_model,
        local_hf_model=base.local_hf_model,
        llm_timeout_seconds=base.llm_timeout_seconds,
        retrieval_top_k=base.retrieval_top_k,
        rrf_k=base.rrf_k,
        host=base.host,
        port=base.port,
    )
    runtime = bootstrap_runtime(isolated_settings)
    assert runtime.pdf_exists is True
    assert runtime.pdf_readable is False
    assert runtime.index_ready is False

    app = create_app(runtime=runtime, settings=isolated_settings)
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "degraded"
        assert health_resp.json()["pdf_exists"] is True
        assert health_resp.json()["pdf_readable"] is False

        ask_resp = client.post("/ask", json={"question": "What is overfitting?"})
        assert ask_resp.status_code == 503
        assert ask_resp.json() == {
            "detail": "Reference PDF file is missing or unreadable."
        }


def test_unexpected_exception_hides_traceback_and_secrets() -> None:
    """Unexpected internal errors return generic HTTP 500 without leaking secrets or tracebacks."""
    secret_token = "AIzaSyExampleSecretValue1234567890"
    app = create_app(
        runtime=_make_runtime(
            synthesizer=_StubSynthesizer(
                error=RuntimeError(f"Failure contacting endpoint with key {secret_token}")
            )
        )
    )

    with TestClient(app) as client:
        response = client.post("/ask", json={"question": "What is gradient descent?"})

    assert response.status_code == 500
    body_text = response.text
    assert secret_token not in body_text
    assert "Traceback" not in body_text
    assert response.json()["detail"] == "Internal server error occurred while processing the request."

    redacted = redact_secrets(f"Bearer {secret_token} api_key=abc123", get_settings())
    assert secret_token not in redacted
    assert "abc123" not in redacted


def test_get_health_returns_all_required_fields_and_updates_metrics() -> None:
    """GET /health returns readiness, index counts, and live latency and cost totals."""
    synthesis_result = SynthesisResult(
        response=AskResponse(
            answer="Ridge regression shrinks weights without setting them to exact zero.",
            sources=[
                SourceItem(
                    section="3.5 Regularisation",
                    page=21,
                    type="table",
                    label="Table 3.5.1",
                )
            ],
        ),
        metrics=SynthesisMetrics(
            provider="gemini",
            model="gemini-2.5-flash",
            latency_ms=100.0,
            retrieval_ms=12.0,
            llm_ms=88.0,
            prompt_tokens=300,
            completion_tokens=40,
            estimated_cost_usd=0.0002,
            used_math_engine=False,
        ),
    )
    runtime = _make_runtime(synthesizer=_StubSynthesizer(result=synthesis_result))
    app = create_app(runtime=runtime)

    expected_keys = {
        "status",
        "pdf_exists",
        "pdf_readable",
        "pdf_pages",
        "index_ready",
        "chunks_indexed",
        "tables_indexed",
        "figures_indexed",
        "llm_provider",
        "llm_model",
        "uptime_seconds",
        "total_queries",
        "avg_latency_ms",
        "total_estimated_cost_usd",
    }

    with TestClient(app) as client:
        initial = client.get("/health")
        assert initial.status_code == 200
        initial_data = initial.json()
        assert set(initial_data.keys()) == expected_keys
        assert initial_data["status"] == "ok"
        assert initial_data["pdf_pages"] == 48
        assert initial_data["tables_indexed"] == 1
        assert initial_data["figures_indexed"] == 1
        assert initial_data["total_queries"] == 0

        ask_resp = client.post("/ask", json={"question": "Explain Ridge regression."})
        assert ask_resp.status_code == 200

        after = client.get("/health")
        assert after.status_code == 200
        after_data = after.json()
        assert after_data["total_queries"] == 1
        assert after_data["avg_latency_ms"] == 100.0
        assert after_data["total_estimated_cost_usd"] == 0.0002


def test_visual_preview_endpoint_returns_figure_table_and_404() -> None:
    """GET /api/visuals/{label} returns structured figure and table preview payloads."""
    app = create_app(runtime=_make_runtime(synthesizer=None, index_ready=False))

    with TestClient(app) as client:
        fig_resp = client.get("/api/visuals/Figure 7.1.1")
        assert fig_resp.status_code == 200
        fig_data = fig_resp.json()
        assert fig_data["type"] == "figure"
        assert fig_data["label"] == "Figure 7.1.1"
        assert fig_data["page"] == 33
        assert fig_data["section"] == "7.1 Decision Trees"
        assert fig_data["image_url"] == "/visuals/figures/figure_7_1_1.png"

        table_resp = client.get("/api/visuals/table a.1.1")
        assert table_resp.status_code == 200
        table_data = table_resp.json()
        assert table_data["type"] == "table"
        assert table_data["label"] == "Table A.1.1"
        assert table_data["page"] == 45
        assert table_data["image_url"] == "/visuals/tables/table_a_1_1.png"
        assert table_data["columns"] == ["Algorithm", "Scales Well", "Interpretable"]
        assert len(table_data["rows"]) == 2

        missing_resp = client.get("/api/visuals/Figure 99.9.9")
        assert missing_resp.status_code == 404


def test_web_ui_html_css_js_porcelain_accessibility_and_style() -> None:
    """GET / and static assets enforce porcelain palette, accessibility, and objective prose."""
    app = create_app(runtime=_make_runtime(synthesizer=None, index_ready=False))

    with TestClient(app) as client:
        html_resp = client.get("/")
        assert html_resp.status_code == 200
        assert "text/html" in html_resp.headers["content-type"]
        html = html_resp.text

        css_resp = client.get("/static/styles.css")
        assert css_resp.status_code == 200
        css = css_resp.text

        js_resp = client.get("/static/app.js")
        assert js_resp.status_code == 200
        js = js_resp.text

    assert '<html lang="en">' in html
    assert '<form id="ask-form" action="/ask" method="POST" novalidate>' in html
    assert '<label for="question-input"' in html
    assert 'id="question-input"' in html
    assert 'aria-describedby="question-hint question-error"' in html
    assert 'enterkeyhint="send"' in html
    assert 'aria-live="assertive"' in html
    assert 'role="status"' in html
    assert 'aria-live="polite"' in html
    assert 'tabindex="0"' in html
    assert 'role="region"' in html
    assert 'aria-labelledby="preview-table-caption"' in html
    assert 'class="table-wrapper"' in html
    assert '<caption id="preview-table-caption">' in html
    assert "<thead" in html
    assert "<tbody" in html
    assert html.count('class="preset-btn"') == 5
    assert "onclick=" not in html.lower()
    assert "onsubmit=" not in html.lower()
    assert "\u2014" not in html
    assert "\u2014" not in css
    assert "\u2014" not in js

    visible_text = re.sub(r"<script[\s\S]*?</script>", " ", html, flags=re.IGNORECASE)
    visible_text = re.sub(r"<style[\s\S]*?</style>", " ", visible_text, flags=re.IGNORECASE)
    visible_text = re.sub(r"<[^>]+>", " ", visible_text)
    assert re.search(r"\b(I|we|our|us|my|you|your|yours)\b", visible_text, re.IGNORECASE) is None

    for hex_token in (
        "#FFFFFF",
        "#F5F7FB",
        "#1D1D1F",
        "#48484A",
        "#E5E7EB",
        "#0071E3",
        "#066042",
        "#D97706",
        "#DC2626",
    ):
        assert hex_token in css

    assert ":user-invalid" in css
    assert "font-size: max(1rem, 1em);" in css
    assert "min-height: 48px;" in css
    assert "outline: 3px solid" in css
    assert "container-type: inline-size;" in css
    assert "position: sticky;" in css
    assert "@container (width < 560px)" in css
    assert 'content: attr(data-label) ": ";' in css

    assert "event.isComposing" in js
    assert "aria-invalid" in js
    assert "innerHTML" not in js


def test_packaging_artifacts_have_required_configuration() -> None:
    """Packaging files define required env vars, dependencies, and container healthchecks."""
    env_text = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    for expected_var in (
        "LLM_PROVIDER=auto",
        "GEMINI_API_KEY=",
        "GEMINI_MODEL=gemini-2.5-flash",
        "GROQ_API_KEY=",
        "GROQ_MODEL=llama-3.3-70b-versatile",
        "OLLAMA_BASE_URL=http://localhost:11434",
        "OLLAMA_MODEL=qwen2.5:3b",
        "LOCAL_HF_MODEL=Qwen/Qwen2.5-1.5B-Instruct",
        "EMBEDDING_MODEL=BAAI/bge-small-en-v1.5",
        "PDF_PATH=Machine_Learning_Essentials.pdf",
        "LLM_TIMEOUT_SECONDS=30",
        "HOST=0.0.0.0",
        "PORT=8000",
    ):
        assert expected_var in env_text
    assert "AIza" not in env_text
    assert "gsk_" not in env_text

    req_text = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
    for pkg in (
        "fastapi",
        "uvicorn[standard]",
        "pydantic",
        "python-dotenv",
        "httpx",
        "PyMuPDF",
        "pdfplumber",
        "faiss-cpu",
        "rank-bm25",
        "sentence-transformers",
        "sympy",
        "google-genai",
        "torch",
        "transformers",
        "Pillow",
        "pytest",
    ):
        assert pkg in req_text

    dockerfile_text = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.11-slim" in dockerfile_text
    assert "USER appuser" in dockerfile_text
    assert "EXPOSE 8000" in dockerfile_text
    assert "HEALTHCHECK" in dockerfile_text
    assert "http://127.0.0.1:8000/health" in dockerfile_text
    assert "uvicorn" in dockerfile_text
    assert "app.main:app" in dockerfile_text

    compose_text = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert compose_text is not None
    assert "ml-essentials-rag:" in compose_text
    assert '"8000:8000"' in compose_text
    assert "required: false" in compose_text
    assert "healthcheck:" in compose_text


def test_post_ask_forwards_search_and_retrieval_ms_for_sibling_interfaces() -> None:
    """POST /ask works with HybridRetriever.search and GroundedSynthesizer.synthesize signatures."""
    captured: dict[str, Any] = {}

    class _SiblingShapeRetriever:
        chunks = [{"chunk_id": "c1"}]
        is_ready = True

        def search(self, query: str, top_k: int = 6) -> list[dict[str, Any]]:
            captured["query"] = query
            captured["top_k"] = top_k
            return list(self.chunks)

    class _SiblingShapeSynthesizer:
        def synthesize(
            self,
            question: str,
            retrieved_chunks: list[Any],
            retrieval_ms: float = 0.0,
        ) -> SynthesisResult:
            captured["synth_question"] = question
            captured["chunk_count"] = len(retrieved_chunks)
            captured["retrieval_ms"] = retrieval_ms
            return SynthesisResult(
                response=AskResponse(
                    answer="Table A.1.1 lists k-NN and SVM (RBF) as slow to scale.",
                    sources=[
                        SourceItem(
                            section="A.1 Algorithm Selection Guide",
                            page=45,
                            type="table",
                            label="Table A.1.1",
                        )
                    ],
                ),
                metrics=SynthesisMetrics(
                    provider="gemini",
                    model="gemini-2.5-flash",
                    latency_ms=round(retrieval_ms + 25.0, 2),
                    retrieval_ms=round(retrieval_ms, 2),
                    llm_ms=25.0,
                    prompt_tokens=210,
                    completion_tokens=22,
                    estimated_cost_usd=0.000045,
                    used_math_engine=False,
                ),
            )

    runtime = _make_runtime(
        retriever=_SiblingShapeRetriever(),
        synthesizer=_SiblingShapeSynthesizer(),
    )
    app = create_app(runtime=runtime)

    with TestClient(app) as client:
        response = client.post(
            "/ask",
            json={"question": "According to Table A.1.1, which algorithms scale slowly?"},
        )

    assert response.status_code == 200
    assert captured["query"] == "According to Table A.1.1, which algorithms scale slowly?"
    assert captured["chunk_count"] == 1
    assert captured["retrieval_ms"] >= 0.0
    assert response.json()["sources"][0]["label"] == "Table A.1.1"

