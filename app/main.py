"""FastAPI application serving grounded textbook question answering and visual previews."""

from __future__ import annotations

import importlib
import inspect
import json
import logging
import re
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app.config import Settings, get_settings
from app.contracts import (
    AskRequest,
    AskResponse,
    FigureRecord,
    SourceItem,
    SynthesisMetrics,
    SynthesisResult,
    TableRecord,
    enforce_writing_style,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"

logger = logging.getLogger("app.api")


def _import_symbol(module_names: tuple[str, ...], symbol_name: str) -> Any | None:
    """Resolve an optional symbol from candidate sibling modules."""
    for module_name in module_names:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        symbol = getattr(module, symbol_name, None)
        if symbol is not None:
            return symbol
    return None


_LLM_EXCEPTION_MODULES = (
    "app.llm",
    "app.llm_client",
    "app.providers",
    "app.synthesizer",
    "app.synthesis",
)


class _FallbackLLMProviderError(RuntimeError):
    """Fallback exception representing a language model provider failure."""


class _FallbackLLMTimeoutError(_FallbackLLMProviderError):
    """Fallback exception representing a language model timeout."""


class _FallbackLLMConfigurationError(_FallbackLLMProviderError):
    """Fallback exception representing incomplete language model configuration."""


LLMProviderError = (
    _import_symbol(_LLM_EXCEPTION_MODULES, "LLMProviderError")
    or _FallbackLLMProviderError
)
LLMTimeoutError = (
    _import_symbol(_LLM_EXCEPTION_MODULES, "LLMTimeoutError")
    or _FallbackLLMTimeoutError
)
LLMConfigurationError = (
    _import_symbol(_LLM_EXCEPTION_MODULES, "LLMConfigurationError")
    or _FallbackLLMConfigurationError
)


_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"gsk_[0-9A-Za-z_\-]{20,}"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]+"),
    re.compile(r"(?i)(api[_\-]?key\s*[=:]\s*)[^\s,;]+"),
)


def redact_secrets(text: str, settings: Settings) -> str:
    """Remove API keys and bearer credentials from diagnostic strings."""
    sanitized = text
    for secret in (settings.gemini_api_key, settings.groq_api_key):
        if secret:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        sanitized = pattern.sub("[REDACTED]", sanitized)
    return sanitized


def _log_json(level: int, payload: dict[str, Any], settings: Settings) -> None:
    """Emit a structured JSON log line with credentials redacted."""
    serialized = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    logger.log(level, redact_secrets(serialized, settings))


def normalize_visual_label(label: str) -> str:
    """Normalize a figure or table label for case-insensitive lookup."""
    return re.sub(r"\s+", " ", label.strip()).lower()


def _resolve_visual_url(raw_path: str, kind: Literal["figure", "table"]) -> str:
    """Convert a local figure or table image path into a mounted visual URL."""
    cleaned = raw_path.strip().replace("\\", "/")
    if not cleaned:
        return ""
    if cleaned.startswith("/visuals/"):
        return cleaned
    folder_token = f"{kind}s/"
    if folder_token in cleaned:
        subpath = cleaned.split(folder_token, 1)[1].lstrip("/")
    else:
        subpath = Path(cleaned).name
    if not subpath or ".." in Path(subpath).parts:
        return ""
    return f"/visuals/{kind}s/{subpath}"


def serialize_table_visual(record: TableRecord) -> dict[str, Any]:
    """Convert a TableRecord into a visual preview response payload."""
    return {
        "type": "table",
        "label": record.label,
        "caption": record.caption,
        "section": record.section,
        "page": record.page,
        "image_url": _resolve_visual_url(record.preview_image, "table"),
        "columns": list(record.columns),
        "rows": [dict(row) for row in record.rows],
        "markdown": record.markdown,
    }


def serialize_figure_visual(record: FigureRecord) -> dict[str, Any]:
    """Convert a FigureRecord into a visual preview response payload."""
    return {
        "type": "figure",
        "label": record.label,
        "caption": record.caption,
        "section": record.section,
        "page": record.page,
        "image_url": _resolve_visual_url(record.image_path, "figure"),
        "description": record.description,
        "extracted_labels": list(record.extracted_labels),
    }


def serialize_visual_item(item: TableRecord | FigureRecord | dict[str, Any]) -> dict[str, Any]:
    """Normalize a TableRecord, FigureRecord, or dictionary into a visual payload."""
    if isinstance(item, TableRecord):
        return serialize_table_visual(item)
    if isinstance(item, FigureRecord):
        return serialize_figure_visual(item)
    payload = dict(item)
    kind = payload.get("type", "figure")
    if kind in ("figure", "table") and "image_url" in payload:
        payload["image_url"] = _resolve_visual_url(str(payload["image_url"]), kind)
    return payload


def inspect_pdf(pdf_path: Path) -> tuple[bool, bool, int]:
    """Verify PDF existence, structural readability, and total page count."""
    if not pdf_path.exists() or not pdf_path.is_file():
        return False, False, 0
    try:
        fitz = importlib.import_module("fitz")
        document = fitz.open(str(pdf_path))
        try:
            page_count = int(document.page_count)
            if page_count <= 0:
                return True, False, 0
            _ = document[0].get_text("text")
            return True, True, page_count
        finally:
            document.close()
    except Exception:
        return True, False, 0


def _call_with_matched_kwargs(func: Callable[..., Any], available: dict[str, Any]) -> Any:
    """Invoke a callable by matching parameter names against available arguments."""
    signature = inspect.signature(func)
    params = list(signature.parameters.values())
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        return func(**available)
    kwargs: dict[str, Any] = {}
    for param in params:
        if param.name == "self":
            continue
        if param.name in available:
            kwargs[param.name] = available[param.name]
        elif param.default is inspect.Parameter.empty:
            raise TypeError(f"Missing required parameter: {param.name}")
    return func(**kwargs)


def _load_json_records(path: Path, container_key: str) -> list[dict[str, Any]]:
    """Read a JSON list or keyed record array from disk when present."""
    if not path.exists() or not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if isinstance(raw, dict):
        nested = raw.get(container_key, [])
        if isinstance(nested, list):
            return [item for item in nested if isinstance(item, dict)]
    return []


def _load_tables_catalog(settings: Settings) -> list[TableRecord]:
    """Load extracted table records via sibling loader or direct JSON fallback."""
    loader = _import_symbol(
        (
            "app.visuals",
            "app.extract_tables",
            "app.tables",
            "app.ingestion",
            "app.ingest",
            "app.extraction",
            "app.pdf_parser",
            "app.data_loader",
        ),
        "load_tables",
    )
    records: list[TableRecord] = []
    if callable(loader):
        try:
            loaded = _call_with_matched_kwargs(
                loader,
                {
                    "path": settings.tables_json_path,
                    "tables_path": settings.tables_json_path,
                    "json_path": settings.tables_json_path,
                    "settings": settings,
                    "data_dir": settings.data_dir,
                },
            )
            if isinstance(loaded, list):
                for item in loaded:
                    records.append(
                        item
                        if isinstance(item, TableRecord)
                        else TableRecord.model_validate(item)
                    )
                if records:
                    return records
        except Exception:
            records = []

    try:
        for item in _load_json_records(settings.tables_json_path, "tables"):
            records.append(TableRecord.model_validate(item))
    except Exception:
        return []
    return records


def _load_figures_catalog(settings: Settings) -> list[FigureRecord]:
    """Load extracted figure records via sibling loader or direct JSON fallback."""
    loader = _import_symbol(
        (
            "app.visuals",
            "app.extract_figures",
            "app.figures",
            "app.ingestion",
            "app.ingest",
            "app.extraction",
            "app.pdf_parser",
            "app.data_loader",
        ),
        "load_figures",
    )
    records: list[FigureRecord] = []
    if callable(loader):
        try:
            loaded = _call_with_matched_kwargs(
                loader,
                {
                    "path": settings.figure_descriptions_path,
                    "figures_path": settings.figure_descriptions_path,
                    "json_path": settings.figure_descriptions_path,
                    "settings": settings,
                    "data_dir": settings.data_dir,
                },
            )
            if isinstance(loaded, list):
                for item in loaded:
                    records.append(
                        item
                        if isinstance(item, FigureRecord)
                        else FigureRecord.model_validate(item)
                    )
                if records:
                    return records
        except Exception:
            records = []

    try:
        for item in _load_json_records(settings.figure_descriptions_path, "figures"):
            records.append(FigureRecord.model_validate(item))
    except Exception:
        return []
    return records


def _resolve_provider_and_model(settings: Settings, llm_client: Any) -> tuple[str, str]:
    """Resolve active language model provider and model names for telemetry."""
    provider = ""
    model = ""
    if llm_client is not None:
        for attr in ("active_provider", "provider", "provider_name"):
            value = getattr(llm_client, attr, None)
            if isinstance(value, str) and value.strip():
                provider = value.strip()
                break
        for attr in ("active_model", "model", "model_name"):
            value = getattr(llm_client, attr, None)
            if isinstance(value, str) and value.strip():
                model = value.strip()
                break

    if not provider:
        configured = settings.llm_provider.lower()
        if configured == "auto":
            if settings.gemini_api_key:
                provider = "gemini"
            elif settings.groq_api_key:
                provider = "groq"
            else:
                provider = "ollama"
        else:
            provider = configured or "unknown"

    if not model:
        if provider == "gemini":
            model = settings.gemini_model
        elif provider == "groq":
            model = settings.groq_model
        elif provider == "ollama":
            model = settings.ollama_model
        elif provider in ("local_hf", "huggingface", "hf"):
            model = settings.local_hf_model
        else:
            model = "unknown"

    return provider, model


def _count_indexed_chunks(retriever: Any, settings: Settings) -> int:
    """Count indexed chunks from the retriever instance or chunks JSON file."""
    if retriever is not None:
        for attr in ("chunk_count", "num_chunks"):
            value = getattr(retriever, attr, None)
            if isinstance(value, int) and value >= 0:
                return value
        chunks = getattr(retriever, "chunks", None)
        if isinstance(chunks, (list, tuple)):
            return len(chunks)
    if settings.chunks_json_path.exists() and settings.chunks_json_path.is_file():
        try:
            raw = json.loads(settings.chunks_json_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return len(raw)
            if isinstance(raw, dict) and isinstance(raw.get("chunks"), list):
                return len(raw["chunks"])
        except Exception:
            return 0
    return 0


def _classify_llm_error(exc: BaseException) -> Literal["timeout", "configuration", "provider"] | None:
    """Classify language model exceptions while supporting dynamic sibling classes."""
    mro_names = {cls.__name__ for cls in type(exc).__mro__}
    if isinstance(exc, LLMTimeoutError) or "LLMTimeoutError" in mro_names:
        return "timeout"
    if isinstance(exc, LLMConfigurationError) or "LLMConfigurationError" in mro_names:
        return "configuration"
    if isinstance(exc, LLMProviderError) or "LLMProviderError" in mro_names:
        return "provider"
    return None


@dataclass
class ServiceRuntime:
    """Runtime container holding index components, visual catalog, and metrics."""

    settings: Settings = field(default_factory=get_settings)
    pdf_exists: bool = False
    pdf_readable: bool = False
    pdf_pages: int = 0
    index_ready: bool | None = None
    chunks_indexed: int = 0
    tables_indexed: int = 0
    figures_indexed: int = 0
    llm_provider: str = ""
    llm_model: str = ""
    retriever: Any = None
    llm_client: Any = None
    synthesizer: Any = None
    llm_config_error: str | None = None
    visuals_catalog: dict[str, dict[str, Any] | TableRecord | FigureRecord] = field(
        default_factory=dict
    )
    started_at: float = field(default_factory=time.monotonic)
    total_queries: int = 0
    total_latency_ms: float = 0.0
    total_estimated_cost_usd: float = 0.0
    _lock: threading.Lock = field(
        default_factory=threading.Lock, repr=False, compare=False
    )
    _normalized_visuals: dict[str, dict[str, Any]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.index_ready is None:
            self.index_ready = self.synthesizer is not None
        normalized: dict[str, dict[str, Any]] = {}
        table_count = 0
        figure_count = 0
        for key, item in self.visuals_catalog.items():
            serialized = serialize_visual_item(item)
            canonical_label = str(serialized.get("label") or key)
            normalized[normalize_visual_label(key)] = serialized
            normalized[normalize_visual_label(canonical_label)] = serialized
            if serialized.get("type") == "table":
                table_count += 1
            elif serialized.get("type") == "figure":
                figure_count += 1
        self._normalized_visuals = normalized
        if self.tables_indexed == 0 and table_count > 0:
            self.tables_indexed = table_count
        if self.figures_indexed == 0 and figure_count > 0:
            self.figures_indexed = figure_count
        if not self.llm_provider or not self.llm_model:
            resolved_provider, resolved_model = _resolve_provider_and_model(
                self.settings, self.llm_client
            )
            if not self.llm_provider:
                self.llm_provider = resolved_provider
            if not self.llm_model:
                self.llm_model = resolved_model

    def lookup_visual(self, label: str) -> dict[str, Any] | None:
        """Retrieve a visual catalog entry by normalized figure or table label."""
        normalized_key = normalize_visual_label(label)
        found = self._normalized_visuals.get(normalized_key)
        if found is not None:
            return found
        for key, item in self.visuals_catalog.items():
            serialized = serialize_visual_item(item)
            if normalize_visual_label(key) == normalized_key or normalize_visual_label(
                str(serialized.get("label", ""))
            ) == normalized_key:
                self._normalized_visuals[normalized_key] = serialized
                return serialized
        return None

    def record_query(self, latency_ms: float, estimated_cost_usd: float) -> None:
        """Accumulate query count, latency, and estimated cost under lock."""
        with self._lock:
            self.total_queries += 1
            self.total_latency_ms += max(0.0, float(latency_ms))
            self.total_estimated_cost_usd += max(0.0, float(estimated_cost_usd))

    def health_snapshot(self) -> dict[str, Any]:
        """Build the health diagnostic payload for GET /health."""
        with self._lock:
            total_queries = self.total_queries
            avg_latency_ms = (
                round(self.total_latency_ms / total_queries, 2)
                if total_queries > 0
                else 0.0
            )
            total_cost = round(self.total_estimated_cost_usd, 6)
        ready = bool(self.pdf_readable and self.index_ready)
        return {
            "status": "ok" if ready else "degraded",
            "pdf_exists": bool(self.pdf_exists),
            "pdf_readable": bool(self.pdf_readable),
            "pdf_pages": int(self.pdf_pages),
            "index_ready": bool(self.index_ready),
            "chunks_indexed": int(self.chunks_indexed),
            "tables_indexed": int(self.tables_indexed),
            "figures_indexed": int(self.figures_indexed),
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "uptime_seconds": round(max(0.0, time.monotonic() - self.started_at), 2),
            "total_queries": total_queries,
            "avg_latency_ms": avg_latency_ms,
            "total_estimated_cost_usd": total_cost,
        }


def _bootstrap_retriever(settings: Settings) -> Any | None:
    """Attempt to initialize HybridRetriever from persisted index artifacts."""
    faiss_index_path = settings.index_dir / "chunks.faiss"
    if not faiss_index_path.exists():
        return None
    retriever_cls = _import_symbol(
        ("app.retriever", "app.retrieval", "app.hybrid_retriever", "app.index"),
        "HybridRetriever",
    )
    if retriever_cls is None:
        return None
    available = {
        "settings": settings,
        "index_dir": settings.index_dir,
        "chunks_path": settings.chunks_json_path,
        "chunks_json_path": settings.chunks_json_path,
        "embedding_model": settings.embedding_model,
        "rrf_k": settings.rrf_k,
        "top_k": settings.retrieval_top_k,
    }
    try:
        raw_load = inspect.getattr_static(retriever_cls, "load", None)
        load_method = getattr(retriever_cls, "load", None)
        if callable(load_method) and isinstance(raw_load, (classmethod, staticmethod)):
            instance = _call_with_matched_kwargs(load_method, available)
        else:
            instance = _call_with_matched_kwargs(retriever_cls, available)
            instance_load = getattr(instance, "load", None)
            if (
                callable(instance_load)
                and not getattr(instance, "is_ready", False)
                and not getattr(instance, "is_loaded", False)
                and not getattr(instance, "chunks", None)
            ):
                _call_with_matched_kwargs(instance_load, available)
        return instance
    except Exception as exc:
        _log_json(
            logging.WARNING,
            {
                "event": "retriever_bootstrap_failed",
                "error_type": type(exc).__name__,
                "detail": str(exc),
            },
            settings,
        )
        return None


def _bootstrap_llm_client(settings: Settings) -> tuple[Any | None, str | None]:
    """Attempt to initialize LLMClient from current application settings."""
    client_cls = _import_symbol(
        ("app.llm", "app.llm_client", "app.providers"),
        "LLMClient",
    )
    if client_cls is None:
        return None, None
    try:
        return _call_with_matched_kwargs(client_cls, {"settings": settings}), None
    except Exception as exc:
        config_error = (
            redact_secrets(str(exc), settings)
            if _classify_llm_error(exc) == "configuration"
            else None
        )
        _log_json(
            logging.WARNING,
            {
                "event": "llm_client_bootstrap_failed",
                "error_type": type(exc).__name__,
                "detail": str(exc),
            },
            settings,
        )
        return None, config_error


def _bootstrap_synthesizer(
    settings: Settings,
    retriever: Any | None,
    llm_client: Any | None,
    tables: list[TableRecord],
    figures: list[FigureRecord],
) -> Any | None:
    """Attempt to initialize GroundedSynthesizer with loaded runtime components."""
    if llm_client is None:
        return None
    synth_cls = _import_symbol(
        ("app.synthesizer", "app.synthesis", "app.rag", "app.qa"),
        "GroundedSynthesizer",
    )
    if synth_cls is None:
        return None
    available = {
        "settings": settings,
        "retriever": retriever,
        "llm_client": llm_client,
        "llm": llm_client,
        "tables": tables,
        "figures": figures,
    }
    try:
        return _call_with_matched_kwargs(synth_cls, available)
    except Exception as exc:
        _log_json(
            logging.WARNING,
            {
                "event": "synthesizer_bootstrap_failed",
                "error_type": type(exc).__name__,
                "detail": str(exc),
            },
            settings,
        )
        return None


def bootstrap_runtime(settings: Settings | None = None) -> ServiceRuntime:
    """Initialize PDF diagnostics, visual catalogs, retriever, and synthesizer safely."""
    active_settings = settings or get_settings()
    pdf_exists, pdf_readable, pdf_pages = inspect_pdf(active_settings.pdf_path)

    tables = _load_tables_catalog(active_settings)
    figures = _load_figures_catalog(active_settings)

    visuals_catalog: dict[str, dict[str, Any]] = {}
    for table in tables:
        visuals_catalog[table.label] = serialize_table_visual(table)
    for figure in figures:
        visuals_catalog[figure.label] = serialize_figure_visual(figure)

    retriever = _bootstrap_retriever(active_settings)
    llm_client, llm_config_error = _bootstrap_llm_client(active_settings)
    synthesizer = (
        _bootstrap_synthesizer(active_settings, retriever, llm_client, tables, figures)
        if retriever is not None
        else None
    )

    chunks_indexed = _count_indexed_chunks(retriever, active_settings)
    retriever_ready = retriever is not None and (
        chunks_indexed > 0 or bool(getattr(retriever, "is_ready", False))
    )
    index_ready = bool(retriever_ready and synthesizer is not None)
    provider, model = _resolve_provider_and_model(active_settings, llm_client)

    runtime = ServiceRuntime(
        settings=active_settings,
        pdf_exists=pdf_exists,
        pdf_readable=pdf_readable,
        pdf_pages=pdf_pages,
        index_ready=index_ready,
        chunks_indexed=chunks_indexed,
        tables_indexed=len(tables),
        figures_indexed=len(figures),
        llm_provider=provider,
        llm_model=model,
        retriever=retriever,
        llm_client=llm_client,
        synthesizer=synthesizer,
        llm_config_error=llm_config_error,
        visuals_catalog=visuals_catalog,
    )

    _log_json(
        logging.INFO if runtime.pdf_readable and runtime.index_ready else logging.WARNING,
        {
            "event": "runtime_bootstrapped",
            "pdf_exists": runtime.pdf_exists,
            "pdf_readable": runtime.pdf_readable,
            "pdf_pages": runtime.pdf_pages,
            "index_ready": runtime.index_ready,
            "chunks_indexed": runtime.chunks_indexed,
            "tables_indexed": runtime.tables_indexed,
            "figures_indexed": runtime.figures_indexed,
            "llm_provider": runtime.llm_provider,
            "llm_model": runtime.llm_model,
        },
        active_settings,
    )
    return runtime


async def _invoke_maybe_async(func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Execute a synchronous or asynchronous callable safely in the request loop."""
    if inspect.iscoroutinefunction(func):
        return await func(*args, **kwargs)
    result = await run_in_threadpool(func, *args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


def _pick_callable(obj: Any, candidate_names: tuple[str, ...]) -> Callable[..., Any]:
    """Select the first available method name on a runtime service component."""
    for name in candidate_names:
        method = getattr(obj, name, None)
        if callable(method):
            return method
    if callable(obj):
        return obj
    raise RuntimeError(f"Component {type(obj).__name__} does not expose a callable entry point.")


def _expects_retrieved_chunks(func: Callable[..., Any]) -> bool:
    """Determine whether a synthesizer method expects retrieved chunks as input."""
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return False
    params = [
        p
        for p in signature.parameters.values()
        if p.name != "self"
        and p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    ]
    chunk_param_names = {"retrieved", "retrieved_chunks", "chunks", "context_chunks"}
    if any(p.name in chunk_param_names for p in params):
        return True
    positional = [
        p
        for p in params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    return len(positional) >= 2


async def _run_retrieval(retriever: Any, question: str, top_k: int) -> list[Any]:
    """Invoke a retriever using matched parameters."""
    method = _pick_callable(retriever, ("retrieve", "search", "query"))
    try:
        signature = inspect.signature(method)
        params = signature.parameters
    except (TypeError, ValueError):
        return await _invoke_maybe_async(method, question)

    if "top_k" in params:
        return await _invoke_maybe_async(method, question, top_k=top_k)
    if "k" in params:
        return await _invoke_maybe_async(method, question, k=top_k)
    return await _invoke_maybe_async(method, question)


async def _execute_synthesis(
    runtime: ServiceRuntime, question: str
) -> tuple[AskResponse, SynthesisMetrics]:
    """Run hybrid retrieval and grounded synthesis and normalize outputs."""
    total_start = time.perf_counter()
    measured_retrieval_ms = 0.0
    synthesizer_fn = _pick_callable(
        runtime.synthesizer, ("synthesize", "answer", "generate")
    )

    if _expects_retrieved_chunks(synthesizer_fn) and runtime.retriever is not None:
        ret_start = time.perf_counter()
        retrieved_chunks = await _run_retrieval(
            runtime.retriever, question, runtime.settings.retrieval_top_k
        )
        measured_retrieval_ms = (time.perf_counter() - ret_start) * 1000.0
        llm_start = time.perf_counter()
        try:
            synth_params = inspect.signature(synthesizer_fn).parameters
        except (TypeError, ValueError):
            synth_params = {}
        if "retrieval_ms" in synth_params:
            raw_result = await _invoke_maybe_async(
                synthesizer_fn,
                question,
                retrieved_chunks,
                retrieval_ms=measured_retrieval_ms,
            )
        else:
            raw_result = await _invoke_maybe_async(
                synthesizer_fn, question, retrieved_chunks
            )
        measured_llm_ms = (time.perf_counter() - llm_start) * 1000.0
    else:
        llm_start = time.perf_counter()
        raw_result = await _invoke_maybe_async(synthesizer_fn, question)
        measured_llm_ms = (time.perf_counter() - llm_start) * 1000.0

    measured_total_ms = (time.perf_counter() - total_start) * 1000.0

    if isinstance(raw_result, SynthesisResult):
        ask_response = raw_result.response
        metrics = raw_result.metrics.model_copy()
    elif isinstance(raw_result, AskResponse):
        ask_response = raw_result
        metrics = SynthesisMetrics()
    elif isinstance(raw_result, dict) and "response" in raw_result:
        envelope = SynthesisResult.model_validate(raw_result)
        ask_response = envelope.response
        metrics = envelope.metrics.model_copy()
    else:
        ask_response = AskResponse.model_validate(raw_result)
        metrics = SynthesisMetrics()

    if metrics.latency_ms <= 0.0:
        metrics.latency_ms = measured_total_ms
    if metrics.retrieval_ms <= 0.0 and measured_retrieval_ms > 0.0:
        metrics.retrieval_ms = measured_retrieval_ms
    if metrics.llm_ms <= 0.0:
        metrics.llm_ms = measured_llm_ms
    if not metrics.provider:
        metrics.provider = runtime.llm_provider or "unknown"
    if not metrics.model:
        metrics.model = runtime.llm_model or "unknown"

    validated_sources = [
        source
        if isinstance(source, SourceItem)
        else SourceItem.model_validate(source)
        for source in ask_response.sources
    ]
    cleaned_response = AskResponse(
        answer=enforce_writing_style(ask_response.answer),
        sources=validated_sources,
    )
    return cleaned_response, metrics


def _get_runtime(request: Request) -> ServiceRuntime:
    """Return the active ServiceRuntime from application state."""
    runtime: ServiceRuntime | None = getattr(request.app.state, "runtime", None)
    if runtime is None:
        runtime = bootstrap_runtime(get_settings())
        request.app.state.runtime = runtime
    return runtime


def create_app(
    runtime: ServiceRuntime | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    active_settings = settings or (runtime.settings if runtime is not None else get_settings())

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if getattr(application.state, "runtime", None) is None:
            application.state.runtime = bootstrap_runtime(active_settings)
        yield

    application = FastAPI(
        title="Machine Learning Essentials Grounded Retrieval API",
        version="1.0.0",
        description=(
            "Retrieval-Augmented Generation, meaning context-grounded generation, "
            "service for Machine Learning Essentials."
        ),
        lifespan=lifespan,
    )

    if runtime is not None:
        application.state.runtime = runtime

    if STATIC_DIR.is_dir():
        application.mount(
            "/static", StaticFiles(directory=str(STATIC_DIR)), name="static"
        )
    if active_settings.figures_dir.is_dir():
        application.mount(
            "/visuals/figures",
            StaticFiles(directory=str(active_settings.figures_dir)),
            name="visuals_figures",
        )
    if active_settings.tables_dir.is_dir():
        application.mount(
            "/visuals/tables",
            StaticFiles(directory=str(active_settings.tables_dir)),
            name="visuals_tables",
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        current_runtime = getattr(request.app.state, "runtime", None)
        log_settings = (
            current_runtime.settings if current_runtime is not None else active_settings
        )
        _log_json(
            logging.ERROR,
            {
                "event": "unhandled_exception",
                "path": request.url.path,
                "error_type": type(exc).__name__,
            },
            log_settings,
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error occurred."},
        )

    @application.get("/", include_in_schema=False)
    async def serve_index() -> Response:
        if not INDEX_HTML_PATH.is_file():
            raise HTTPException(
                status_code=404,
                detail="Web interface document is not available.",
            )
        return FileResponse(
            path=str(INDEX_HTML_PATH),
            media_type="text/html; charset=utf-8",
        )

    @application.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        current_runtime = _get_runtime(request)
        return current_runtime.health_snapshot()

    @application.get("/api/visuals/{label:path}")
    async def get_visual(label: str, request: Request) -> dict[str, Any]:
        current_runtime = _get_runtime(request)
        visual = current_runtime.lookup_visual(label)
        if visual is None:
            raise HTTPException(
                status_code=404,
                detail="Visual artifact was not found.",
            )
        return visual

    @application.post("/ask", response_model=AskResponse)
    async def ask(
        payload: AskRequest,
        request: Request,
        response: Response,
    ) -> AskResponse:
        current_runtime = _get_runtime(request)

        if not current_runtime.pdf_readable and not current_runtime.index_ready:
            _log_json(
                logging.ERROR,
                {
                    "event": "ask_rejected_unavailable",
                    "status_code": 503,
                    "reason": "pdf_unreadable_and_index_missing",
                },
                current_runtime.settings,
            )
            raise HTTPException(
                status_code=503,
                detail="Reference PDF file is missing or unreadable.",
            )

        if not current_runtime.index_ready or current_runtime.synthesizer is None:
            if not current_runtime.pdf_readable:
                detail = "Reference PDF file is missing or unreadable."
            elif current_runtime.llm_config_error:
                detail = "Language model provider configuration is incomplete."
            else:
                detail = "Retrieval index is not initialized."
            _log_json(
                logging.ERROR,
                {
                    "event": "ask_rejected_not_ready",
                    "status_code": 503,
                    "reason": "index_not_ready",
                },
                current_runtime.settings,
            )
            raise HTTPException(status_code=503, detail=detail)

        try:
            ask_response, metrics = await _execute_synthesis(
                current_runtime, payload.question
            )
        except HTTPException:
            raise
        except Exception as exc:
            error_kind = _classify_llm_error(exc)
            if error_kind == "timeout":
                _log_json(
                    logging.ERROR,
                    {
                        "event": "ask_llm_timeout",
                        "status_code": 504,
                        "provider": current_runtime.llm_provider,
                        "model": current_runtime.llm_model,
                    },
                    current_runtime.settings,
                )
                raise HTTPException(
                    status_code=504,
                    detail="Language model request timed out.",
                ) from None
            if error_kind == "configuration":
                _log_json(
                    logging.ERROR,
                    {
                        "event": "ask_llm_configuration_error",
                        "status_code": 503,
                        "provider": current_runtime.llm_provider,
                    },
                    current_runtime.settings,
                )
                raise HTTPException(
                    status_code=503,
                    detail="Language model provider configuration is incomplete.",
                ) from None
            if error_kind == "provider":
                _log_json(
                    logging.ERROR,
                    {
                        "event": "ask_llm_provider_error",
                        "status_code": 502,
                        "provider": current_runtime.llm_provider,
                        "model": current_runtime.llm_model,
                    },
                    current_runtime.settings,
                )
                raise HTTPException(
                    status_code=502,
                    detail="Language model provider returned an error.",
                ) from None

            _log_json(
                logging.ERROR,
                {
                    "event": "ask_internal_error",
                    "status_code": 500,
                    "error_type": type(exc).__name__,
                },
                current_runtime.settings,
            )
            raise HTTPException(
                status_code=500,
                detail="Internal server error occurred while processing the request.",
            ) from None

        current_runtime.record_query(metrics.latency_ms, metrics.estimated_cost_usd)

        response.headers["X-Latency-Ms"] = f"{metrics.latency_ms:.2f}"
        response.headers["X-Retrieval-Latency-Ms"] = f"{metrics.retrieval_ms:.2f}"
        response.headers["X-LLM-Latency-Ms"] = f"{metrics.llm_ms:.2f}"
        response.headers["X-LLM-Provider"] = metrics.provider
        response.headers["X-LLM-Model"] = metrics.model
        response.headers["X-Prompt-Tokens"] = str(max(0, int(metrics.prompt_tokens)))
        response.headers["X-Completion-Tokens"] = str(
            max(0, int(metrics.completion_tokens))
        )
        response.headers["X-Estimated-Cost-USD"] = f"{metrics.estimated_cost_usd:.6f}"
        response.headers["X-Math-Engine-Used"] = (
            "true" if metrics.used_math_engine else "false"
        )

        _log_json(
            logging.INFO,
            {
                "event": "ask_completed",
                "status_code": 200,
                "latency_ms": round(metrics.latency_ms, 2),
                "retrieval_ms": round(metrics.retrieval_ms, 2),
                "llm_ms": round(metrics.llm_ms, 2),
                "provider": metrics.provider,
                "model": metrics.model,
                "prompt_tokens": max(0, int(metrics.prompt_tokens)),
                "completion_tokens": max(0, int(metrics.completion_tokens)),
                "estimated_cost_usd": round(metrics.estimated_cost_usd, 6),
                "math_engine_used": bool(metrics.used_math_engine),
                "source_count": len(ask_response.sources),
            },
            current_runtime.settings,
        )

        return ask_response

    return application


app = create_app()
