"""Centralized runtime settings loaded from environment variables and .env files."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip()


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Immutable application settings resolved from process environment variables."""

    project_root: Path
    pdf_path: Path
    data_dir: Path
    index_dir: Path
    figures_dir: Path
    tables_dir: Path
    extracted_pages_path: Path
    tables_json_path: Path
    figure_descriptions_path: Path
    chunks_json_path: Path
    embedding_model: str
    llm_provider: str
    gemini_api_key: str
    gemini_model: str
    groq_api_key: str
    groq_model: str
    ollama_base_url: str
    ollama_model: str
    local_hf_model: str
    llm_timeout_seconds: float
    retrieval_top_k: int
    rrf_k: int
    host: str
    port: int


def get_settings() -> Settings:
    """Build a fresh Settings snapshot from current environment variables."""
    data_dir = Path(_env_str("DATA_DIR", str(PROJECT_ROOT / "data")))
    if not data_dir.is_absolute():
        data_dir = (PROJECT_ROOT / data_dir).resolve()

    index_dir = Path(_env_str("INDEX_DIR", str(data_dir / "index")))
    if not index_dir.is_absolute():
        index_dir = (PROJECT_ROOT / index_dir).resolve()

    pdf_path = Path(
        _env_str("PDF_PATH", str(PROJECT_ROOT / "Machine_Learning_Essentials.pdf"))
    )
    if not pdf_path.is_absolute():
        pdf_path = (PROJECT_ROOT / pdf_path).resolve()

    return Settings(
        project_root=PROJECT_ROOT,
        pdf_path=pdf_path,
        data_dir=data_dir,
        index_dir=index_dir,
        figures_dir=data_dir / "figures",
        tables_dir=data_dir / "tables",
        extracted_pages_path=data_dir / "extracted_pages.json",
        tables_json_path=data_dir / "tables.json",
        figure_descriptions_path=data_dir / "figure_descriptions.json",
        chunks_json_path=data_dir / "chunks.json",
        embedding_model=_env_str("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        llm_provider=_env_str("LLM_PROVIDER", "auto").lower(),
        gemini_api_key=_env_str("GEMINI_API_KEY", ""),
        gemini_model=_env_str("GEMINI_MODEL", "gemini-2.5-flash"),
        groq_api_key=_env_str("GROQ_API_KEY", ""),
        groq_model=_env_str("GROQ_MODEL", "llama-3.3-70b-versatile"),
        ollama_base_url=_env_str("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_model=_env_str("OLLAMA_MODEL", "qwen2.5:3b"),
        local_hf_model=_env_str("LOCAL_HF_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"),
        llm_timeout_seconds=_env_float("LLM_TIMEOUT_SECONDS", 30.0),
        retrieval_top_k=_env_int("RETRIEVAL_TOP_K", 6),
        rrf_k=_env_int("RRF_K", 60),
        host=_env_str("HOST", "0.0.0.0"),
        port=_env_int("PORT", 8000),
    )
