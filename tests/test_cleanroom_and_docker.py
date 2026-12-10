"""Tests for Docker configuration, dependency completeness, and clean-room reproducibility."""

from __future__ import annotations

import ast
import fnmatch
import importlib.metadata as importlib_metadata
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from app.config import PROJECT_ROOT, get_settings
from app.contracts import (
    EXPECTED_FIGURE_LABELS,
    AskResponse,
    FigureRecord,
)
from app.main import _load_figures_catalog
from app.visuals import load_figures

AUDIT_REPORT_PATH = PROJECT_ROOT / "tests" / "cleanroom_docker_audit.json"

IMPORT_TO_DIST: dict[str, str] = {
    "PIL": "pillow",
    "dotenv": "python-dotenv",
    "faiss": "faiss-cpu",
    "fastapi": "fastapi",
    "fitz": "pymupdf",
    "google": "google-genai",
    "httpx": "httpx",
    "numpy": "numpy",
    "pdfplumber": "pdfplumber",
    "pydantic": "pydantic",
    "rank_bm25": "rank-bm25",
    "sentence_transformers": "sentence-transformers",
    "starlette": "starlette",
    "sympy": "sympy",
    "torch": "torch",
    "transformers": "transformers",
    "uvicorn": "uvicorn",
    "yaml": "pyyaml",
}


def _normalize_dist_name(name: str) -> str:
    """Normalize a Python package distribution name according to PEP 503."""
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


def _parse_requirements(req_path: Path) -> list[str]:
    """Return normalized distribution names listed in a requirements file."""
    declared: list[str] = []
    for raw_line in req_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        match = re.match(r"^([A-Za-z0-9_.\-]+)", line)
        if match:
            declared.append(_normalize_dist_name(match.group(1)))
    return declared


def _find_transitive_providers(target_dist: str, declared_dists: list[str]) -> list[str]:
    """Find declared packages whose runtime metadata directly requires target_dist."""
    providers: list[str] = []
    target_norm = _normalize_dist_name(target_dist)
    for dist in declared_dists:
        try:
            requirements = importlib_metadata.requires(dist) or []
        except importlib_metadata.PackageNotFoundError:
            continue
        for req_spec in requirements:
            if "extra ==" in req_spec or 'extra == "' in req_spec or "extra == '" in req_spec:
                continue
            match = re.match(r"^([A-Za-z0-9_.\-]+)", req_spec.strip())
            if match and _normalize_dist_name(match.group(1)) == target_norm:
                providers.append(dist)
                break
    return sorted(set(providers))


def _dockerignore_pattern_matches(rel_path: str, pattern: str) -> bool:
    """Evaluate whether a single .dockerignore pattern matches a relative path."""
    cleaned = pattern.strip().lstrip("/")
    if not cleaned:
        return False
    norm_path = rel_path.strip("/")
    parts = norm_path.split("/")

    if cleaned.startswith("**/"):
        sub = cleaned[3:]
        if fnmatch.fnmatch(norm_path, sub):
            return True
        return any(fnmatch.fnmatch("/".join(parts[i:]), sub) for i in range(len(parts)))

    if fnmatch.fnmatch(norm_path, cleaned):
        return True
    if norm_path.startswith(cleaned.rstrip("/") + "/"):
        return True
    return False


def _is_ignored_by_dockerignore(rel_path: str, lines: list[str]) -> bool:
    """Determine final .dockerignore exclusion status after applying negation rules."""
    ignored = False
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        pattern = line[1:].strip() if negated else line
        if _dockerignore_pattern_matches(rel_path, pattern):
            ignored = not negated
    return ignored


def _merge_dockerfile_continuations(content: str) -> list[str]:
    """Merge backslash-continued Dockerfile lines into logical instruction strings."""
    instructions: list[str] = []
    buffer = ""
    for raw_line in content.splitlines():
        stripped = raw_line.strip()
        if not buffer and (not stripped or stripped.startswith("#")):
            continue
        if stripped.endswith("\\"):
            buffer += stripped[:-1].rstrip() + " "
        else:
            buffer += stripped
            if buffer.strip():
                instructions.append(buffer.strip())
            buffer = ""
    if buffer.strip():
        instructions.append(buffer.strip())
    return instructions


def test_dockerignore_excludes_secrets_and_retains_runtime_files() -> None:
    """Verify .dockerignore blocks secrets and caches while retaining runtime artifacts."""
    dockerignore_path = PROJECT_ROOT / ".dockerignore"
    assert dockerignore_path.is_file(), ".dockerignore file is missing."

    lines = dockerignore_path.read_text(encoding="utf-8").splitlines()
    non_comment = [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]

    required_entries = (
        ".git",
        ".gitignore",
        ".env",
        ".env.*",
        "!.env.example",
        "__pycache__",
        "*.py[cod]",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        "scratch",
        "tests/eval_results_*.json",
    )
    for entry in required_entries:
        assert entry in non_comment, f"Missing required .dockerignore rule: {entry}"

    assert non_comment.index(".env.*") < non_comment.index("!.env.example")

    blocked_paths = (
        ".git/HEAD",
        ".gitignore",
        ".env",
        ".env.local",
        ".env.production",
        "__pycache__/mod.pyc",
        "app/__pycache__/main.cpython-313.pyc",
        "scripts/temp.pyo",
        ".pytest_cache/README.md",
        ".ruff_cache/latest",
        ".venv/pyvenv.cfg",
        "venv/bin/python",
        "scratch/probe.json",
        "tests/eval_results_local_hf.json",
    )
    for path in blocked_paths:
        assert _is_ignored_by_dockerignore(path, lines), f"Expected ignored path: {path}"

    retained_paths = (
        ".env.example",
        "requirements.txt",
        "app/main.py",
        "app/static/index.html",
        "data/chunks.json",
        "data/figure_descriptions.json",
        "data/index/chunks.faiss",
        "scripts/ingest.py",
        "Machine_Learning_Essentials.pdf",
    )
    for path in retained_paths:
        assert not _is_ignored_by_dockerignore(path, lines), f"Runtime path blocked: {path}"


def test_dockerfile_syntax_copy_targets_and_security() -> None:
    """Verify Dockerfile instructions, COPY targets, non-root user, healthcheck, and CMD."""
    dockerfile_path = PROJECT_ROOT / "Dockerfile"
    dockerignore_lines = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert dockerfile_path.is_file(), "Dockerfile is missing."

    instructions = _merge_dockerfile_continuations(dockerfile_path.read_text(encoding="utf-8"))
    directives: dict[str, list[str]] = {}
    for inst in instructions:
        parts = inst.split(None, 1)
        assert len(parts) == 2, f"Malformed Dockerfile instruction: {inst}"
        directives.setdefault(parts[0].upper(), []).append(parts[1].strip())

    assert directives.get("FROM"), "Dockerfile must define a FROM base image."
    assert any("python:3.11" in img for img in directives["FROM"])
    assert directives.get("WORKDIR") == ["/app"]

    copy_args = directives.get("COPY", [])
    assert len(copy_args) >= 5, "Dockerfile must copy requirements, app, data, scripts, and PDF."
    copied_sources: list[str] = []
    for raw_copy in copy_args:
        tokens = [tok for tok in raw_copy.split() if not tok.startswith("--")]
        assert len(tokens) >= 2, f"Malformed COPY instruction: {raw_copy}"
        src = tokens[0]
        copied_sources.append(src)
        assert (PROJECT_ROOT / src).exists(), f"Dockerfile COPY source does not exist: {src}"
        assert not _is_ignored_by_dockerignore(
            src.rstrip("/"), dockerignore_lines
        ), f"Dockerfile COPY source is blocked by .dockerignore: {src}"

    for expected_src in (
        "requirements.txt",
        "app",
        "data",
        "scripts",
        "Machine_Learning_Essentials.pdf",
    ):
        assert expected_src in copied_sources

    users = directives.get("USER", [])
    assert users, "Dockerfile must specify a non-root USER."
    assert users[-1].lower() not in {"root", "0"}

    exposed = " ".join(directives.get("EXPOSE", [])).split()
    assert "8000" in exposed

    healthchecks = directives.get("HEALTHCHECK", [])
    assert healthchecks, "Dockerfile must define a HEALTHCHECK instruction."
    assert "/health" in healthchecks[-1]
    assert "urllib.request.urlopen" in healthchecks[-1]

    cmds = directives.get("CMD", [])
    assert cmds, "Dockerfile must define a CMD instruction."
    assert "uvicorn" in cmds[-1] and "app.main:app" in cmds[-1]


def test_docker_compose_structure_and_runtime_settings() -> None:
    """Verify docker-compose.yml service, port mapping, optional env_file, and healthcheck."""
    compose_path = PROJECT_ROOT / "docker-compose.yml"
    assert compose_path.is_file(), "docker-compose.yml is missing."

    parsed = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    assert isinstance(parsed, dict)
    services = parsed.get("services")
    assert isinstance(services, dict) and "ml-essentials-rag" in services

    service = services["ml-essentials-rag"]
    assert "8000:8000" in [str(port) for port in service.get("ports", [])]

    env_files = service.get("env_file", [])
    assert isinstance(env_files, list)
    assert any(
        isinstance(entry, dict)
        and entry.get("path") == ".env"
        and entry.get("required") is False
        for entry in env_files
    ), "Compose env_file must allow optional .env with required: false."

    environment = service.get("environment", {})
    assert isinstance(environment, dict)
    pdf_path_val = str(environment.get("PDF_PATH", ""))
    assert pdf_path_val == "Machine_Learning_Essentials.pdf"
    assert (PROJECT_ROOT / pdf_path_val).is_file()

    healthcheck = service.get("healthcheck", {})
    assert isinstance(healthcheck, dict)
    hc_test = healthcheck.get("test", [])
    assert isinstance(hc_test, list) and len(hc_test) >= 3
    assert any("/health" in str(item) for item in hc_test)


def test_ast_dependency_completeness_against_requirements() -> None:
    """Parse Python AST, meaning abstract syntax tree, imports across app/ and scripts/."""
    stdlib_names = set(sys.stdlib_module_names) | set(sys.builtin_module_names)
    declared = _parse_requirements(PROJECT_ROOT / "requirements.txt")
    declared_set = set(declared)

    discovered_imports: dict[str, set[str]] = {}
    file_count = 0
    for folder in ("app", "scripts"):
        for py_file in sorted((PROJECT_ROOT / folder).rglob("*.py")):
            file_count += 1
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            rel_path = py_file.relative_to(PROJECT_ROOT).as_posix()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        discovered_imports.setdefault(top, set()).add(rel_path)
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module:
                        top = node.module.split(".")[0]
                        discovered_imports.setdefault(top, set()).add(rel_path)

    assert file_count >= 12
    missing: list[str] = []
    for mod_name in sorted(discovered_imports):
        if mod_name in stdlib_names or mod_name in {"app", "scripts", "__future__"}:
            continue
        dist_name = _normalize_dist_name(IMPORT_TO_DIST.get(mod_name, mod_name))
        if dist_name in declared_set:
            continue
        providers = _find_transitive_providers(dist_name, declared)
        if not providers:
            missing.append(f"{mod_name} -> {dist_name}")

    assert not missing, f"Third-party imports missing from requirements.txt: {missing}"


def test_runtime_figure_catalog_loads_without_vision_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify runtime figure catalog loads from committed JSON without calling any VLM, meaning vision-language model."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    def _forbid_vlm(*args: Any, **kwargs: Any) -> str:
        raise AssertionError("Vision API must not run during runtime figure loading.")

    monkeypatch.setattr("app.visuals.generate_figure_description_via_vlm", _forbid_vlm)

    settings = get_settings()
    assert settings.gemini_api_key == ""
    assert settings.groq_api_key == ""

    direct_records = load_figures(settings.figure_descriptions_path)
    runtime_records = _load_figures_catalog(settings)

    assert len(direct_records) == 18
    assert len(runtime_records) == 18
    assert [rec.label for rec in runtime_records] == list(EXPECTED_FIGURE_LABELS)

    for rec in runtime_records:
        assert isinstance(rec, FigureRecord)
        assert rec.description.strip()
        assert "\u2014" not in rec.description
        assert (PROJECT_ROOT / rec.image_path).is_file()


def test_cleanroom_audit_report_schema_and_style() -> None:
    """Verify cleanroom_docker_audit.json schema, smoke contracts, runtime probe, and zero em-dashes."""
    assert AUDIT_REPORT_PATH.is_file(), "cleanroom_docker_audit.json is missing."
    raw_text = AUDIT_REPORT_PATH.read_text(encoding="utf-8")
    assert "\u2014" not in raw_text, "Em-dash found in cleanroom_docker_audit.json."

    audit = json.loads(raw_text)
    required_top_keys = {
        "audit_metadata",
        "container_runtime_probe",
        "cleanroom_execution",
        "static_audits",
        "summary",
    }
    assert required_top_keys.issubset(set(audit.keys()))

    probe = audit["container_runtime_probe"]
    assert probe["docker_available"] == (shutil.which("docker") is not None)
    assert probe["podman_available"] == (shutil.which("podman") is not None)
    if not probe["docker_available"] and not probe["podman_available"]:
        assert probe["status"] == "NO_CONTAINER_RUNTIME"
        assert "docker" in probe["limitation_note"].lower()
        assert "podman" in probe["limitation_note"].lower()

    cleanroom = audit["cleanroom_execution"]
    env_info = cleanroom["env_verification"]
    assert env_info["materialized_from"] == ".env.example"
    assert env_info["gemini_api_key_empty"] is True
    assert env_info["groq_api_key_empty"] is True
    assert env_info["llm_provider"] == "auto"
    assert env_info["vision_api_key_present"] is False
    assert cleanroom["isolated_project_root_verified"] is True

    health = cleanroom["health_check"]
    assert health["http_status"] == 200
    assert health["passed"] is True
    payload = health["payload"]
    assert payload["status"] == "ok"
    assert payload["pdf_readable"] is True
    assert payload["pdf_pages"] == 48
    assert payload["chunks_indexed"] == 228
    assert payload["tables_indexed"] == 15
    assert payload["figures_indexed"] == 18

    hc_probe = cleanroom["dockerfile_healthcheck_probe"]
    assert hc_probe["exit_code"] == 0
    assert hc_probe["passed"] is True

    fig_verify = cleanroom["figure_catalog_zero_vlm_verification"]
    assert fig_verify["figures_loaded"] == 18
    assert fig_verify["visual_api_probe_status"] == 200
    assert fig_verify["vision_api_invoked"] is False

    smoke_tests = cleanroom["smoke_tests"]
    assert len(smoke_tests) == 4
    by_id = {entry["id"]: entry for entry in smoke_tests}
    assert set(by_id.keys()) == {
        "smoke_table_a11",
        "smoke_figure_711",
        "smoke_house_price_p16",
        "smoke_out_of_book_k8s",
    }

    for entry in smoke_tests:
        assert entry["http_status"] == 200
        assert entry["passed"] is True
        validated = AskResponse.model_validate(entry["response"])
        assert validated.answer.strip()
        assert "\u2014" not in validated.answer

    assert by_id["smoke_out_of_book_k8s"]["response"]["sources"] == []
    assert "$179,500" in by_id["smoke_house_price_p16"]["response"]["answer"]
    assert cleanroom["cleanup_verified"]["uvicorn_terminated"] is True
    assert cleanroom["cleanup_verified"]["temp_dir_removed"] is True

    static_audits = audit["static_audits"]
    assert static_audits["dockerignore_audit"]["passed"] is True
    assert static_audits["dockerfile_audit"]["passed"] is True
    assert static_audits["compose_audit"]["passed"] is True
    assert static_audits["ast_dependency_audit"]["all_dependencies_satisfied"] is True
    assert static_audits["ast_dependency_audit"]["missing_dependencies"] == []

    summary = audit["summary"]
    assert summary["overall_passed"] is True
    assert summary["smoke_tests_passed"] == 4
    assert summary["smoke_tests_total"] == 4
    assert summary["zero_missing_dependencies"] is True
    assert summary["zero_em_dashes"] is True


def test_docker_and_audit_files_contain_zero_em_dashes() -> None:
    """Confirm zero em-dash characters appear across container and audit files."""
    checked_files = (
        PROJECT_ROOT / ".dockerignore",
        PROJECT_ROOT / "Dockerfile",
        PROJECT_ROOT / "docker-compose.yml",
        AUDIT_REPORT_PATH,
        Path(__file__).resolve(),
    )
    for file_path in checked_files:
        text = file_path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Em-dash found in {file_path.name}"
