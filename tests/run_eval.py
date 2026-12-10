"""Reproducible live HTTP evaluation harness for POST /ask against benchmark questions."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.contracts import (
    EXPECTED_FIGURE_LABELS,
    EXPECTED_TABLE_LABELS,
    normalize_section_title,
)

DEFAULT_QUESTIONS_PATH = "tests/benchmark_questions.json"
DEFAULT_OUTPUT_PATH = "tests/eval_results_raw.json"
DEFAULT_STAGE = "raw_first_pass"
DEFAULT_PORT = 8011
DEFAULT_BASE_URL = f"http://127.0.0.1:{DEFAULT_PORT}"
REQUEST_TIMEOUT_SECONDS = 180.0
SERVER_STARTUP_TIMEOUT_SECONDS = 60.0

VALID_SOURCE_TYPES = frozenset({"text", "table", "figure", "formula"})
VALID_BOOK_LABELS = frozenset(EXPECTED_TABLE_LABELS) | frozenset(EXPECTED_FIGURE_LABELS)
ABSTENTION_PHRASES: tuple[str, ...] = (
    "does not cover",
    "does not contain",
    "not covered",
    "not mention",
    "no information",
    "outside the scope",
)
TELEMETRY_HEADERS: tuple[str, ...] = (
    "X-Latency-Ms",
    "X-Retrieval-Latency-Ms",
    "X-LLM-Latency-Ms",
    "X-LLM-Provider",
    "X-LLM-Model",
    "X-Prompt-Tokens",
    "X-Completion-Tokens",
    "X-Estimated-Cost-USD",
    "X-Math-Engine-Used",
)


def _resolve_input_path(raw_path: str) -> Path:
    """Resolve an input file path relative to the working directory or project root."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    if candidate.exists():
        return candidate.resolve()
    return (PROJECT_ROOT / candidate).resolve()


def _resolve_output_path(raw_path: str) -> Path:
    """Resolve an output file path cleanly relative to the project root when appropriate."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    if Path.cwd().resolve() == PROJECT_ROOT.resolve():
        return (PROJECT_ROOT / candidate).resolve()
    if candidate.parts and candidate.parts[0] == "tests":
        return (PROJECT_ROOT / candidate).resolve()
    return candidate.resolve()


def _matches_required_term(term: str, text: str) -> bool:
    """Check whether a required token appears in the answer text."""
    cleaned = term.strip().lower()
    if not cleaned:
        return True
    haystack = text.lower()
    if cleaned.isalpha() and len(cleaned) <= 3:
        return re.search(rf"\b{re.escape(cleaned)}\b", haystack) is not None
    return cleaned in haystack


def _matches_forbidden_term(term: str, text: str) -> bool:
    """Check whether a forbidden token appears in the answer using word boundaries."""
    cleaned = term.strip().lower()
    if not cleaned:
        return False
    haystack = text.lower()
    start_anchor = r"\b" if (cleaned[0].isalnum() or cleaned[0] == "_") else r"(?<!\w)"
    end_anchor = r"\b" if (cleaned[-1].isalnum() or cleaned[-1] == "_") else r"(?!\w)"
    return re.search(rf"{start_anchor}{re.escape(cleaned)}{end_anchor}", haystack) is not None


def _compute_percentile(values: list[float], percentile: float) -> float:
    """Compute a linear-interpolated percentile such as p95, meaning 95th percentile."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    position = (percentile / 100.0) * (len(ordered) - 1)
    lower_idx = math.floor(position)
    upper_idx = math.ceil(position)
    if lower_idx == upper_idx:
        return round(ordered[lower_idx], 2)
    fraction = position - lower_idx
    interpolated = ordered[lower_idx] + fraction * (ordered[upper_idx] - ordered[lower_idx])
    return round(interpolated, 2)


def validate_response_schema(http_status: int, payload: Any) -> tuple[bool, list[str]]:
    """Validate HTTP 200 status and exact JSON schema compliance for POST /ask."""
    errors: list[str] = []
    if http_status != 200:
        errors.append(f"Expected HTTP 200 status, received HTTP {http_status}.")
        return False, errors

    if not isinstance(payload, dict):
        errors.append("Response body is not a JSON object.")
        return False, errors

    top_keys = set(payload.keys())
    if top_keys != {"answer", "sources"}:
        errors.append(f"Top-level JSON keys must be ['answer', 'sources'], got {sorted(top_keys)}.")

    answer = payload.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        errors.append("Field 'answer' must be a non-empty string.")
    elif "\u2014" in answer:
        errors.append("Field 'answer' contains a forbidden em-dash character.")

    sources = payload.get("sources")
    if not isinstance(sources, list):
        errors.append("Field 'sources' must be a list.")
    else:
        for idx, source in enumerate(sources):
            if not isinstance(source, dict):
                errors.append(f"Source entry {idx} must be a JSON object.")
                continue
            source_keys = set(source.keys())
            if source_keys != {"section", "page", "type", "label"}:
                errors.append(
                    f"Source entry {idx} has invalid keys: {sorted(source_keys)}."
                )
            section = source.get("section")
            if not isinstance(section, str) or not section.strip():
                errors.append(f"Source entry {idx} has an invalid 'section' value.")
            page = source.get("page")
            if type(page) is not int or not (1 <= page <= 48):
                errors.append(f"Source entry {idx} has out-of-range 'page': {page!r}.")
            source_type = source.get("type")
            if source_type not in VALID_SOURCE_TYPES:
                errors.append(f"Source entry {idx} has invalid 'type': {source_type!r}.")
            label = source.get("label")
            if not isinstance(label, str) or (
                label != "" and label not in VALID_BOOK_LABELS
            ):
                errors.append(f"Source entry {idx} has invalid 'label': {label!r}.")

    return (len(errors) == 0), errors


def grade_response(
    question_item: dict[str, Any],
    http_status: int,
    payload: Any,
) -> tuple[bool, bool, list[str]]:
    """Grade one POST /ask response for schema compliance, facts, and provenance."""
    schema_valid, failure_reasons = validate_response_schema(http_status, payload)
    if http_status != 200 or not isinstance(payload, dict):
        return False, False, failure_reasons

    answer = payload.get("answer") if isinstance(payload.get("answer"), str) else ""
    raw_sources = payload.get("sources") if isinstance(payload.get("sources"), list) else []
    source_dicts = [entry for entry in raw_sources if isinstance(entry, dict)]
    expect_abstention = bool(question_item.get("expect_abstention", False))

    if expect_abstention:
        if raw_sources != []:
            failure_reasons.append(
                f"Abstention question returned non-empty sources: {raw_sources}."
            )
        answer_lower = answer.lower()
        if not any(phrase in answer_lower for phrase in ABSTENTION_PHRASES):
            failure_reasons.append(
                "Abstention answer did not contain a recognized refusal phrase."
            )
        for term in question_item.get("forbidden_terms") or []:
            if _matches_forbidden_term(str(term), answer):
                failure_reasons.append(f"Answer contained forbidden term: {term!r}.")
        passed = schema_valid and len(failure_reasons) == 0
        return passed, schema_valid, failure_reasons

    if not raw_sources:
        failure_reasons.append("Grounded question returned an empty sources list.")

    for term in question_item.get("required_all") or []:
        if not _matches_required_term(str(term), answer):
            failure_reasons.append(f"Answer missed required term: {term!r}.")

    raw_groups = question_item.get("required_any_groups") or []
    if raw_groups and all(isinstance(item, str) for item in raw_groups):
        groups: list[list[str]] = [[str(item) for item in raw_groups]]
    else:
        groups = [
            [str(token) for token in group]
            for group in raw_groups
            if isinstance(group, list) and len(group) > 0
        ]
    for group in groups:
        if not any(_matches_required_term(token, answer) for token in group):
            failure_reasons.append(
                f"Answer missed all candidate terms in group: {group!r}."
            )

    for term in question_item.get("forbidden_terms") or []:
        if _matches_forbidden_term(str(term), answer):
            failure_reasons.append(f"Answer contained forbidden term: {term!r}.")

    if "acceptable_pages" in question_item:
        acceptable_pages = [
            int(page) for page in (question_item.get("acceptable_pages") or [])
        ]
    else:
        expected_page = question_item.get("expected_page")
        acceptable_pages = [int(expected_page)] if expected_page is not None else []

    if acceptable_pages:
        returned_pages = [
            src.get("page") for src in source_dicts if type(src.get("page")) is int
        ]
        if not any(page in acceptable_pages for page in returned_pages):
            failure_reasons.append(
                f"Sources missed acceptable pages {acceptable_pages}; "
                f"received {sorted(set(returned_pages))}."
            )

    if "acceptable_sections" in question_item:
        acceptable_sections = [
            str(sec).strip()
            for sec in (question_item.get("acceptable_sections") or [])
            if str(sec).strip()
        ]
    else:
        expected_section = str(question_item.get("expected_section") or "").strip()
        acceptable_sections = [expected_section] if expected_section else []

    if acceptable_sections:
        normalized_expected = {
            normalize_section_title(sec) for sec in acceptable_sections
        }
        returned_sections = [
            normalize_section_title(str(src.get("section", "")))
            for src in source_dicts
            if isinstance(src.get("section"), str) and str(src.get("section")).strip()
        ]
        if not any(sec in normalized_expected for sec in returned_sections):
            failure_reasons.append(
                f"Sources missed acceptable sections {sorted(normalized_expected)}; "
                f"received {sorted(set(returned_sections))}."
            )

    if "acceptable_types" in question_item:
        acceptable_types = [
            str(item).strip()
            for item in (question_item.get("acceptable_types") or [])
            if str(item).strip()
        ]
    else:
        expected_type = str(question_item.get("expected_type") or "").strip()
        acceptable_types = [expected_type] if expected_type else []

    if acceptable_types:
        returned_types = [
            str(src.get("type", ""))
            for src in source_dicts
            if isinstance(src.get("type"), str)
        ]
        if not any(stype in acceptable_types for stype in returned_types):
            failure_reasons.append(
                f"Sources missed acceptable types {acceptable_types}; "
                f"received {sorted(set(returned_types))}."
            )

    expected_label = str(question_item.get("expected_label") or "").strip()
    if expected_label:
        returned_labels = [
            str(src.get("label", "")).strip()
            for src in source_dicts
            if isinstance(src.get("label"), str)
        ]
        if expected_label not in returned_labels:
            failure_reasons.append(
                f"Sources missed expected label {expected_label!r}; "
                f"received {sorted(set(returned_labels))}."
            )

    passed = schema_valid and len(failure_reasons) == 0
    return passed, schema_valid, failure_reasons


def load_benchmark_questions(questions_path: Path) -> list[dict[str, Any]]:
    """Read and validate benchmark question items from JSON."""
    raw_data = json.loads(questions_path.read_text(encoding="utf-8"))
    if isinstance(raw_data, dict) and isinstance(raw_data.get("questions"), list):
        items = raw_data["questions"]
    elif isinstance(raw_data, list):
        items = raw_data
    else:
        raise ValueError(
            f"Benchmark file {questions_path} must contain a 'questions' list."
        )
    valid_items = [item for item in items if isinstance(item, dict)]
    if not valid_items:
        raise ValueError(f"Benchmark file {questions_path} contains zero question entries.")
    return valid_items


def _read_log_tail(log_file: Any, max_bytes: int = 4000) -> str:
    """Read trailing diagnostic output from a temporary subprocess log file."""
    try:
        log_file.flush()
        log_file.seek(0)
        raw_bytes = log_file.read()
        return raw_bytes[-max_bytes:].decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


def _wait_for_server_health(
    base_url: str,
    process: subprocess.Popen[bytes],
    log_file: Any,
    timeout_seconds: float = SERVER_STARTUP_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Poll GET /health until HTTP 200 arrives or startup times out."""
    deadline = time.monotonic() + timeout_seconds
    health_url = f"{base_url.rstrip('/')}/health"
    while time.monotonic() < deadline:
        exit_code = process.poll()
        if exit_code is not None:
            tail = _read_log_tail(log_file)
            raise RuntimeError(
                f"Spawned uvicorn server exited early with code {exit_code}. Output: {tail}"
            )
        try:
            response = httpx.get(health_url, timeout=5.0)
            if response.status_code == 200:
                data = response.json()
                return data if isinstance(data, dict) else {}
        except Exception:
            pass
        time.sleep(0.5)

    tail = _read_log_tail(log_file)
    raise RuntimeError(
        f"Server at {health_url} did not return HTTP 200 within {timeout_seconds}s. "
        f"Output: {tail}"
    )


def _probe_existing_health(base_url: str) -> dict[str, Any]:
    """Query GET /health on a running server to capture provider telemetry."""
    try:
        response = httpx.get(f"{base_url.rstrip('/')}/health", timeout=10.0)
        if response.status_code == 200:
            data = response.json()
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def _extract_telemetry_headers(headers: httpx.Headers) -> dict[str, str]:
    """Extract canonical telemetry headers returned by POST /ask."""
    captured: dict[str, str] = {}
    for header_name in TELEMETRY_HEADERS:
        if header_name in headers:
            captured[header_name] = headers[header_name]
    return captured


def _build_category_summary(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate pass counts, accuracy, and mean latency by question category."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for entry in results:
        category = str(entry.get("category") or "uncategorized")
        grouped.setdefault(category, []).append(entry)

    summary: dict[str, dict[str, Any]] = {}
    for category, entries in grouped.items():
        total = len(entries)
        passed = sum(1 for item in entries if item["passed"])
        failed = total - passed
        latencies = [float(item["latency_ms"]) for item in entries]
        summary[category] = {
            "total": total,
            "passed": passed,
            "failed": failed,
            "accuracy_pct": round((100.0 * passed / total) if total > 0 else 0.0, 2),
            "mean_latency_ms": round(statistics.fmean(latencies), 2) if latencies else 0.0,
        }
    return summary


def run_evaluation(
    questions_path: Path,
    output_path: Path,
    stage: str,
    base_url: str,
    spawn_server: bool = False,
    port: int = DEFAULT_PORT,
    request_timeout: float = REQUEST_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Execute all benchmark questions against POST /ask and persist the report JSON."""
    questions = load_benchmark_questions(questions_path)
    process: subprocess.Popen[bytes] | None = None
    log_file: Any = None
    health_snapshot: dict[str, Any] = {}

    try:
        if spawn_server:
            log_file = tempfile.TemporaryFile(mode="w+b")
            command = [
                sys.executable,
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ]
            process = subprocess.Popen(
                command,
                cwd=str(PROJECT_ROOT),
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
            health_snapshot = _wait_for_server_health(
                base_url=base_url,
                process=process,
                log_file=log_file,
            )
        else:
            health_snapshot = _probe_existing_health(base_url)

        llm_provider = str(health_snapshot.get("llm_provider") or "")
        llm_model = str(health_snapshot.get("llm_model") or "")
        results: list[dict[str, Any]] = []

        with httpx.Client(base_url=base_url, timeout=request_timeout) as client:
            for item in questions:
                question_id = str(item.get("id") or "")
                category = str(item.get("category") or "uncategorized")
                question_text = str(item.get("question") or "")
                expected_answer = str(item.get("expected_answer") or "")

                started = time.perf_counter()
                http_status = 0
                payload: Any = None
                captured_headers: dict[str, str] = {}
                transport_error: str | None = None

                try:
                    response = client.post("/ask", json={"question": question_text})
                    wall_ms = round((time.perf_counter() - started) * 1000.0, 2)
                    http_status = int(response.status_code)
                    captured_headers = _extract_telemetry_headers(response.headers)
                    if captured_headers.get("X-LLM-Provider"):
                        llm_provider = captured_headers["X-LLM-Provider"]
                    if captured_headers.get("X-LLM-Model"):
                        llm_model = captured_headers["X-LLM-Model"]
                    try:
                        payload = response.json()
                    except ValueError:
                        payload = None
                except httpx.HTTPError as exc:
                    wall_ms = round((time.perf_counter() - started) * 1000.0, 2)
                    transport_error = f"HTTP client error ({type(exc).__name__}): {exc}"

                if transport_error is not None:
                    passed = False
                    schema_valid = False
                    failure_reasons = [transport_error]
                    answer_text = ""
                    sources_list: list[Any] = []
                else:
                    passed, schema_valid, failure_reasons = grade_response(
                        question_item=item,
                        http_status=http_status,
                        payload=payload,
                    )
                    if isinstance(payload, dict):
                        raw_answer = payload.get("answer")
                        answer_text = raw_answer if isinstance(raw_answer, str) else ""
                        raw_sources = payload.get("sources")
                        sources_list = raw_sources if isinstance(raw_sources, list) else []
                    else:
                        answer_text = ""
                        sources_list = []

                record = {
                    "id": question_id,
                    "category": category,
                    "question": question_text,
                    "expected_answer": expected_answer,
                    "passed": passed,
                    "schema_valid": schema_valid,
                    "failure_reasons": failure_reasons,
                    "http_status": http_status,
                    "answer": answer_text,
                    "sources": sources_list,
                    "headers": captured_headers,
                    "latency_ms": wall_ms,
                }
                results.append(record)

                status_label = "PASS" if passed else "FAIL"
                print(
                    f"[{status_label}] {question_id} ({category}) "
                    f"HTTP {http_status} {wall_ms:.1f}ms | {question_text}"
                )
                if failure_reasons:
                    print(f"       Failures: {failure_reasons}")
    finally:
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        if log_file is not None:
            try:
                log_file.close()
            except Exception:
                pass

    total_questions = len(results)
    passed_questions = sum(1 for entry in results if entry["passed"])
    failed_questions = total_questions - passed_questions
    schema_violations_count = sum(1 for entry in results if not entry["schema_valid"])
    latencies = [float(entry["latency_ms"]) for entry in results]

    summary: dict[str, Any] = {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "stage": stage,
        "base_url": base_url,
        "llm_provider": llm_provider or "unknown",
        "llm_model": llm_model or "unknown",
        "total_questions": total_questions,
        "passed_questions": passed_questions,
        "failed_questions": failed_questions,
        "overall_accuracy_pct": round(
            (100.0 * passed_questions / total_questions) if total_questions > 0 else 0.0,
            2,
        ),
        "mean_latency_ms": round(statistics.fmean(latencies), 2) if latencies else 0.0,
        "median_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "p95_latency_ms": _compute_percentile(latencies, 95.0),
        "schema_violations_count": schema_violations_count,
        "category_summary": _build_category_summary(results),
        "results": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the command-line parser for the evaluation harness."""
    parser = argparse.ArgumentParser(
        description="Evaluate live POST /ask responses against benchmark questions."
    )
    parser.add_argument(
        "--questions",
        default=DEFAULT_QUESTIONS_PATH,
        help="Path to the benchmark questions JSON file.",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_PATH,
        help="Destination path for the evaluation summary JSON.",
    )
    parser.add_argument(
        "--stage",
        default=DEFAULT_STAGE,
        help="Evaluation stage label recorded in the summary report.",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="Base URL of the target FastAPI service.",
    )
    parser.add_argument(
        "--spawn-server",
        action="store_true",
        help="Spawn a local uvicorn server automatically and stop it after completion.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help="TCP port used when --spawn-server starts uvicorn.",
    )
    return parser


def main() -> None:
    """Parse CLI arguments, execute the evaluation run, and print summary metrics."""
    parser = build_arg_parser()
    args = parser.parse_args()

    base_url = args.base_url
    if args.spawn_server and base_url == DEFAULT_BASE_URL and args.port != DEFAULT_PORT:
        base_url = f"http://127.0.0.1:{args.port}"

    questions_path = _resolve_input_path(args.questions)
    output_path = _resolve_output_path(args.output)

    summary = run_evaluation(
        questions_path=questions_path,
        output_path=output_path,
        stage=args.stage,
        base_url=base_url,
        spawn_server=bool(args.spawn_server),
        port=int(args.port),
    )

    print(
        f"\nStage '{summary['stage']}': {summary['passed_questions']}/{summary['total_questions']} "
        f"passed ({summary['overall_accuracy_pct']}%), "
        f"mean={summary['mean_latency_ms']}ms, "
        f"median={summary['median_latency_ms']}ms, "
        f"p95={summary['p95_latency_ms']}ms, "
        f"schema_violations={summary['schema_violations_count']}"
    )
    for category, stats in summary["category_summary"].items():
        print(
            f"  {category}: {stats['passed']}/{stats['total']} "
            f"({stats['accuracy_pct']}%), mean={stats['mean_latency_ms']}ms"
        )
    print(f"Saved report to: {output_path}")


if __name__ == "__main__":
    main()
