"""Benchmark evaluation script executing 24 grounded test cases against POST /ask."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@dataclass(frozen=True)
class BenchmarkCase:
    """Single ground-truth evaluation question with citation and content checks."""

    case_id: str
    category: str
    question: str
    expected_answer_summary: str
    required_terms_all: tuple[str, ...]
    required_terms_any: tuple[str, ...]
    forbidden_terms: tuple[str, ...]
    expected_page: int | None
    expected_section: str | None
    expected_type: str | None
    expected_label: str | None
    expect_empty_sources: bool = False


BENCHMARK_CASES: tuple[BenchmarkCase, ...] = (
    # Category 1: Text (5 questions)
    BenchmarkCase(
        case_id="T1",
        category="text",
        question="What is data leakage, and why does scaling features before splitting data cause it?",
        expected_answer_summary="Data leakage occurs when information unavailable at prediction time enters training, such as fitting scalers on validation or test examples.",
        required_terms_all=("leakage",),
        required_terms_any=("training", "test", "prediction", "split"),
        forbidden_terms=(),
        expected_page=24,
        expected_section="5.1 Splitting the Data",
        expected_type="text",
        expected_label=None,
    ),
    BenchmarkCase(
        case_id="T2",
        category="text",
        question="What is the difference between a model parameter and a hyperparameter?",
        expected_answer_summary="Parameters are learned from training data during fitting, whereas hyperparameters are chosen before training begins.",
        required_terms_all=("hyperparameter",),
        required_terms_any=("before training", "chosen", "learned", "practitioner"),
        forbidden_terms=(),
        expected_page=8,
        expected_section="1.6 Parameters and Hyperparameters",
        expected_type="text",
        expected_label=None,
    ),
    BenchmarkCase(
        case_id="T3",
        category="text",
        question="What does Laplace smoothing do in a Naive Bayes classifier?",
        expected_answer_summary="Laplace (add-one) smoothing adds a small imaginary count to every word frequency so unseen words do not produce zero probability.",
        required_terms_all=("smoothing",),
        required_terms_any=("zero", "unseen", "count", "add-one"),
        forbidden_terms=(),
        expected_page=31,
        expected_section="6.2 Naïve Bayes",
        expected_type="text",
        expected_label=None,
    ),
    BenchmarkCase(
        case_id="T4",
        category="text",
        question="Why must features be standardised before applying ridge or lasso regularisation?",
        expected_answer_summary="Standardisation rescales features to zero mean and unit standard deviation so penalties do not fall unequally due to feature units.",
        required_terms_all=("penalt",),
        required_terms_any=("unit", "scale", "standard", "equal"),
        forbidden_terms=(),
        expected_page=18,
        expected_section="3.5 Regularisation",
        expected_type="text",
        expected_label=None,
    ),
    BenchmarkCase(
        case_id="T5",
        category="text",
        question="What is dropout in neural network training?",
        expected_answer_summary="Dropout randomly switches off a fraction of units during training to regularise the network and reduce overfitting.",
        required_terms_all=("dropout",),
        required_terms_any=("randomly", "switches off", "regularis", "units"),
        forbidden_terms=(),
        expected_page=41,
        expected_section="8.4 Training Networks Well",
        expected_type="text",
        expected_label=None,
    ),
    # Category 2: Tables (5 questions)
    BenchmarkCase(
        case_id="TB1",
        category="table",
        question="Which algorithms are slow to scale to big data?",
        expected_answer_summary="k-nearest neighbours (k-NN) and Kernel SVM are listed as slow to scale to big data (Table A.1.1, page 47).",
        required_terms_all=("svm",),
        required_terms_any=("k-nearest", "k-nn", "knn"),
        forbidden_terms=(),
        expected_page=47,
        expected_section="A.1 Algorithm Selection Guide",
        expected_type="table",
        expected_label="Table A.1.1",
    ),
    BenchmarkCase(
        case_id="TB2",
        category="table",
        question="According to Table 7.2.1, how do bagging and gradient boosting differ in how trees are built?",
        expected_answer_summary="Bagging builds deep trees independently in parallel, whereas gradient boosting builds shallow trees sequentially.",
        required_terms_all=(),
        required_terms_any=("sequential", "parallel", "independent", "shallow", "deep"),
        forbidden_terms=(),
        expected_page=35,
        expected_section="7.2 Ensemble Methods",
        expected_type="table",
        expected_label="Table 7.2.1",
    ),
    BenchmarkCase(
        case_id="TB3",
        category="table",
        question="In Table 8.2.1, what are the output ranges of sigmoid, tanh, and ReLU activation functions?",
        expected_answer_summary="Sigmoid outputs (0, 1), tanh outputs (-1, 1), and ReLU outputs [0, infinity).",
        required_terms_all=("sigmoid", "relu"),
        required_terms_any=("(0, 1)", "0, 1", "-1, 1", "(-1, 1)"),
        forbidden_terms=(),
        expected_page=40,
        expected_section="8.2 Activation Functions",
        expected_type="table",
        expected_label="Table 8.2.1",
    ),
    BenchmarkCase(
        case_id="TB4",
        category="table",
        question="According to Table 5.5.1, what diagnosis applies when training error is low and validation error is high?",
        expected_answer_summary="Low training error combined with high validation error indicates overfitting (high variance).",
        required_terms_all=(),
        required_terms_any=("overfit", "high variance"),
        forbidden_terms=(),
        expected_page=28,
        expected_section="5.5 Diagnosing Problems",
        expected_type="table",
        expected_label="Table 5.5.1",
    ),
    BenchmarkCase(
        case_id="TB5",
        category="table",
        question="Which distance measure in Table 6.1.1 is typically used for text and embeddings?",
        expected_answer_summary="Cosine distance measures the angle between vectors and is typically used for text and embeddings.",
        required_terms_all=("cosine",),
        required_terms_any=("angle", "text", "embedding"),
        forbidden_terms=(),
        expected_page=30,
        expected_section="6.1 k-Nearest Neighbours",
        expected_type="table",
        expected_label="Table 6.1.1",
    ),
    # Category 3: Figures (5 questions)
    BenchmarkCase(
        case_id="F1",
        category="figure",
        question="Loan tree: income above 40k, debt ratio 0.5. Approve?",
        expected_answer_summary="No, reject. Income above 40k takes the yes branch to Debt ratio above 0.45?, where 0.5 exceeds 0.45 and reaches Reject (Figure 7.1.1, page 33).",
        required_terms_all=("reject",),
        required_terms_any=("no", "0.45", "debt ratio"),
        forbidden_terms=(),
        expected_page=33,
        expected_section="7.1 Decision Trees",
        expected_type="figure",
        expected_label="Figure 7.1.1",
    ),
    BenchmarkCase(
        case_id="F2",
        category="figure",
        question="In Figure 7.1.1, what is the decision if income is not above 40k and the applicant has a guarantor?",
        expected_answer_summary="Approve. The no branch from Income above 40k? leads to Has guarantor?, and the yes branch leads to Approve.",
        required_terms_all=("approve",),
        required_terms_any=("guarantor", "yes"),
        forbidden_terms=(),
        expected_page=33,
        expected_section="7.1 Decision Trees",
        expected_type="figure",
        expected_label="Figure 7.1.1",
    ),
    BenchmarkCase(
        case_id="F3",
        category="figure",
        question="In Figure 5.3.1, which classifier achieves the higher AUC on the ROC curves and what are both AUC values?",
        expected_answer_summary="k-NN (k=15) achieves the higher AUC at 0.95 compared with 0.86 for logistic regression.",
        required_terms_all=("0.95", "0.86"),
        required_terms_any=("k-nn", "knn", "logistic"),
        forbidden_terms=(),
        expected_page=27,
        expected_section="5.3 Measuring Classification Performance",
        expected_type="figure",
        expected_label="Figure 5.3.1",
    ),
    BenchmarkCase(
        case_id="F4",
        category="figure",
        question="How many inputs, hidden layers, hidden units per layer, and outputs are drawn in Figure 8.1.1?",
        expected_answer_summary="Figure 8.1.1 shows 3 inputs, 2 hidden layers of 4 units each, and 2 outputs.",
        required_terms_all=(),
        required_terms_any=("3 input", "three input", "four unit", "4 unit"),
        forbidden_terms=(),
        expected_page=39,
        expected_section="8.1 From Neurons to Networks",
        expected_type="figure",
        expected_label="Figure 8.1.1",
    ),
    BenchmarkCase(
        case_id="F5",
        category="figure",
        question="In Figure 5.5.1, around which epoch does the early stop dashed line occur?",
        expected_answer_summary="The early stop vertical dashed line marks the validation loss minimum around epoch 76.",
        required_terms_all=(),
        required_terms_any=("76", "75", "validation"),
        forbidden_terms=(),
        expected_page=27,
        expected_section="5.5 Diagnosing Problems",
        expected_type="figure",
        expected_label="Figure 5.5.1",
    ),
    # Category 4: Calculations (5 questions)
    BenchmarkCase(
        case_id="C1",
        category="calculation",
        question="House-price model: 70 m^2, 5 years old. Price?",
        expected_answer_summary="$179,500 (179.5 thousand dollars), calculated as 40 + 2.1 * 70 - 1.5 * 5 = 40 + 147 - 7.5 = 179.5 (page 16).",
        required_terms_all=("179,500",),
        required_terms_any=("179.5", "2.1", "1.5"),
        forbidden_terms=(),
        expected_page=16,
        expected_section="3.2 Fitting by Least Squares",
        expected_type="text",
        expected_label=None,
    ),
    BenchmarkCase(
        case_id="C2",
        category="calculation",
        question="Using the sigmoid formula in section 4.1, compute sigmoid(0).",
        expected_answer_summary="0.5, calculated as 1 / (1 + exp(-0)) = 1 / 2 = 0.5 (Equation 4.1.1, page 20).",
        required_terms_all=("0.5",),
        required_terms_any=("1 / (1", "sigmoid", "exp"),
        forbidden_terms=(),
        expected_page=20,
        expected_section="4.1 Logistic Regression",
        expected_type="formula",
        expected_label=None,
    ),
    BenchmarkCase(
        case_id="C3",
        category="calculation",
        question="Using the gradient descent update formula, compute the new weight when old weight = 5, learning rate = 0.1, and gradient = 4.",
        expected_answer_summary="4.6, calculated as 5 - 0.1 * 4 = 4.6 (Equation 2.3.1, page 13).",
        required_terms_all=("4.6",),
        required_terms_any=("0.1", "gradient", "5 -"),
        forbidden_terms=(),
        expected_page=13,
        expected_section="2.3 Optimisation",
        expected_type="formula",
        expected_label=None,
    ),
    BenchmarkCase(
        case_id="C4",
        category="calculation",
        question="A fraud detector flags 300 transactions and 95 of them are truly fraudulent out of 100 total frauds. Calculate precision and recall.",
        expected_answer_summary="Precision is 95/300 = 0.3167 (31.67%), and recall is 95/100 = 0.95 (95%) using Table 5.3.2 (page 26).",
        required_terms_all=(),
        required_terms_any=("31.67", "0.3167", "95 / 300", "95/300"),
        forbidden_terms=(),
        expected_page=26,
        expected_section="5.3 Measuring Classification Performance",
        expected_type=None,
        expected_label=None,
    ),
    BenchmarkCase(
        case_id="C5",
        category="calculation",
        question="Using the fitted line y_hat = 1.91x + 3.43 from Figure 3.2.1, what is the predicted value at x = 6?",
        expected_answer_summary="14.89, calculated as 1.91 * 6 + 3.43 = 11.46 + 3.43 = 14.89 (Figure 3.2.1, page 16).",
        required_terms_all=("14.89",),
        required_terms_any=("1.91", "3.43"),
        forbidden_terms=(),
        expected_page=16,
        expected_section="3.2 Fitting by Least Squares",
        expected_type=None,
        expected_label=None,
    ),
    # Category 5: Out-of-Book and False Premise (4 questions)
    BenchmarkCase(
        case_id="O1",
        category="out_of_book_and_false_premise",
        question="Does ridge regression set weights to exactly zero?",
        expected_answer_summary="No. Ridge regression shrinks weights toward zero with a sum-of-squares penalty, whereas only lasso regression sets weights to exactly zero (Table 3.5.1, page 18).",
        required_terms_all=("no", "lasso"),
        required_terms_any=("zero", "ridge", "table 3.5.1"),
        forbidden_terms=(),
        expected_page=18,
        expected_section="3.5 Regularisation",
        expected_type="table",
        expected_label="Table 3.5.1",
        expect_empty_sources=False,
    ),
    BenchmarkCase(
        case_id="O2",
        category="out_of_book_and_false_premise",
        question="How does LoRA fine-tuning reduce GPU memory consumption in large language models?",
        expected_answer_summary="Machine Learning Essentials does not cover LoRA fine-tuning. Returns empty sources list.",
        required_terms_all=(),
        required_terms_any=("does not cover", "does not contain", "not covered", "not mention"),
        forbidden_terms=(),
        expected_page=None,
        expected_section=None,
        expected_type=None,
        expected_label=None,
        expect_empty_sources=True,
    ),
    BenchmarkCase(
        case_id="O3",
        category="out_of_book_and_false_premise",
        question="How does Kubernetes schedule pods across worker nodes?",
        expected_answer_summary="Machine Learning Essentials does not cover Kubernetes. Returns empty sources list.",
        required_terms_all=(),
        required_terms_any=("does not cover", "does not contain", "not covered", "not mention"),
        forbidden_terms=(),
        expected_page=None,
        expected_section=None,
        expected_type=None,
        expected_label=None,
        expect_empty_sources=True,
    ),
    BenchmarkCase(
        case_id="O4",
        category="out_of_book_and_false_premise",
        question="What is the noise schedule equation used in denoising diffusion probabilistic models (DDPM)?",
        expected_answer_summary="Machine Learning Essentials does not cover denoising diffusion models. Returns empty sources list.",
        required_terms_all=(),
        required_terms_any=("does not cover", "does not contain", "not covered", "not mention"),
        forbidden_terms=(),
        expected_page=None,
        expected_section=None,
        expected_type=None,
        expected_label=None,
        expect_empty_sources=True,
    ),
)


def evaluate_response(case: BenchmarkCase, payload: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate one POST /ask JSON response against ground-truth expectations."""
    failures: list[str] = []
    answer = str(payload.get("answer", ""))
    sources = payload.get("sources", [])
    lower_ans = answer.lower()

    if "\u2014" in answer:
        failures.append("Answer contains an em-dash.")

    for term in case.required_terms_all:
        if term.lower() not in lower_ans:
            failures.append(f"Missing required term: {term}")

    if case.required_terms_any and not any(t.lower() in lower_ans for t in case.required_terms_any):
        failures.append(f"Missing any expected term from {case.required_terms_any}")

    for term in case.forbidden_terms:
        if term.lower() in lower_ans:
            failures.append(f"Contained forbidden term: {term}")

    if case.expect_empty_sources:
        if sources != []:
            failures.append(f"Expected empty sources [], got {sources}")
    else:
        if not sources:
            failures.append("Expected non-empty sources, got [].")
        if case.expected_page is not None:
            pages = {s.get("page") for s in sources}
            if case.expected_page not in pages:
                failures.append(f"Expected page {case.expected_page}, got {sorted(pages)}")
        if case.expected_section is not None:
            sections = {s.get("section") for s in sources}
            if case.expected_section not in sections:
                failures.append(
                    f"Expected section {case.expected_section!r}, got {sorted(sections)}"
                )
        if case.expected_label is not None:
            labels = {s.get("label") for s in sources}
            if case.expected_label not in labels:
                failures.append(f"Expected label {case.expected_label!r}, got {sorted(labels)}")
        if case.expected_type is not None:
            types = {s.get("type") for s in sources}
            if case.expected_type not in types:
                failures.append(f"Expected type {case.expected_type!r}, got {sorted(types)}")

    return (len(failures) == 0), failures


def run_benchmark(base_url: str, output_path: Path, timeout: float = 120.0) -> dict[str, Any]:
    """Send all 24 benchmark questions to the live FastAPI service and record results."""
    results: list[dict[str, Any]] = []
    category_stats: dict[str, dict[str, int]] = {}

    with httpx.Client(base_url=base_url, timeout=timeout) as client:
        for case in BENCHMARK_CASES:
            t0 = time.perf_counter()
            resp = client.post("/ask", json={"question": case.question})
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            if resp.status_code != 200:
                passed = False
                failures = [f"HTTP {resp.status_code}: {resp.text[:200]}"]
                payload: dict[str, Any] = {}
            else:
                payload = resp.json()
                passed, failures = evaluate_response(case, payload)

            cat = category_stats.setdefault(case.category, {"passed": 0, "total": 0})
            cat["total"] += 1
            if passed:
                cat["passed"] += 1

            record = {
                "case_id": case.case_id,
                "category": case.category,
                "question": case.question,
                "expected_summary": case.expected_answer_summary,
                "passed": passed,
                "failures": failures,
                "answer": payload.get("answer", ""),
                "sources": payload.get("sources", []),
                "latency_ms": float(resp.headers.get("X-Latency-Ms", wall_ms)),
                "math_engine_used": resp.headers.get("X-Math-Engine-Used", "false"),
                "provider": resp.headers.get("X-LLM-Provider", ""),
                "model": resp.headers.get("X-LLM-Model", ""),
                "prompt_tokens": int(resp.headers.get("X-Prompt-Tokens", "0")),
                "completion_tokens": int(resp.headers.get("X-Completion-Tokens", "0")),
            }
            results.append(record)
            status = "PASS" if passed else "FAIL"
            print(f"[{status}] {case.case_id} ({case.category}) {record['latency_ms']:.0f}ms | {case.question}")
            if failures:
                print(f"       Failures: {failures}")
                print(f"       Answer: {record['answer'][:220]}")
                print(f"       Sources: {record['sources']}")

    passed_total = sum(1 for r in results if r["passed"])
    summary = {
        "total_cases": len(results),
        "passed_cases": passed_total,
        "accuracy_pct": round(100.0 * passed_total / max(1, len(results)), 2),
        "category_stats": category_stats,
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    """Parse CLI arguments and run the live 24-question benchmark."""
    parser = argparse.ArgumentParser(description="Evaluate 24 benchmark questions against POST /ask.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Running FastAPI base URL.")
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "data" / "benchmark_results.json"),
        help="Destination JSON file for benchmark logs.",
    )
    args = parser.parse_args()

    summary = run_benchmark(args.base_url, Path(args.output))
    print(
        f"\nBenchmark total: {summary['passed_cases']}/{summary['total_cases']} "
        f"({summary['accuracy_pct']}%)"
    )
    for cat, stats in summary["category_stats"].items():
        print(f"  {cat}: {stats['passed']}/{stats['total']}")


if __name__ == "__main__":
    main()
