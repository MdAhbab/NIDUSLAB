# AI tool usage disclosure

This document discloses every AI agent and model used to build and verify this service. It separates AI-drafted scaffolding from manually verified code. It also records rejected AI proposals and concrete mistakes caught during testing.

## AI tools and models used

Development used Gemini coding and reasoning agents alongside two open-weights local models. The agents drafted shared architectural contracts in `app/config.py` and `app/contracts.py`. They implemented parallel modules across `app/extractor.py`, `app/visuals.py`, `app/chunker.py`, `app/retriever.py`, `app/math_engine.py`, `app/structured_grounding.py`, `app/synthesizer.py`, `app/main.py`, and `app/static/*`. Agents verified 18 rasterized 300-DPI, meaning dots per inch, figure PNGs for `data/figure_descriptions.json`. They created `pytest` and benchmark suites in `tests/*`, ran failure forensics, and audited documentation.

Two local open-weights models run inside the service at inference time. `BAAI/bge-small-en-v1.5` (`sentence-transformers`) generates deterministic 384-dimensional dense vector embeddings for hybrid retrieval. `Qwen/Qwen2.5-1.5B-Instruct` (`transformers`) is the default local CPU fallback language model when `GEMINI_API_KEY`, `GROQ_API_KEY`, and local Ollama are absent. Offline evaluation logs in `tests/eval_results_raw.json` and `tests/eval_results_final.json` ran on that local CPU fallback.

| Tool or model | Interface or package | Project role |
| :---- | :---- | :---- |
| Gemini coding and reasoning agents | Multi-agent coding workflow | Contract drafting (`app/config.py`, `app/contracts.py`), parallel module implementation (`app/*`, `app/static/*`), 18-figure visual verification, `pytest` and benchmark creation (`tests/*`), failure forensics, documentation audits |
| `BAAI/bge-small-en-v1.5` | `sentence-transformers` | Deterministic local 384-dimensional dense vector embeddings for hybrid retrieval |
| `Qwen/Qwen2.5-1.5B-Instruct` | `transformers` | Default local CPU fallback language model during offline evaluation (`tests/eval_results_raw.json`, `tests/eval_results_final.json`) |

## AI-generated versus manually verified components

AI agents drafted initial backend routes, frontend web templates, PDF parsing scripts, and unit test skeletons. That drafted layer covered FastAPI route boilerplate and static HTML/CSS/JS layout templates in `app/static/*`. Agents also produced initial documentation drafts before manual review.

The developer set strict data invariants and audited extracted textbook artifacts manually. Printed page footers run from `1` to `44`; physical PDF pages run from `1` to `48`. After verifying this four-page offset, the developer enforced 1-based physical PDF page indexing (`1` to `48`) across citations. The developer required canonical `<Chapter>.<Section>` float section lookup so top-of-page LaTeX floats keep exact provenance. All 18 cropped 300-DPI figures (`data/figures/*.png`) were audited manually against `data/figure_descriptions.json`. The developer also directed the multi-provider fallback order (`gemini`, `groq`, `ollama`, `local_hf`).

Manual debugging against raw live HTTP evaluation logs drove the final accuracy corrections. Those fixes resolved table fallthrough (`Table 7.2.1` to `Table A.1.1`) and multi-column table projection (`Table 5.5.1`). They added corpus-grounded out-of-book filtering and demoted unanswered `Exercises` chunks during retrieval. Deterministic Python AST, meaning abstract syntax tree, math evaluation in `app/math_engine.py` was extended to vector regression metrics. It computes MSE, meaning mean squared error, and RMSE, meaning root mean squared error, directly in Python. These verified fixes raised live evaluation accuracy from `21/28` in the baseline to `28/28` in the final run.

## Rejected AI proposal and technical rationale

The primary rejected proposal was running default `pdfplumber.extract_tables()` line-intersection extraction across all 15 textbook tables. PDF inspection showed that 14 of 15 tables use LaTeX `booktabs`, meaning horizontal table rules without vertical cell borders. Many cells also hold soft-hyphenated wrapped text such as `Linear / logistic re-\ngression`. Default line-intersection extraction split or merged columns across those borderless grids. The service instead uses coordinate-guided header x-intervals, vertical row clustering, soft-hyphen rejoining, and cell-level verification tests.

A secondary rejected proposal was forcing strict nested JSON output from `Qwen/Qwen2.5-1.5B-Instruct` on local CPU. During local testing, the 1.5-billion-parameter model emitted malformed nested dictionary strings. It also conflated rows across 8-row `Table A.1.1`. Local synthesis instead uses plain-text output with a trailing `CITED:` marker. Deterministic structured verification in `app/structured_grounding.py` validates every table and figure claim against extracted records.

## Concrete AI mistake and verification method

The first concrete defect appeared in `app/llm.py` during CPU `bfloat16`, meaning 16-bit brain floating-point format, detection. The initial AI implementation tested CPU `bfloat16` support by multiplying two `2x2` tensors. On AVX2, meaning Advanced Vector Extensions 2, CPUs without hardware `avx512_bf16`, PyTorch runs slow scalar software emulation. Because scalar emulation succeeds without error, the test returned `True` and caused roughly 100-second query latencies. Live server timing and a `torch` matrix-multiplication micro-benchmark caught this defect. Ten `float32` multiplications finished in `1.72 s`; ten `bfloat16` multiplications took over `30 s`. `_supports_cpu_bfloat16` was fixed to inspect `torch.__config__.show()` for `avx512_bf16` or `amx_bf16`. On hosts without those hardware flags, CPU inference defaults to Intel MKL, meaning Math Kernel Library, `float32`.

A second group of AI defects surfaced in `app/structured_grounding.py` and `app/synthesizer.py` during first-pass evaluation. The 28-question live HTTP evaluation suite (`tests/run_eval.py`, logged in `tests/eval_results_raw.json`) passed `21/28` questions and failed `7`. Those seven baseline failures were `TABLE-02`, `TABLE-03`, `TABLE-05`, `OOB-04`, `OOB-05`, `FP-02`, and `FP-03`. The same run also recorded a `116.2`-second non-deterministic fallback on `CALC-05`.

Direct inspection of `tests/eval_results_raw.json` isolated five root causes behind those seven failures. First, `Property` tables returned empty cell constraints; paraphrased responses therefore dropped exact values on `TABLE-02`. Second, explicit-label table scoping was absent, so `Table 7.2.1` fell through to `Table A.1.1` on `TABLE-03`. Third, entity-table filtering skipped column `0` on `Table 5.5.1` and returned `Training error` instead of `Diagnosis` (`TABLE-05`). Fourth, 28 static out-of-scope regular expressions missed `PPO`, meaning Proximal Policy Optimization, and `AdamW` (`OOB-04`, `OOB-05`). Fifth, unpenalized `7. Exercises` chunks outranked Section `7.3` and caused false abstentions on `FP-02` and `FP-03`. Missing vector `MSE` and `RMSE` AST detectors also forced the slow `CALC-05` fallback. Generalizable fixes raised live accuracy to `28/28` (`100.0%`) in `tests/eval_results_final.json`.
