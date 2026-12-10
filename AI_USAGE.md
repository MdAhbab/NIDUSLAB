# AI Tool Usage Disclosure

This document records how AI coding and reasoning tools were used during design, implementation, and verification of this project.

## AI Tools Used and Tasks Assigned

1. **Gemini Reasoning and Coding Agents**
   - Architectural planning, PDF layout inspection, and shared Pydantic integration contract definition (`app/config.py`, `app/contracts.py`).
   - Parallel module implementation across five bounded workspaces: PDF text and formula extraction (`app/extractor.py`), table and vector-drawn figure processing (`app/visuals.py`), structure-aware chunking and hybrid retrieval (`app/chunker.py`, `app/retriever.py`), deterministic Python math and synthesis (`app/math_engine.py`, `app/llm.py`, `app/synthesizer.py`), and FastAPI service, web interface, and Docker packaging (`app/main.py`, `app/static/*`, `Dockerfile`).
   - Visual inspection of all 18 rasterized 300-DPI figure images to verify nodes, thresholds, axes, legends, and branch outcomes in `data/figure_descriptions.json`.
   - Automated unit test, integration test, and 24-question benchmark scripting (`tests/*`, `scripts/evaluate_benchmark.py`).

2. **Local Open-Weights Retrieval and Inference Models**
   - `BAAI/bge-small-en-v1.5` via `sentence-transformers` for deterministic local dense embeddings.
   - `Qwen/Qwen2.5-1.5B-Instruct` via `transformers` as the offline local fallback language model when cloud API keys (`GEMINI_API_KEY`, `GROQ_API_KEY`) or Ollama are absent.

## Division Between AI-Generated Code and Developer Engineering Decisions

- **Primarily AI-drafted components**: Initial boilerplate for extraction scripts, FastAPI route handlers, accessible CSS container-query table rules, unit test scaffolding, and documentation drafts.
- **Developer-directed design constraints, audits, and refinements**:
  - Enforcing strict PDF page indexing (`1` to `48`) after verifying the four-page offset between printed footer numbers (`1` to `44`) and physical PDF pages.
  - Requiring canonical `<Chapter>.<Section>` float section lookup so LaTeX top-of-page floats (`Figure 3.4.1`, `Figure 5.3.1`) never inherit an adjacent section heading.
  - Designing the multi-provider cascade (`gemini`, `groq`, `ollama`, `local_hf`) so evaluators can run the service immediately with or without external API keys.
  - Enforcing strict third-person objective technical prose, zero em-dashes, and clean workspace organization across `project/`, `extra/`, and `deliverables/`.

## One AI Suggestion Rejected and Technical Rationale

- **Rejected proposal**: Using default `pdfplumber.extract_tables()` directly as the primary table extractor across all 15 textbook tables.
- **Reason for rejection**: Direct PDF inspection showed that 14 of the 15 tables use LaTeX `booktabs` formatting, meaning horizontal rules (`toprule`, `midrule`, `bottomrule`) with zero vertical cell borders and hyphenated multi-line wraps (`Linear / logistic re-\ngression`). Default line-based extraction splits or merges columns on `booktabs` grids. The implementation instead uses coordinate-guided header x-intervals, vertical row clustering, soft-hyphen rejoining, and explicit ground-truth cell tests across all 15 tables.

## One AI Mistake Identified and How Verification Caught It

- **Mistake observed**: In `app/llm.py`, the initial AI implementation tested CPU `bfloat16` compatibility by multiplying two `2x2` `bfloat16` tensors. Because PyTorch succeeds via scalar software emulation on AVX2 CPUs without hardware `avx512_bf16` support, the check returned `True` and ran local CPU inference roughly 20 times slower (~100 seconds per query) than Intel MKL `float32`.
- **Detection and fix**: Live server timing and a direct `torch` matrix-multiplication micro-benchmark (`1.72 s` for ten `float32` multiplications versus over 30 seconds for `bfloat16`) exposed the software-emulation bottleneck. `_supports_cpu_bfloat16` was updated to check `torch.__config__.show()` for genuine `avx512_bf16` or `amx_bf16` hardware capability and default to MKL `float32` on AVX2 hosts. A second defect caught by the live 24-question benchmark (`F4`: secondary `Table 8.2.1` overriding `Figure 8.1.1`) was resolved with an explicit figure-priority guard in `app/structured_grounding.py`.
