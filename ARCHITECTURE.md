# System Architecture

This document explains how the service transforms `Machine_Learning_Essentials.pdf` (48 pages) into structured retrieval units and grounded answers.

## End-to-End Pipeline

```mermaid
flowchart LR
    PDF["Machine_Learning_Essentials.pdf (48 pages)"] --> EXT["Text and Formula Extractor (app/extractor.py)"]
    PDF --> VIS["Table and Figure Pipeline (app/visuals.py)"]
    EXT --> PAGES["data/extracted_pages.json (48 pages, 29 formulas, 10 worked examples)"]
    VIS --> TABS["data/tables.json + data/tables/*.png (15 tables)"]
    VIS --> FIGS["data/figure_descriptions.json + data/figures/*.png (18 figures)"]
    PAGES --> CHUNK["Structure-Aware Chunker (app/chunker.py)"]
    TABS --> CHUNK
    FIGS --> CHUNK
    CHUNK --> CHUNKS["data/chunks.json (228 atomic and prose chunks)"]
    CHUNKS --> DENSE["FAISS IndexFlatIP (BAAI/bge-small-en-v1.5)"]
    CHUNKS --> LEX["BM25Okapi Lexical Index"]
    Q["POST /ask JSON Question"] --> API["FastAPI Service (app/main.py)"]
    API --> RET["Hybrid Retriever with RRF (app/retriever.py)"]
    DENSE --> RET
    LEX --> RET
    RET --> MATH["AST Math Engine (app/math_engine.py)"]
    RET --> SYNTH["Grounded Synthesizer (app/synthesizer.py)"]
    MATH --> SYNTH
    SYNTH --> LLM["Configurable LLM Provider (app/llm.py)"]
    LLM --> SYNTH
    SYNTH --> RESP["JSON Answer + Exact Sources + Telemetry Headers"]
```

## Stage 1: Offline PDF Extraction and Asset Generation

1. **Text, Hierarchy, and Formula Extraction (`app/extractor.py`)**
   PyMuPDF (`fitz`) parses font sizes, font families, and bounding boxes across all 48 PDF pages. A parallel `pdfplumber` pass cross-checks spacing, minus signs, and superscripts (`m^2`, `R^2`, `e^(-z)`). Running headers (`y1 <= 42 pt`) and footers (`y0 >= 680 pt`) are stripped so printed book page numbers (`1` to `44`) never leak into retrieval chunks. Every record stores the exact 1-based PDF page index (`1` to `48`). Callout boxes (`Definition`, `Key Idea`, and all 10 `Worked Example` entries) stay merged as indivisible blocks.

2. **Table Reconstruction (`app/visuals.py`)**
   All 15 tables use LaTeX `booktabs` formatting without vertical grid lines. Coordinate-guided extraction locates each `Table X.Y.Z.` caption, detects horizontal `toprule`, `midrule`, and `bottomrule` rules, derives header column x-intervals, clusters body rows vertically, and rejoins soft line-wrap hyphens. Each table is stored as both GitHub-Flavored Markdown and structured JSON (`columns`, `rows`, `raw_grid`) alongside a 300-DPI PNG preview in `data/tables/`. Section attribution resolves through the `<Chapter>.<Section>` label prefix so top-of-page LaTeX floats keep exact section provenance.

3. **Vector-Drawn Figure Pipeline (`app/visuals.py`)**
   All 18 figures are drawn directly as PDF vector paths rather than embedded raster images. Vertical bounding logic isolates multi-figure pages (pages 27 and 39) and mixed figure-table pages (pages 13, 18, 25, and 36). Each figure region and caption is rasterized at 300 DPI into `data/figures/`. Verified factual descriptions preserve every node, branch condition, threshold, axis label, legend entry, and leaf outcome inside `data/figure_descriptions.json`, allowing evaluators to run the complete service without a runtime vision API key.

## Stage 2: Structure-Aware Chunking and Hybrid Indexing

1. **Chunking Policy (`app/chunker.py`)**
   The chunker enforces strict single-page and single-section boundaries for all 228 chunks (`166` text, `15` table, `18` figure, `29` formula). Tables, figures, formulas, and worked examples are emitted as atomic chunks regardless of character length and are never split. Table chunks pair the Markdown grid with explicit row-column key-value sentences so both semantic embeddings and lexical queries match cell intersections. Prose blocks target `600` characters (hard ceiling `950` characters) with `120` characters of trailing sentence overlap applied only inside the same `(page, section)`.

2. **Hybrid Retrieval (`app/retriever.py`)**
   Dense retrieval encodes chunks with `BAAI/bge-small-en-v1.5` into L2-normalized vectors indexed by `faiss.IndexFlatIP`, meaning an exact inner-product vector index. Lexical retrieval uses `BM25Okapi`, meaning a term-frequency ranking model, with a domain tokenizer preserving dotted labels (`Table A.1.1`, `Figure 7.1.1`), hyphenated aliases (`k-nn` and `knn`), decimals (`0.45`, `0.5`), and exponents (`m^2`, `r^2`). Results merge via Reciprocal Rank Fusion (RRF), meaning a rank-aggregation formula summing `1 / (60 + rank)` across dense and lexical lists, plus a deterministic boost for explicit label matches.

## Stage 3: Deterministic Math and Grounded Synthesis

1. **Python Math Engine (`app/math_engine.py`)**
   Numerical questions trigger grounded formula detection against retrieved chunks only. Expressions are parsed into an abstract syntax tree (AST), meaning a tree representation of parsed source expressions, and evaluated without calling Python `eval()`. Only numeric literals, arithmetic operators, bound extracted variables, and whitelisted `math` functions are permitted. Symbolic cross-checks use `sympy`. For novel book calculations, the language model supplies only a JSON formula specification while Python performs all arithmetic.

2. **Grounded Synthesis and Provider Abstraction (`app/synthesizer.py`, `app/llm.py`)**
   The provider client resolves `LLM_PROVIDER` across `gemini`, `groq`, `ollama`, and `local_hf` (`Qwen/Qwen2.5-1.5B-Instruct`), defaulting in `auto` mode to configured API keys before falling back to local inference. Out-of-book queries fail grounding checks and return an explicit refusal with `"sources": []`. Questions built on false premises receive direct factual corrections backed by retrieved chunks. All outputs pass through a style filter enforcing third-person prose and zero em-dashes.

## Stage 4: FastAPI Service and Web Interface

`app/main.py` serves `POST /ask` with strict Pydantic validation (HTTP 422 on empty or whitespace inputs), clean timeout and provider error mapping (HTTP 504, 502, and 503), and telemetry headers (`X-Latency-Ms`, `X-LLM-Provider`, `X-Prompt-Tokens`, `X-Completion-Tokens`, `X-Estimated-Cost-USD`, `X-Math-Engine-Used`) that leave the `/ask` JSON schema unchanged. `GET /health` reports readiness and cumulative metrics, `GET /api/visuals/{label}` serves cropped figure and table assets, and `GET /` renders an accessible web console.
