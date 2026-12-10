# Machine Learning Essentials PDF RAG Service

A production FastAPI retrieval-augmented generation (RAG) service grounded exclusively in `Machine_Learning_Essentials.pdf` (48 pages, 9 chapters, 1 appendix, 15 tables, 18 vector-drawn figures, 29 formulas, and 10 worked numerical examples).

## Quick Start

### Local Python Execution

```bash
pip install -r requirements.txt
cp .env.example .env
# Optional: set GEMINI_API_KEY or GROQ_API_KEY in .env for cloud inference.
# Without an external API key or Ollama server, the service runs Qwen/Qwen2.5-1.5B-Instruct locally.
python scripts/ingest.py
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Committed extraction artifacts (`data/extracted_pages.json`, `data/tables.json`, `data/figure_descriptions.json`, `data/chunks.json`, `data/figures/*.png`, `data/tables/*.png`, and `data/index/*`) allow immediate startup without a runtime vision API key.

### Docker Execution

```bash
docker compose up --build
```

The container exposes `http://localhost:8000`, validates readiness via `GET /health`, and serves the web interface at `GET /`.

## API Contract

### `POST /ask`

Request JSON:

```json
{
  "question": "Loan tree: income above 40k, debt ratio 0.5. Approve?"
}
```

Response JSON:

```json
{
  "answer": "No, reject. In Figure 7.1.1 (Section 7.1 Decision Trees, page 33), node 'Income above 40k?' evaluates to yes (income is above 40k); then node 'Debt ratio above 0.45?' evaluates to yes because debt ratio 0.5 satisfies 0.5 > 0.45 (True), reaching the Reject leaf.",
  "sources": [
    {
      "section": "7.1 Decision Trees",
      "page": 33,
      "type": "figure",
      "label": "Figure 7.1.1"
    }
  ]
}
```

- `page` is always the 1-based PDF page index (`1` to `48`), never the printed book footer number.
- `type` is restricted to `"text"`, `"table"`, `"figure"`, or `"formula"`.
- `label` holds the table or figure number (for example, `"Table A.1.1"`, `"Figure 7.1.1"`) or `""`.
- Empty or whitespace-only questions return HTTP `422`.
- Out-of-book questions state that the textbook does not cover the topic and return `"sources": []`.
- Telemetry headers (`X-Latency-Ms`, `X-Retrieval-Latency-Ms`, `X-LLM-Latency-Ms`, `X-LLM-Provider`, `X-LLM-Model`, `X-Prompt-Tokens`, `X-Completion-Tokens`, `X-Estimated-Cost-USD`, `X-Math-Engine-Used`) expose observability without modifying the `/ask` JSON payload.

### Additional Endpoints

- `GET /health`: Service readiness, PDF integrity check, indexed counts, active language model, and cumulative latency and cost totals.
- `GET /`: Apple Keynote porcelain web interface displaying grounded answers alongside cropped 300-DPI figure and table previews.
- `GET /api/visuals/{label}`: Structured table rows and high-resolution preview asset URLs for the web interface.

## Key Engineering Choices

### Tables (`app/visuals.py`)

Fourteen of the 15 textbook tables use LaTeX `booktabs`, meaning horizontal rules (`toprule`, `midrule`, `bottomrule`) without vertical cell borders and with hyphen-wrapped cells. Coordinate-guided extraction parses header x-intervals, clusters body rows vertically, rejoins soft hyphens, and saves each table as both Markdown and structured JSON (`data/tables.json`) plus a 300-DPI PNG preview (`data/tables/`). Section attribution resolves from the `<Chapter>.<Section>` label prefix so top-of-page floats keep exact section metadata.

### Vector-Drawn Figures (`app/visuals.py`)

All 18 figures are drawn directly as PDF vector primitives rather than stored as embedded images. The pipeline isolates multi-figure pages (pages 27 and 39) and mixed figure-table pages, renders every figure with its caption at 300 DPI into `data/figures/`, extracts interior vector text spans, and stores verified factual descriptions plus structured graph elements in `data/figure_descriptions.json`. An optional offline helper (`generate_figure_description_via_vlm`) supports regenerating descriptions through `GEMINI_API_KEY`.

### Structure-Aware Chunking and Hybrid Search (`app/chunker.py`, `app/retriever.py`)

- **Chunk size and overlap**: Prose chunks target `600` characters (ceiling `950` characters) with `120` characters of trailing sentence overlap strictly within a single `(page, section)`. This window matches `BAAI/bge-small-en-v1.5` retrieval precision while preventing page-boundary or section-boundary citation drift.
- **Atomic preservation**: Tables, figures, formulas, and worked examples are never split across chunk boundaries. Table chunks pair the Markdown grid with explicit row-column key-value statements for dual semantic and lexical matching.
- **Hybrid retrieval**: Exact inner-product dense search in `faiss.IndexFlatIP`, meaning a flat vector similarity index, fuses with `BM25Okapi`, meaning a lexical term-frequency ranker, via Reciprocal Rank Fusion (RRF), meaning a rank-aggregation rule summing `1 / (60 + rank)` across both lists plus an explicit label match boost.

### Deterministic Math and Grounded Verification (`app/math_engine.py`, `app/structured_grounding.py`, `app/synthesizer.py`)

- Calculation questions run through an abstract syntax tree (AST), meaning a parsed expression tree, evaluator without calling Python `eval()`. Only numeric literals, arithmetic operators, bound book parameters, and whitelisted `math` functions execute, with symbolic verification via `sympy`.
- Relational table projection (`data/tables.json`) and general decision-tree traversal (`FigureRecord.structured_elements`) guard against small-model row conflation and threshold inversion.
- LLM providers configure via environment variables (`LLM_PROVIDER=auto|gemini|groq|ollama|local_hf`), defaulting to `gemini` or `groq` when keys exist, `ollama` when running locally, and `Qwen/Qwen2.5-1.5B-Instruct` otherwise.

## Testing

```bash
python -m pytest tests/ -v
python scripts/evaluate_benchmark.py --base-url http://127.0.0.1:8000
```

Automated tests (`78` unit and integration tests) and live 24-question benchmark results are documented in [TEST_REPORT.md](TEST_REPORT.md).

## Current Limitations

- Local CPU inference on `Qwen/Qwen2.5-1.5B-Instruct` averages roughly 25 to 35 seconds per in-book query; configuring `GEMINI_API_KEY`, `GROQ_API_KEY`, or GPU-backed Ollama lowers response latency below 2 seconds.
- When a question matches both a prose callout and an adjacent table on the same page (such as page 18 standardisation versus `Table 3.5.1`), small local models occasionally cite only the table chunk rather than both chunks.
- Multi-step word problems requiring algebraic rearrangement outside the textbook's explicit equations rely on the language model to supply a valid JSON formula for AST evaluation.
