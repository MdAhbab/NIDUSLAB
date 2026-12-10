# Machine Learning Essentials PDF retrieval service

This FastAPI service implements RAG, meaning retrieval-augmented generation, grounded strictly in `Machine_Learning_Essentials.pdf`. The textbook has 48 pages, 9 chapters, and 1 appendix. Its corpus contains 15 tables, 18 vector-drawn figures, 29 formulas, and 10 worked examples.

On the 28-question benchmark in `tests/eval_results_final.json`, the service passes `28/28` queries (`100.0%`). Latency averages `25792.19 ms` on local CPU, with a median of `26646.06 ms`. The p95, meaning 95th percentile, latency is `58032.50 ms`, with `0` schema violations. That final pass improves over the `21/28` (`75.0%`) baseline averaging `30151.84 ms` in `tests/eval_results_raw.json`.

## Local setup and startup

Local setup creates a Python virtual environment (`venv`), installs `requirements.txt`, and copies `.env.example` to `.env`. The following Linux and macOS commands configure the environment and launch the server.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Optional: rebuild extraction artifacts and indices from the PDF
# python scripts/ingest.py
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

On Windows PowerShell, the activation and file-copy commands use PowerShell syntax instead.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Optional: rebuild extraction artifacts and indices from the PDF
# python scripts/ingest.py
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Committed files in `data/figure_descriptions.json`, `data/tables.json`, and `data/index/*` allow immediate startup without a runtime vision API key. Running `python scripts/ingest.py` is optional because those artifacts ship inside the repository. Without cloud API keys or a local Ollama server, `LLM_PROVIDER=auto` selects `Qwen/Qwen2.5-1.5B-Instruct` locally.

## Docker deployment

Docker Compose builds the `python:3.11-slim` image and exposes port `8000`.

```bash
docker compose up --build
```

Direct Docker commands build and run the same container without Compose.

```bash
docker build -t ml-essentials-rag .
docker run --rm -p 8000:8000 --env-file .env ml-essentials-rag
```

The `--env-file .env` flag is optional when using default offline settings. The container exposes port `8000`, validates readiness via `GET /health`, and serves the web interface at `GET /`.

## Environment configuration

Runtime settings load from `.env` or process environment variables in `app/config.py`. Every variable declared in `.env.example` is listed below.

| Variable | Default | Purpose |
| :---- | :---- | :---- |
| `LLM_PROVIDER` | `auto` | Provider mode: `auto`, `gemini`, `groq`, `ollama`, or `local_hf`. |
| `GEMINI_API_KEY` | empty | Google Gemini API key; activates Gemini under `LLM_PROVIDER=auto`. |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model name used when Gemini is active. |
| `GROQ_API_KEY` | empty | Groq API key; activates Groq when Gemini is unset. |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq model name used when Groq is active. |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Base URL for a local or remote Ollama server. |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Ollama model tag requested during local server inference. |
| `LOCAL_HF_MODEL` | `Qwen/Qwen2.5-1.5B-Instruct` | Hugging Face instruction model used for offline CPU fallback. |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence-transformer encoder used for dense vector indexing. |
| `PDF_PATH` | `Machine_Learning_Essentials.pdf` | Path to the reference textbook PDF file. |
| `LLM_TIMEOUT_SECONDS` | `30` | Timeout in seconds for language model inference calls. |
| `HOST` | `0.0.0.0` | Network bind address for the Uvicorn HTTP server. |
| `PORT` | `8000` | TCP port exposed by the FastAPI application. |

## API usage

The `curl` command below submits a decision-tree query to `POST /ask`.

```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Loan tree: income above 40k, debt ratio 0.5. Approve?"}'
```

The live run recorded in `tests/eval_results_final.json` returned the following JSON response.

```json
{
  "answer": "No. According to the extracted information from the machine learning essentials, the loan tree's traversal shows that if the income is above 40k and the debt ratio is above 0.45, the loan will be rejected.",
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

### Response contract and endpoints

Each citation object in `sources` has four validated fields: `section`, `page`, `type`, and `label`. The `page` field is the 1-based PDF page index from `1` to `48`. Printed book footer numbers are excluded. The `type` field allows only `"text"`, `"table"`, `"figure"`, or `"formula"`. The `label` field stores `"Table X.Y.Z"`, `"Figure X.Y.Z"`, or an empty string `""`.

Empty or whitespace-only questions fail Pydantic validation with HTTP `422`. Out-of-book queries abstain explicitly and return `"sources": []`.

| Endpoint | Method | Behavior |
| :---- | :---- | :---- |
| `/ask` | `POST` | Returns grounded `answer` and `sources` JSON for one question. |
| `/health` | `GET` | Reports PDF status, indexed counts, active model, and latency totals. |
| `/` | `GET` | Serves the web interface displaying answers and visual preview crops. |
| `/api/visuals/{label}` | `GET` | Returns structured table rows, figure descriptions, and preview image URLs. |

### Telemetry headers

Each `POST /ask` response emits `X-*` observability headers without altering the JSON payload.

| Header | Description |
| :---- | :---- |
| `X-Latency-Ms` | Total request duration in milliseconds. |
| `X-Retrieval-Latency-Ms` | Hybrid retrieval duration in milliseconds. |
| `X-LLM-Latency-Ms` | Language model synthesis duration in milliseconds. |
| `X-LLM-Provider` | Active provider identifier (`gemini`, `groq`, `ollama`, or `local_hf`). |
| `X-LLM-Model` | Active model name used to generate the response. |
| `X-Prompt-Tokens` | Prompt token count sent to the language model. |
| `X-Completion-Tokens` | Completion token count returned by the language model. |
| `X-Estimated-Cost-USD` | Estimated inference cost in USD (`0.000000` locally). |
| `X-Math-Engine-Used` | Boolean flag (`true` or `false`) indicating deterministic math execution. |

## Engineering choices

### Table extraction

Fourteen of the 15 textbook tables use LaTeX `booktabs`, meaning horizontal rules without vertical cell borders. The remaining table (`Table 5.3.1`) is a cross-tab confusion matrix. In `app/visuals.py`, coordinate-guided parsing reads rule bounds and header x-intervals to reconstruct table columns. The parser clusters body spans vertically and rejoins soft line-wrap hyphens into clean cells.

Each table is stored in `data/tables.json` as structured row dictionaries and Markdown. The pipeline renders each table crop at 300 DPI, meaning dots per inch, into `data/tables/`. Section attribution resolves from the `<Chapter>.<Section>` label prefix so top-of-page floats keep accurate metadata.

### Vector-drawn figure cache

All 18 figures in the PDF are drawn directly as vector primitives without embedded raster images. In `app/visuals.py`, bounding logic isolates every figure on multi-figure and mixed-modality pages as well as single-figure pages. The pipeline crops all 18 figures with their captions at 300 DPI into `data/figures/`.

Verified descriptions and structured graph elements are committed in `data/figure_descriptions.json`. Those records capture decision nodes, branch conditions, numeric thresholds, and curve metrics. Committing this cache removes runtime vision API requirements during deployment.

### Structure-aware chunking

Prose chunking in `app/chunker.py` targets `600` characters per chunk with a `950`-character ceiling. Multi-chunk sections retain `120` characters of trailing overlap restricted strictly within one `(page, section)` boundary. Text does not merge across pages or headings.

Tables, figures, formulas, and worked examples stay intact as atomic chunks. The corpus yields `228` total chunks: `166` text, `15` table, `18` figure, and `29` formula chunks. Table chunks pair the Markdown grid with explicit row-column statements for lexical and semantic recall.

### Hybrid search

Retrieval in `app/retriever.py` pairs dense vector search with lexical ranking. Dense search queries `faiss.IndexFlatIP`, meaning an exact inner-product vector index, over `BAAI/bge-small-en-v1.5` embeddings. Lexical search uses `BM25Okapi`, meaning a term-frequency ranking function, over domain-normalized tokens.

Both ranked lists fuse via Reciprocal Rank Fusion (RRF), meaning rank aggregation summing `1 / (60 + rank)`. Exact table or figure label matches receive a `+0.15` boost. Query modality cues add `+0.008` to matching chunk types. End-of-chapter `Exercises` chunks receive a `-0.018` demotion unless the query requests exercises.

### Deterministic math and structured verification

Numerical queries run through `app/math_engine.py` before final answer synthesis. Expressions evaluate inside an abstract syntax tree (AST), meaning a parsed tree of arithmetic operations. This evaluator executes bound parameters and whitelisted math calls without Python `eval()`, paired with `sympy` cross-checks.

In `app/structured_grounding.py`, relational multi-column table projection filters `data/tables.json` rows deterministically. Decision-tree traversal walks `FigureRecord.structured_elements` directly to evaluate numeric thresholds. In `app/synthesizer.py`, corpus-grounded identifier checks reject out-of-book queries before generation and return `"sources": []`.

## Testing and evaluation

The automated test suite verifies extraction, visual caching, chunking, hybrid search, AST math, and API validation. All `122` tests pass via `pytest`.

```bash
python -m pytest tests/ -v
```

The live evaluation script spawns an isolated HTTP server and scores all `28` benchmark queries.

```bash
python tests/run_eval.py --spawn-server --port 8012 --stage final_tuned --output tests/eval_results_final.json
```

Per-question evaluation logs and failure analyses appear in [TEST_REPORT.md](TEST_REPORT.md). System pipelines and data schemas appear in [ARCHITECTURE.md](ARCHITECTURE.md).

## Known limitations

Local CPU inference with `Qwen/Qwen2.5-1.5B-Instruct` averages `25.79` seconds per benchmark query (`58.03` seconds p95). Configuring `GEMINI_API_KEY`, `GROQ_API_KEY`, or GPU Ollama reduces latency substantially.

On `FP-02` in `tests/eval_results_final.json`, the 1.5B local model passed automated keyword and citation checks by quoting Definition 5.1.1. That answer quoted `"used exactly once"` and `"untouched"`, yet opened with an affirmative clause before citing the restriction.

Unseen multi-step algebraic rearrangements outside the deterministic formula detectors rely on language model JSON extraction. Small local models can fail to format valid JSON payloads for those formulas.

Lowercase out-of-book queries lacking acronyms, alphanumeric parameters, or capitalized method names bypass corpus identifier filtering. Those queries still depend on retrieval floors and model refusal compliance.

Live `docker build` and `docker run` commands did not execute on the development Windows host. Neither Docker nor Podman was installed (`NO_CONTAINER_RUNTIME` in `tests/cleanroom_docker_audit.json`). Isolated subprocess startup and static Docker, Compose, and AST audits verified reproducibility instead.
