# System architecture

This service converts `Machine_Learning_Essentials.pdf` (48 pages) into indexed retrieval chunks and grounded API responses. The architecture is split into two stages: offline ingestion and online inference. Offline scripts parse text and formulas alongside tables and vector graphics into local indexes. At runtime, the FastAPI service validates questions, executes deterministic verification checks, and generates cited answers.

## System pipeline diagram

```mermaid
flowchart TD
    subgraph OFFLINE["Offline Ingestion Pipeline"]
        PDF["Machine_Learning_Essentials.pdf (48 pages)"]
        EXT["Text and formula parser (app/extractor.py)"]
        VIS["Table and figure parser (app/visuals.py)"]
        PAGES["48 pages: text, 50 definitions, 29 formulas, 10 worked examples (data/extracted_pages.json)"]
        TABS["15 booktabs tables (data/tables.json and data/tables/*.png)"]
        FIGS["18 vector-drawn figures (data/figure_descriptions.json and data/figures/*.png)"]
        CHUNK["Boundary-safe chunker: 228 chunks (app/chunker.py)"]
        DENSE["FAISS dense index: BAAI/bge-small-en-v1.5 (data/index/)"]
        BM25["BM25Okapi lexical index (data/index/)"]

        PDF --> EXT
        PDF --> VIS
        EXT --> PAGES
        VIS --> TABS
        VIS --> FIGS
        PAGES --> CHUNK
        TABS --> CHUNK
        FIGS --> CHUNK
        CHUNK --> DENSE
        CHUNK --> BM25
    end

    subgraph ONLINE["Online Inference Pipeline"]
        REQ["POST /ask JSON request"]
        VAL["Pydantic validation (app/main.py)"]
        RET["Hybrid retrieval with RRF (app/retriever.py)"]
        GATE["Out-of-book identifier and score floor gate (app/synthesizer.py)"]
        MATH["Deterministic AST math engine (app/math_engine.py)"]
        STRUCT["Structured table and figure verifier (app/structured_grounding.py)"]
        SYNTH["Grounded LLM synthesis (app/llm.py and app/synthesizer.py)"]
        OUT["Cited answer, abstention, style filter, and telemetry headers"]

        REQ --> VAL
        VAL --> RET
        RET --> GATE
        GATE -->|Out of scope| OUT
        GATE -->|In scope| MATH
        GATE -->|In scope| STRUCT
        MATH --> SYNTH
        STRUCT --> SYNTH
        SYNTH --> OUT
    end

    DENSE --> RET
    BM25 --> RET
```

## Offline ingestion pipeline

### Text and formula extraction

The extractor in `app/extractor.py` reads layout metadata across all 48 PDF pages. PyMuPDF (`fitz`) reads font sizes and families together with fill colors and bounding boxes. A parallel `pdfplumber` pass checks token spacing alongside minus signs and superscripts such as `m^2` and `e^(-z)`.

Layout filters drop running headers (`y1 <= 42 pt`) and footers (`y0 >= 680 pt`). Stripping margins keeps printed book page numbers (`1` to `44`) out of indexed text. Every extracted record has a 1-based PDF page index from `1` to `48`. Callout boxes are kept intact as single blocks. The file `data/extracted_pages.json` has `50` definitions and `5` key ideas; it also stores `29` formulas and `10` worked examples.

### Table and vector-drawn figure extraction

The visual pipeline in `app/visuals.py` parses all `15` tables and crops all `18` figures. Table extraction uses coordinate-guided parsing of `booktabs`, meaning horizontal table rules without vertical cell borders. It also has cross-tab header logic for `Table 5.3.1`. Rule detection locates horizontal lines below each bold caption and derives column x-intervals from whitespace gutters. Body lines are clustered vertically into logical rows while rejoining soft hyphenation wraps. Each table record has Markdown text plus structured JSON (`columns`, `rows`, `raw_grid`) in `data/tables.json`. A 300-DPI PNG preview is saved under `data/tables/*.png`. Section provenance resolves from the `<Chapter>.<Section>` label prefix so top-of-page LaTeX floats keep exact attribution.

All `18` textbook figures are vector drawings instead of embedded raster images. Vertical bounding logic isolates multi-figure pages (`27`, `39`) and mixed figure-table pages (`13`, `18`, `25`, `36`). Each figure and caption is rendered at 300 DPI into `data/figures/*.png`. The file `data/figure_descriptions.json` stores extracted graphic labels and committed factual descriptions. It also has structured graph and curve metadata so the service runs without a runtime vision API key.

### Boundary-safe chunking and hybrid indexing

The chunker in `app/chunker.py` emits `228` chunks: `166` text, `15` table, `18` figure, and `29` formula records. Frontmatter dot-leader tables of contents are filtered out before indexing. Prose packing targets `600` characters and has a `950`-character ceiling. Multi-chunk sections retain up to `120` characters of trailing sentence overlap strictly within one `(page, section)` pair. Text blocks do not merge across page breaks or section headings. Tables and figures are atomic, meaning single indivisible retrieval units; formulas and worked examples follow the same rule. Table chunks pair each Markdown grid with row-column key-value verbalizations for lexical and semantic search.

The indexer in `app/retriever.py` encodes all `228` chunks with `BAAI/bge-small-en-v1.5` into 384-dimensional L2-normalized vectors. Dense vectors are stored in `faiss.IndexFlatIP`, meaning an exact inner-product vector index, under `data/index/`. Lexical indexing uses `BM25Okapi`, meaning a term-frequency ranking model, with a domain tokenizer. That tokenizer preserves dotted labels (`Table A.1.1`) and hyphenated aliases (`k-nn`, `knn`). It also retains decimals alongside British-American spelling variants and exponents (`m^2`, `r^2`).

## Online inference pipeline

### Request validation and API service

The FastAPI service in `app/main.py` handles `POST /ask` with strict Pydantic validation. Empty or whitespace-only questions fail with HTTP `422`; inputs over `2000` characters return the same code. Upstream model timeouts return HTTP `504`, and provider request failures return HTTP `502`. Missing indexes or unreadable PDFs return HTTP `503`, as does incomplete provider configuration.

The endpoint `GET /health` reports PDF readability and index status alongside cumulative query metrics. Lookups at `GET /api/visuals/{label}` serve structured table or figure previews, and `GET /` loads the web console. Successful `POST /ask` responses preserve the strict JSON body while attaching `X-*` telemetry headers. These headers report latency splits and active provider identity. They also include token counts alongside estimated USD cost and math engine usage. Structured JSON logs redact API keys and bearer tokens before emission.

### Hybrid retrieval and ranking

Online search in `app/retriever.py` queries both the `FAISS` dense index and the in-memory `BM25Okapi` index. Dense retrieval prepends the BGE query instruction prefix before fetching at least `24` candidates from each index. Candidate lists merge via RRF, meaning Reciprocal Rank Fusion summing `1 / (60 + rank)`. The retriever returns the top `6` ranked chunks by default.

There are three deterministic score adjustments on the fused ranking. Exact table or figure label matches receive a `+0.15` boost. Query cues for a table or figure add `+0.008` to matching chunks; formula cues apply the same boost. End-of-chapter `Exercises` sections incur a `-0.018` penalty unless the query asks for exercises.

### Out-of-scope gating and deterministic verification

Before calling a language model, `app/synthesizer.py` runs two abstention gates. First, the score floor gate rejects queries when populated scores satisfy `dense < 0.42` and `bm25 < 2.0`. Second, the identifier gate checks out-of-book patterns against `IN_BOOK_ABBREV_ALLOWLIST` and the full indexed corpus. It flags ungrounded mixed-case names and uppercase acronyms alongside alphanumeric tokens and Title-Case method phrases. Either gate skips generation and returns the standard refusal with `"sources": []`.

In-scope numerical queries enter `app/math_engine.py` for grounded formula execution. Expressions parse into an AST, meaning abstract syntax tree, and run whitelisted math operations without `eval()`. Symbolic verification with `sympy` cross-checks every evaluated mathematical expression. Ten grounded detectors handle recurring textbook formula families. Detectors cover house price and gradient descent; others compute Bayes posterior plus softmax and sigmoid or odds. Remaining detectors compute confusion metrics and distances; others handle impurity plus univariate or residual equations and vector `MSE`/`RMSE`/`MAE`. For other textbook calculations, a guarded fallback reads a JSON formula specification while Python performs all arithmetic.

Non-calculation queries invoke `app/structured_grounding.py` for deterministic table and figure verification. Table grounding runs relational multi-column projection and scopes lookups to explicit table labels when named. Figure grounding traverses decision-tree graphs from root to leaf and compares plotted curve metrics (`auc` and `peak_value`).

### Grounded synthesis and citation validation

The provider client in `app/llm.py` abstracts four language model backends behind one interface. The default provider selection mode is set to `auto`. Resolution checks `gemini` and `groq` plus local `ollama` before falling back to `local_hf` running `Qwen/Qwen2.5-1.5B-Instruct`. Synthesis prompts in `app/synthesizer.py` enforce excerpt grounding and false-premise rules. When a premise contradicts textbook tables or rules, the prompt requires an answer opening with `"No."`.

Local inference compacts duplicate Markdown pipe tables and focuses context on labeled or highest-ranked chunks. If `local_hf` refuses at high retrieval relevance (`dense >= 0.68`, `bm25 >= 15.0`), the synthesizer executes a contradiction-aware retry. Post-generation checks verify that model text retains computed math results and structured lookup facts. When model prose omits or alters verified values, deterministic summaries replace the drifted output. Citation assembly deduplicates exact `SourceItem` entries by `(section, page, type, label)` using retrieved chunks only. A final style filter enforces third-person objective prose without personal pronouns or em-dashes and removes filler openers.

## Module boundaries

| Module | Stage | Primary responsibility | Primary outputs |
| :---- | :---- | :---- | :---- |
| `app/extractor.py` | Offline | Parse PDF layout plus callouts and 29 formulas | `data/extracted_pages.json` |
| `app/visuals.py` | Offline | Extract 15 tables and crop 18 vector figures | `data/tables.json`, `data/figure_descriptions.json`, PNG crops |
| `app/chunker.py` | Offline | Emit 228 boundary-safe atomic and prose chunks | `data/chunks.json` |
| `app/retriever.py` | Both | Build and search FAISS dense and BM25Okapi indexes | `data/index/`, top-6 `RetrievedChunk` list |
| `app/math_engine.py` | Online | Evaluate grounded book formulas via AST and `sympy` | `MathComputation` steps and results |
| `app/structured_grounding.py` | Online | Project relational tables and verify figure graphs | `StructuredEvidence` blocks and checks |
| `app/llm.py` | Online | Route prompts across cloud APIs and `local_hf` | `LLMGeneration` text and token usage |
| `app/synthesizer.py` | Online | Gate scope, synthesize answers, validate citations, filter style | `SynthesisResult` (`AskResponse`, `SynthesisMetrics`) |
| `app/main.py` | Online | Validate HTTP requests, serve visuals, emit telemetry headers | `/ask`, `/health`, `/api/visuals/{label}`, `/` |
