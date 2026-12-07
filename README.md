# Multi-Modal Financial / Technical Document Intelligence Agent

Agentic RAG over dense, multi-column, table-heavy PDFs (SEC 10-K/10-Q filings,
prospectuses, technical manuals) with hybrid retrieval, cross-encoder reranking,
a bounded self-correction loop, verifiable inline citations and an automated
ablation benchmark.

The system is a typed, modular Python package: no notebooks, no monoliths, and
every heavy dependency (Docling, sentence-transformers, FlashRank) is an optional
extra with a deterministic fallback so the pipeline can run — and be tested —
offline.

---

## 1. What it does

| Stage | Implementation |
| --- | --- |
| **Parse** | Docling layout model + TableFormer tables (multi-column reading order), pdfplumber fallback that keeps column layout and re-inserts tables as Markdown |
| **Chunk** | Heading-aware parent/child chunking; tables stay atomic Markdown; optional embedding-based semantic boundaries; children carry their parent text (small-to-big) |
| **Index** | Qdrant with named dense + sparse vectors; sparse BM25 with a persisted, stable vocabulary; server-side RRF fusion with a client-side fallback |
| **Retrieve** | Query decomposition → multi-query hybrid search → dedupe → cross-encoder rerank → per-document diversity cap → parent expansion |
| **Reason** | LangGraph state machine: `decompose → retrieve → grade → (rewrite → retrieve)* → generate → verify`, hard-capped at `agent.max_retries` |
| **Cite** | Strict `[source_file, page]` / `[source_file, start-end]` citations mapped to retrieved metadata; fabricated references are replaced with `[unverified source]` and reported |
| **Evaluate** | Faithfulness, context recall, source recall, citation accuracy, p95 latency; Markdown ablation table (baseline vs hybrid vs hybrid+rerank vs full) |
| **Serve** | FastAPI: `/query`, `/query/stream` (SSE with keep-alives), `/ingest`, `/health` |

---

## 2. Architecture

```mermaid
flowchart LR
  subgraph Ingestion["Ingestion (offline)"]
    PDF["PDF filing"] --> P["Parser<br/>Docling / pdfplumber"]
    P --> CH["Parent/child chunker<br/>tables kept as Markdown"]
    CH --> EM["Dense embedder<br/>+ BM25 sparse encoder"]
    EM --> QD[("Qdrant<br/>dense + sparse vectors")]
  end

  subgraph Query["Query (online)"]
    U["Question"] --> D["Decompose"]
    D --> R["Hybrid retrieve<br/>dense + BM25, RRF"]
    QD --> R
    R --> RR["Cross-encoder rerank"]
    RR --> G["Relevance grader"]
    G -->|sufficient| GEN["Generate with citations"]
    G -->|insufficient, retry < max| RW["Rewrite query"]
    RW --> R
    G -->|insufficient, retries spent| INS["Insufficient-evidence answer"]
    GEN --> V["Citation verifier"]
    V --> OUT["Answer + citations + timings"]
    INS --> OUT
  end

  subgraph Eval["Benchmark (offline)"]
    OUT --> B["Faithfulness / recall / citation / p95"]
    B --> T["Markdown ablation table"]
  end
```

### Self-correction state machine

```mermaid
stateDiagram-v2
    [*] --> decompose
    decompose --> retrieve
    retrieve --> grade
    grade --> generate: sufficient
    grade --> rewrite: insufficient and retry_count < max_retries
    grade --> generate: insufficient and retries exhausted
    rewrite --> retrieve
    generate --> verify
    verify --> [*]
```

The loop is bounded twice: `route_after_grade` refuses to rewrite when
`retry_count >= agent.max_retries`, and the invocation sets a LangGraph
`recursion_limit`. When retries are exhausted the generator returns the
configured `insufficient_evidence_message` instead of guessing — grading and
generation are separate calls, so the model never sees a "best effort" prompt on
an evidence-free path.

---

## 3. Repository layout

```
src/
├── config.py                 # Pydantic-v2 settings: YAML + env + .env, secrets from env only
├── telemetry.py              # step timers, percentiles, JSON logging
├── llm.py                    # OpenAI-compatible async client, retries, JSON extraction
├── embeddings.py             # sentence-transformers + deterministic hash embedder
├── ingestion/
│   ├── parser.py             # Docling / pdfplumber → ParsedDocument (pages + tables)
│   └── chunker.py            # parent/child + semantic boundaries, table preservation
├── retrieval/
│   ├── vector_store.py       # async Qdrant hybrid index, BM25 encoder, in-memory index
│   └── reranker.py           # FlashRank, cross-encoder, lexical, none
├── agent/
│   ├── state.py              # GraphState, citations, events, results, variants
│   ├── nodes.py              # decompose / retrieve / grade / rewrite / generate / verify
│   └── graph.py              # LangGraph wiring, loop guard, runner + SSE stream
├── evaluation/
│   └── benchmark.py          # metrics, LLM judge, ablation tables, CLI
└── api/
    ├── service.py            # runtime wiring + ingest/query orchestration
    └── main.py               # FastAPI routes, SSE, upload validation
tests/
└── test_agent_flow.py        # mocked LLM + index: loop guard, citations, chunking, API, metrics
configs/
├── settings.yaml
└── benchmark_cases.jsonl     # sample dataset (replace with your own)
```

---

## 4. Quickstart

### 4.1 Docker Compose (Qdrant + API)

```bash
cp .env.example .env          # add OPENAI_API_KEY (or point FDI_LLM__BASE_URL at Ollama/vLLM)
docker compose up --build
curl -s localhost:8000/health | jq
```

The default image installs the `docling,embeddings,rerank` extras (~6–8 GB with
PyTorch). Build with `--build-arg EXTRAS=""` for a slim image and use the
fallback backends (`FDI_EMBEDDINGS__BACKEND=hash`, `FDI_RERANKER__BACKEND=lexical`,
`FDI_PARSING__BACKEND=pdfplumber`).

### 4.2 Local

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"                              # core + test/lint tooling
pip install -e ".[all]"                              # + docling, embeddings, flashrank
cp .env.example .env                                 # set OPENAI_API_KEY

docker compose up -d qdrant
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Fully offline smoke test (no model downloads, no Qdrant):

```bash
FDI_EMBEDDINGS__BACKEND=hash \
FDI_RERANKER__BACKEND=lexical \
FDI_QDRANT__MODE=memory \
FDI_PARSING__BACKEND=pdfplumber \
uvicorn api.main:app --port 8000
```

`/health` reports `degraded` until an LLM key is configured; `/ingest` still
works (it needs no LLM).

---

## 5. Configuration

`configs/settings.yaml` holds non-secret defaults. Every field is overridable via
`FDI_<SECTION>__<FIELD>` (double underscore = nesting), then `.env`, then YAML.
Precedence: constructor args > environment > `.env` > YAML > defaults.

| Key | Env example | Default | Notes |
| --- | --- | --- | --- |
| `llm.provider` | `FDI_LLM__PROVIDER` | `openai-compatible` | `openai-compatible`, `ollama`, `none` |
| `llm.base_url` | `FDI_LLM__BASE_URL` | `https://api.openai.com/v1` | Any OpenAI-compatible endpoint |
| `llm.model` / `llm.judge_model` | `FDI_LLM__MODEL` | `gpt-4o-mini` | Judge defaults to `model` |
| `OPENAI_API_KEY` | — | unset | Secret, env/.env only |
| `embeddings.backend` | `FDI_EMBEDDINGS__BACKEND` | `hash` in code, `sentence_transformers` in YAML | `hash` is a deterministic offline fallback |
| `qdrant.mode` | `FDI_QDRANT__MODE` | `memory` in code, `server` in YAML | `memory` = in-process index |
| `qdrant.url` | `FDI_QDRANT__URL` | `http://localhost:6333` | Compose overrides to `http://qdrant:6333` |
| `parsing.backend` | `FDI_PARSING__BACKEND` | `docling` | `docling` needs the extra |
| `chunking.child_target_tokens` | `FDI_CHUNKING__CHILD_TARGET_TOKENS` | `280` | ~4 chars/token estimate |
| `retrieval.hybrid` | `FDI_RETRIEVAL__HYBRID` | `true` | Dense + sparse BM25 |
| `retrieval.top_k_final` | `FDI_RETRIEVAL__TOP_K_FINAL` | `6` | Chunks sent to the generator |
| `reranker.backend` | `FDI_RERANKER__BACKEND` | `flashrank` | `flashrank`, `cross_encoder`, `lexical`, `none` |
| `agent.max_retries` | `FDI_AGENT__MAX_RETRIES` | `2` | Self-correction budget |
| `agent.relevance_threshold` | `FDI_AGENT__RELEVANCE_THRESHOLD` | `0.6` | Grader cutoff per chunk |
| `api.max_upload_mb` | `FDI_API__MAX_UPLOAD_MB` | `40` | Enforced while streaming the upload |

Unknown YAML keys fail fast (`extra="forbid"` on every section), which catches
typos at startup rather than at request time.

---

## 6. Ingestion

1. **Parse** — Docling returns a `DoclingDocument`; the parser walks
   `iterate_items()`, maps every item to `prov[0].page_no`, prefixes headings with
   `#`/`##`, exports tables with `TableItem.export_to_markdown(doc=doc)` and keeps
   `[[table:N]]` placeholders in the page text so reading order survives.
2. **Chunk** — sentences are grouped into ~900-token parents (heading and
   overflow boundaries), then into ~280-token children with ~64-token overlap.
   With `semantic_boundaries: true` and a real embedder, a split is forced where
   adjacent sentence cosine similarity drops below `semantic_threshold`.
3. **Preserve tables** — every table becomes its own child chunk whose text *is*
   the Markdown table (`kind="table"`), never split mid-row. Its parent keeps the
   surrounding narrative so retrieval can expand context later.
4. **Index** — children are embedded (dense) and BM25-encoded (sparse), then
   upserted with page, section, parent text and table Markdown in the payload.
   `doc_id` is content-derived, so re-ingesting the same PDF replaces its points
   instead of duplicating them.

---

## 7. Retrieval and citations

* **Hybrid search** — Qdrant `query_points` with two prefetch branches
  (`dense`, `sparse`) fused by RRF; if the server rejects the Query API, the
  index performs the same RRF client-side. `BM25Encoder` keeps a persisted
  `term → index` vocabulary so sparse vectors stay valid as the corpus grows and
  document frequencies stay exact when a filing is replaced.
* **Reranking** — FlashRank ONNX or a sentence-transformers cross-encoder scores
  `(query, child)` pairs; lexical fallback scores query-term coverage. Reranking
  happens before parent expansion so the extra context cannot inflate relevance.
* **Citations** — the prompt labels every context block with
  `[source_file, page]`. After generation, `sanitize_citations` maps each marker
  back to a retrieved chunk (allowing page ranges and ± page windows) and
  rewrites anything unmappable to `[unverified source]`. The response exposes
  `citations`, `invalid_citations` and `grounded`.

---

## 8. API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Component status (`ok` / `degraded`) and indexed chunk count |
| `POST` | `/query` | JSON answer, citations, retrieved documents, timings |
| `POST`/`GET` | `/query/stream` | SSE progress events, then a `result` event |
| `POST` | `/ingest` | Multipart PDF upload → parse → chunk → index |

```bash
curl -s localhost:8000/ingest -F file=@sample-10k.pdf | jq
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"query":"What was total revenue in fiscal 2023?","doc_ids":["sample-10k-1a2b3c4d5e6f"]}' | jq
curl -N "localhost:8000/query/stream?q=Segment%20revenue%20mix"
```

SSE frames are `event: <node|retrieval|grading|rewrite|answer|citations|warning|error|result>`
with a JSON `data:` payload. Keep-alive comments (`: keep-alive`) are emitted
every `api.sse_heartbeat_s` so proxies do not drop long generations.

`/query` response (abridged):

```json
{
  "query": "What was total revenue in fiscal 2023?",
  "answer": "Total revenue was $5,102 million, up 8% year over year [sample-10k.pdf, 42].",
  "status": "ok",
  "grounded": true,
  "citations": [{"source_file": "sample-10k.pdf", "page": 42, "page_end": 42, "chunk_id": "sample-10k-…:c00017"}],
  "invalid_citations": [],
  "retry_count": 0,
  "documents": [{"chunk_id": "…", "citation": "[sample-10k.pdf, 42]", "kind": "table", "score": 0.83}],
  "timings": {"decompose_ms": 410.2, "retrieval_ms": 96.4, "rerank_ms": 61.8, "generation_ms": 2310.5, "total_ms": 2980.1}
}
```

---

## 9. Evaluation

`src/evaluation/benchmark.py` runs the same graph under ablation variants and
writes JSON + Markdown.

```bash
fin-doc-intel-bench --config configs/settings.yaml \
  --dataset configs/benchmark_cases.jsonl \
  --variants baseline,hybrid,hybrid_rerank,full \
  --out artifacts/benchmarks
```

Dataset: JSONL, one case per line (see `configs/benchmark_cases.jsonl`):

```json
{"id":"q-001","question":"What was total revenue in fiscal 2023?",
 "gold_answer":"Total revenue was $5,102 million, up 8% from $4,724 million.",
 "gold_sources":[{"source_file":"sample-10k.pdf","page":42}],
 "reference_contexts":["Consolidated Statements of Operations: ..."],
 "tags":["table","numeric"]}
```

### Metric definitions

| Metric | Definition |
| --- | --- |
| **Faithfulness** | Supported claims / total claims. The LLM judge sees the answer's claims and the retrieved context and returns one boolean per claim; on any judge failure the harness falls back to lexical entailment (≥60% content-token coverage *and* every number present verbatim). |
| **Context Recall** | Content-token recall of the reference (gold answer, or `reference_contexts` when supplied) against the retrieved context. |
| **Source Recall** | Gold `(file, page)` locations present in the retrieved set (page window ±1). |
| **Citation Accuracy** | Gold sources actually cited in the answer (file + page ±1). Detects "right answer, invented citation". |
| **p95 Latency** | 95th percentile of end-to-end latency, with a per-step p95 breakdown (retrieval / rerank / generation). |

### Ablation table template

Numbers below are placeholders — run the benchmark to fill them in.

| Variant | Faithfulness | Context Recall | Source Recall | Citation Acc. | p95 Latency (s) | Mean Latency (s) | Answer Rate | Mean Retries | Cases |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (dense only, no rerank, no correction) | — | — | — | — | — | — | — | — | — |
| hybrid (dense + BM25, no rerank) | — | — | — | — | — | — | — | — | — |
| hybrid + rerank | — | — | — | — | — | — | — | — | — |
| full (+ decomposition, self-correction, parent expansion) | — | — | — | — | — | — | — | — | — |

| Variant | p95 retrieval (ms) | p95 rerank (ms) | p95 generation (ms) | p95 end-to-end (ms) |
| --- | ---: | ---: | ---: | ---: |
| baseline | — | — | — | — |
| full | — | — | — | — |

Variant switches live in `AgentVariant` (`decompose`, `hybrid`, `rerank`,
`self_correction`, `expand_parent`), so the ablation isolates one capability at a
time without branching the graph.

---

## 10. Quality gates

```bash
ruff check src tests          # lint + import order + security checks
mypy src                      # strict typing (pydantic plugin enabled)
pytest -q                     # 17 tests, fully mocked
```

The suite covers: config env precedence, chunk/table/parent invariants, an
in-memory hybrid index round-trip, the happy-path citation mapping,
hallucinated-citation sanitisation, the retry-then-answer path, the
"insufficient evidence after max retries" path (asserting the generator is never
called), the ablation metric primitives, and the HTTP/SSE surface including the
503 responses when no service or no LLM key is available.

---

## 11. Design decisions

* **Sparse BM25 without `fastembed`.** A ~90-line encoder with a persisted
  vocabulary keeps the dependency surface small, makes tests deterministic and
  lets document frequencies be corrected when a filing is re-ingested (a static
  IDF table cannot).
* **Parent text on the child payload.** Small-to-big expansion needs one point
  lookup, not a second collection or a join, and citations stay at child
  granularity where the evidence actually is.
* **Timings as graph state with an additive reducer.** Every node records its own
  latency, so the benchmark's per-step p95 falls out of normal runs and the SSE
  stream reports real progress.
* **Two citation defences.** Prompt contract plus a post-hoc verifier that
  rewrites fabricated markers — prompt-only enforcement is not verifiable.
* **Service layer under the routes.** Ingest/query orchestration is testable
  without HTTP, and the benchmark reuses it.

## 12. Limitations

* The `hash` embedder and `lexical` reranker are deterministic fallbacks for
  CI/offline use; they are not semantic. Set `sentence_transformers` /
  `flashrank` for production quality.
* BM25 statistics live in `paths.bm25_stats_path`; in a multi-replica deployment
  point it at shared storage or re-index on startup, otherwise sparse query
  weights drift from the indexed vectors.
* Ingestion is serialized per process by an asyncio lock, not across replicas.
* Docling OCR is off by default; scanned PDFs need `parsing.do_ocr=true` and a
  Docling OCR backend. Empty pages are reported, not silently dropped.
* Very large tables can exceed the generation context budget; the first source is
  always included (truncated) and the rest are dropped by the budget.
* No authentication or per-user isolation on the API; put it behind your gateway.
* Evaluation uses a single judge model; no inter-annotator agreement or
  bootstrap confidence intervals yet.
