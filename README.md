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

### 4.3 Local models only (no API key)

Ollama works as the OpenAI-compatible backend and was the setup used for the
measured run in §9 (generation and grading on the same local model):

```bash
ollama pull qwen2.5:3b

FDI_QDRANT__MODE=server FDI_QDRANT__URL=http://127.0.0.1:6333 \
FDI_PARSING__BACKEND=docling \
FDI_EMBEDDINGS__BACKEND=sentence_transformers \
FDI_RERANKER__BACKEND=flashrank \
FDI_LLM__PROVIDER=ollama FDI_LLM__BASE_URL=http://127.0.0.1:11434/v1 \
FDI_LLM__MODEL=qwen2.5:3b FDI_LLM__JUDGE_MODEL=qwen2.5:3b \
FDI_LLM__TIMEOUT_S=300 \
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

`/health` reports `degraded` until an LLM is configured; `/ingest` still works
without one. A local Ollama server or any OpenAI-compatible gateway counts as
configured, so no `OPENAI_API_KEY` is required.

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

Dataset: JSONL, one case per line (see `configs/benchmark_cases.jsonl`), run
against a real filing — NVIDIA's FY2024 10-K, 96 pages, fetched with
`scripts/fetch_corpus.sh`:

```json
{"id":"nvda-fy24-revenue",
 "question":"What was NVIDIA's total revenue for fiscal year 2024, and how much did it grow year over year?",
 "gold_answer":"Total revenue for fiscal year 2024 was $60,922 million, up 126% from $26,974 million in fiscal year 2023.",
 "gold_sources":[{"source_file":"nvidia-10k-fy2024.pdf","page":36}],
 "reference_contexts":["Fiscal Year 2024 Summary: Revenue $60,922 $26,974 Up 126% ($ in millions)."],
 "tags":["table","numeric","mda"]}
```

The four cases are single-fact questions with gold answers read off the PDF:
revenue ($60,922M, +126%), net income ($29,760M), Data Center revenue ($47,525M)
and gross margin (72.7%, +15.8 pts). `gold_sources` lists **every** page where
the fact is stated: a 10-K repeats figures in the MD&A summary and again in the
detailed statement, so a case counts as recalled or cited when any accepted
page is retrieved or cited.

### Metric definitions

| Metric | Definition |
| --- | --- |
| **Faithfulness** | Supported claims / total claims. The LLM judge sees the answer's claims and the retrieved context and returns one boolean per claim; on any judge failure the harness falls back to lexical entailment (≥60% content-token coverage *and* every number present verbatim). |
| **Context Recall** | Content-token recall of the reference (gold answer, or `reference_contexts` when supplied) against the retrieved context. |
| **Source Recall** | At least one accepted gold `(file, page)` location is present in the retrieved set (page window ±1). |
| **Citation Accuracy** | At least one accepted gold location is cited in the answer (file + page ±1). Detects "right answer, invented citation"; it checks citation validity, not whether the figure is numerically correct. |
| **p95 Latency** | 95th percentile of end-to-end latency, with a per-step p95 breakdown (retrieval / rerank / generation). |

### Measured ablation (NVIDIA FY2024 10-K)

Generated 2026-12-07 on a CPU-only Windows 11 desktop: Python 3.12, Docling
2.156, `BAAI/bge-small-en-v1.5` (384-d), FlashRank 0.2.10
(`ms-marco-MiniLM-L-12-v2`), Qdrant 1.20.3 server, Ollama `qwen2.5:3b` for both
generation and grading. Ingestion of the 96-page filing took 406 s and produced
222 parent / 991 child chunks and 62 tables. Four cases, one run, one judge.

| Variant | Faithfulness | Context Recall | Source Recall | Citation Acc. | p95 Latency (s) | Mean Latency (s) | Answer Rate | Mean Retries | Cases |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (dense only, no rerank, no correction) | 0.500 | 0.492 | 1.000 | 1.000 | 2.840 | 1.741 | 1.000 | 0.00 | 4 |
| hybrid (dense + BM25, no rerank) | 0.750 | 0.543 | 0.750 | 0.500 | 1.633 | 1.421 | 1.000 | 0.00 | 4 |
| hybrid + rerank | 0.833 | 0.845 | 1.000 | 0.500 | 8.838 | 7.460 | 1.000 | 0.00 | 4 |
| full (+ decomposition, self-correction, parent expansion) | 0.833 | 0.845 | 1.000 | 0.500 | 9.350 | 7.559 | 1.000 | 0.00 | 4 |

| Variant | p95 retrieval (ms) | p95 rerank (ms) | p95 generation (ms) | p95 end-to-end (ms) |
| --- | ---: | ---: | ---: | ---: |
| baseline | 274.9 | 0.0 | 2153.6 | 2839.9 |
| hybrid | 89.9 | 0.0 | 941.2 | 1633.4 |
| hybrid_rerank | 284.3 | 7330.3 | 861.5 | 8838.1 |
| full | 247.2 | 7423.5 | 767.7 | 9350.1 |

What the numbers say, including what they do not:

* Reranking is where the quality jump comes from: context recall goes 0.492 →
  0.845 and faithfulness 0.500 → 0.833, at the cost of 4–7 s of CPU per query.
  Generation itself stays under 1 s.
* Self-correction never fired on these four single-fact questions (every case
  was sufficient on the first pass, mean retries 0.00), and decomposition
  returned the original query, so `full` matches `hybrid_rerank`. The loop is
  exercised by the mocked tests, not by this dataset.
* Citation accuracy checks provenance, not correctness: `baseline` scores 1.000
  while answering net income as $60.9B and failing two other cases, because it
  attaches real page numbers to unsupported claims. Context recall (0.492 vs
  0.845) and faithfulness (0.500 vs 0.833) expose that gap, which is why the
  ablation reports all three.
* Two `full` answers omitted inline citations entirely, so they score 0.000 on
  citation accuracy and are reported as ungrounded; the 3B local model is the
  weak link, not the verifier.
* With four cases, p95 is effectively the maximum of four samples, so treat
  these numbers as a regression baseline for this stack, not a leaderboard.

The report behind both tables is committed at `artifacts/benchmarks/benchmark-20261207T064133Z.json` (with a `.md` summary), including per-case answers, retrieved chunk ids and per-step timings.

Reproduce (with the §4.3 environment variables exported):

```bash
bash scripts/fetch_corpus.sh                 # data/corpus/nvidia-10k-fy2024.pdf
curl -s -F "file=@data/corpus/nvidia-10k-fy2024.pdf" localhost:8000/ingest | jq
fin-doc-intel-bench --config configs/settings.yaml \
  --variants baseline,hybrid,hybrid_rerank,full --out artifacts/benchmarks
```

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

`.github/workflows/ci.yml` runs the same three commands on every push and pull
request with only the `dev` extras installed, so the gates are also checked
without Docling, PyTorch or a model download.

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
  bootstrap confidence intervals yet. The published run used a 3B local model as
  both generator and judge, which is the main source of noise.
* The ablation covers one filing and four questions. It is a regression baseline
  for this stack, not a claim about general financial QA accuracy.
* Reranking is the CPU bottleneck (4–7 s per query with the L-12 cross-encoder on
  ~30 candidates). A GPU or a smaller FlashRank model is the first knob for
  interactive latency.
* Small local models occasionally return an answer with no inline citation at
  all. The verifier marks the answer ungrounded and reports it; it does not
  regenerate, so `agent.require_citations` is an observability signal rather
  than a hard block.
