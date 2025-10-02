### RAG + LLM System Design (Docs Q&A)

- **Ingestion & preprocessing**: PDFs parsed via `pypdf`, normalized whitespace. Per-page chunking with sliding window.
- **Chunking**: Fixed-size char chunks (default 800) with 100-char overlap; simple, fast, robust to noisy PDFs.
- **Embeddings & index**: `all-MiniLM-L6-v2` sentence-transformers; FAISS inner-product index with normalized vectors.
- **Retrieval**: Dense vector search top-k (k=5 by default). Threshold filters low-relevance results.
- **LLM**: `flan-t5-small` seq2seq model for grounded answers (CPU). Prompt instructs to use only provided sources.
- **Guardrails**:
  - No-answer fallback when no chunk exceeds threshold.
  - Enforced citations: show filename and page for each supporting chunk.
  - Sensitive queries: can add keyword/regex filter before answering; current demo logs and blocks if configured.
  - Faithfulness: restrict prompt to sources; short context budget; show source snippets for user verification.
- **Monitoring & eval**:
  - Simple offline retrieval eval (precision@k, recall@k) with labeled pairs if available.
  - Online: query success rate, no-answer rate, average similarity of used chunks, latency breakdown.

### Retrieval strategy details
- **Granularity**: Page-derived chunks preserve local coherence. Overlap helps mitigate boundary issues.
- **Reranking**: For scale, add cross-encoder reranker (e.g., `cross-encoder/ms-marco-MiniLM-L-6-v2`) on top-k=50 → top-k=5.
- **Hybrid**: For keyword-heavy queries, combine dense with BM25 (e.g., `rank_bm25`) and reciprocal-rank fusion.
- **Citations**: Returned snippets capped and associated to doc/page; UI displays expandable cited snippets.

### Guardrails & failure modes
- **No relevant answers**: If max similarity < threshold (default 0.2), return graceful message.
- **Hallucinations**: Prompt enforces source-only; citations required; user sees snippets. Optionally, add post-hoc faithfulness check by verifying quoted statements appear in sources.
- **Sensitive queries**: Maintain denylist/allowlist; block or respond with policy message. Log event.
- **Metrics**: precision@k, recall@k, MRR; faithfulness pass rate; no-answer rate; latency P95.

### Scalability considerations
- **10x documents**: Persist FAISS index on disk; batch embeddings; precompute and cache. Consider HNSW or IVF indexes for sub-linear search.
- **100+ concurrent users**: Separate API for retrieval/generation; use queueing; cache frequent queries. Use model serving with small CPU workers.
- **Cloud & cost**: Serverless for API (FastAPI on Azure App Service/Cloud Run). CPU-only models for baseline; enable optional GPU node auto-scale. Store PDFs in object storage; index in a managed vector DB if needed (Qdrant, Weaviate) with free tiers.

### Implementation notes
- All components are local and free; switch models by editing `rag_core.py`.
- Use `prototype/streamlit_app.py` for UI and `prototype/rag_core.py` for CLI testing.
- Architecture slide generated via `prototype/gen_architecture_pptx.py`.
