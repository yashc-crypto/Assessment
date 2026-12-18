# Submission notes

- **Setup commands, dependencies and models used (no keys)**
  - Python virtual environment: `python -m venv .venv` (activated via `.venv\Scripts\Activate.ps1` on Windows)
  - Installed dependencies: `python -m pip install -r rag-langchain.txt` (`fastapi`, `pydantic`, `uvicorn`, `httpx`, `python-dotenv`, `pypdf`, `langchain-core`, `langchain-openai`)
  - Chat model default: `OPENAI_MODEL=gpt-5.4-mini` (configurable via env)
  - Embedding model default: `OPENAI_EMBEDDING_MODEL=text-embedding-3-small` (configurable via env)

- **Bugs fixed and any remaining work**
  - Fixed input validation in `app.py` (`Ticket.message` trimmed and constrained to 1–1,500 chars as `StrictStr`, returning HTTP 422 before retrieval or generation).
  - Fixed safe provider error handling in `app.py` and `retrieval.py`: 503 on missing/blank `OPENAI_API_KEY`, 504 on upstream timeouts, 502 on upstream HTTP/request failures or malformed provider/model JSON, plus a fallback `Exception` handler so provider bodies, secrets, and stack traces are never exposed.
  - Added JSON schema validation for model output (`category`, `priority`, `reply`) so invalid/empty model JSON returns HTTP 502.
  - Implemented LangChain-backed retrieval in `retrieval.py` (with `PolicyVectorStore` pure-Python cosine fallback when `numpy` is not installed).
  - Implemented grounded prompt construction (`build_payload`) separating `system` instructions from `<policy_passages>` and `<ticket>` data (with delimiter escaping), plus server-side citation verification and deduplication (`select_sources`).
  - Remaining work: Live terminal demo (Task 5) with a configured `OPENAI_API_KEY`.

- **Chunking, indexing and relevance decisions**
  - Chunking: One LangChain `Document` per PDF page from `policies.load_pages()`. Each page in the 4 synthetic policy PDFs (8 pages total) is ~416–493 characters and covers a single self-contained policy topic, so 1 page = 1 chunk preserves exact `document` filename and 1-based `page` metadata without splitting coherent rules.
  - Indexing: Uses `langchain_openai.OpenAIEmbeddings` and `PolicyVectorStore` (subclassing `langchain_core.vectorstores.InMemoryVectorStore` with a pure-Python cosine similarity fallback if `numpy` is absent). The index is built lazily once behind a `threading.Lock` and reused across requests in the same process.
  - Relevance & multi-policy handling: Compound tickets (e.g., cancellation + refund timing) are split into distinct clauses alongside the full ticket query, embedded in a single batched `embed_documents` call, and searched via `similarity_search_with_score_by_vector`. Results are deduplicated by `(document, page)` keeping the max cosine similarity score, filtered by `MIN_SIMILARITY_SCORE` (`0.25`) so unrelated queries (e.g., student discounts) do not force irrelevant policy passages, and truncated to top `k` (default `3`).

- **How citations are selected and checked**
  - The model is restricted to returning exactly three JSON keys (`category`, `priority`, `reply`) and is rejected with HTTP `502` if it invents extra keys such as `sources`.
  - The server computes `sources` in `select_sources(passages, reply)` exclusively from the retrieved `passages` metadata (`document` string and 1-based `int` `page`).
  - Each retrieved passage is checked against `reply` using normalized non-stopword content tokens (`_content_tokens`), requiring at least 2 overlapping tokens (or 1 for short `<= 2`-token passages) and `>= 15%` passage token coverage. This preserves multi-policy citations when both policies ground the reply, drops unrelated passages (such as injection terms like `"refund"` on a parcel-tracking ticket), deduplicates by `(document, page)`, and returns `[]` when no retrieved passage supports the reply.

- **Offline test results**
  - `python policies.py`: 8 pages extracted from 4 PDFs (`Account_Security_Policy.pdf`, `Cancellation_Policy.pdf`, `Refund_Policy.pdf`, `Shipping_Policy.pdf`, 2 pages each).
  - `python -m unittest -v`: 23 tests ran, 23 passed (`OK`) with external LLM and embedding API calls mocked offline (covering the 3 supplied tests, 422 input validation, whitespace trimming, 503/504/502 error safety and secret/body non-leakage, single-build index reuse, multi-policy retrieval, out-of-scope `[]`, prompt separation, prompt-injection citation filtering, and schema enforcement).

- **Demo results and any provider limitations**
  - Pending live terminal demo (Task 5) with a configured `OPENAI_API_KEY`.

- **AI assistance used, if applicable**
  - Antigravity coding assistant used for analysis, implementation, offline tests, and documentation (Tasks 1–4).

- **Optional Docker instructions**
  - Not attempted yet.
