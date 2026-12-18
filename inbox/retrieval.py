"""Policy retrieval backed by LangChain's InMemoryVectorStore and OpenAI embeddings."""
import math
import os
import re
import threading
from collections.abc import Callable
from typing import Any

import httpx
import openai
from fastapi import HTTPException
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from policies import load_pages

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
MIN_SIMILARITY_SCORE = 0.25
MAX_QUERY_CLAUSES = 5

_INDEX_LOCK = threading.Lock()
_VECTOR_STORE: InMemoryVectorStore | None = None
_INDEXED_DOC_COUNT: int = 0


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors without numpy."""
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (norm_a * norm_b)


class PolicyVectorStore(InMemoryVectorStore):
    """InMemoryVectorStore with pure-Python cosine fallback when numpy is absent."""

    def _similarity_search_with_score_by_vector(
        self,
        embedding: list[float],
        k: int = 4,
        filter: Callable[[Document], bool] | None = None,
    ) -> list[tuple[Document, float, list[float]]]:
        try:
            return super()._similarity_search_with_score_by_vector(
                embedding, k=k, filter=filter
            )
        except ImportError:
            docs = list(self.store.values())
            if filter is not None:
                docs = [
                    doc
                    for doc in docs
                    if filter(
                        Document(
                            id=doc["id"],
                            page_content=doc["text"],
                            metadata=doc["metadata"],
                        )
                    )
                ]
            if not docs:
                return []
            scored = [
                (
                    Document(
                        id=doc_dict["id"],
                        page_content=doc_dict["text"],
                        metadata=doc_dict["metadata"],
                    ),
                    _cosine_similarity(embedding, doc_dict["vector"]),
                    doc_dict["vector"],
                )
                for doc_dict in docs
            ]
            scored.sort(key=lambda item: item[1], reverse=True)
            return scored[:k]


def _reset_index() -> None:
    """Clear the cached vector store (intended for offline unit tests)."""
    global _VECTOR_STORE, _INDEXED_DOC_COUNT
    with _INDEX_LOCK:
        _VECTOR_STORE = None
        _INDEXED_DOC_COUNT = 0


def _create_embeddings() -> Embeddings:
    """Create the OpenAI embeddings client, validating server credentials."""
    key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not key:
        raise HTTPException(status_code=503, detail="API key missing on server.")
    model = (os.getenv("OPENAI_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL).strip()
    return OpenAIEmbeddings(
        model=model or DEFAULT_EMBEDDING_MODEL,
        api_key=key,
        timeout=30,
        max_retries=1,
    )


def _load_policy_documents() -> list[Document]:
    """Convert policy PDF pages into LangChain Documents preserving citation metadata."""
    documents: list[Document] = []
    for page in load_pages():
        text = " ".join((page.get("text") or "").split())
        if not text:
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "document": str(page["document"]),
                    "page": int(page["page"]),
                },
            )
        )
    return documents


def _get_vector_store() -> tuple[InMemoryVectorStore, int]:
    """Build the in-memory vector index once and reuse it across requests."""
    global _VECTOR_STORE, _INDEXED_DOC_COUNT
    if _VECTOR_STORE is not None:
        return _VECTOR_STORE, _INDEXED_DOC_COUNT

    with _INDEX_LOCK:
        if _VECTOR_STORE is not None:
            return _VECTOR_STORE, _INDEXED_DOC_COUNT

        docs = _load_policy_documents()
        embeddings = _create_embeddings()
        try:
            store = PolicyVectorStore.from_documents(docs, embeddings)
        except (openai.APITimeoutError, httpx.TimeoutException) as exc:
            raise HTTPException(status_code=504, detail="Embedding provider timed out.") from exc
        except (openai.OpenAIError, httpx.HTTPError) as exc:
            raise HTTPException(status_code=502, detail="Embedding provider request failed.") from exc

        _VECTOR_STORE = store
        _INDEXED_DOC_COUNT = len(docs)
        return _VECTOR_STORE, _INDEXED_DOC_COUNT


def _extract_queries(message: str) -> list[str]:
    """Return the full query plus distinct sub-clauses to improve multi-policy recall."""
    cleaned = message.strip()
    if not cleaned:
        return []

    queries = [cleaned]
    seen = {cleaned.lower()}
    parts = re.split(r"[?;!]+|\s*,\s*|\s+\band\b\s+", cleaned, flags=re.IGNORECASE)
    for part in parts:
        clause = part.strip()
        if len(clause.split()) < 2:
            continue
        lowered = clause.lower()
        if lowered not in seen:
            queries.append(clause)
            seen.add(lowered)
        if len(queries) >= MAX_QUERY_CLAUSES:
            break
    return queries


def retrieve(message: str, k: int = 3) -> list[dict]:
    """Return up to k relevant passages with document, page and text."""
    if k <= 0:
        return []

    queries = _extract_queries(message)
    if not queries:
        return []

    store, doc_count = _get_vector_store()
    if doc_count == 0:
        return []

    try:
        query_vectors = store.embeddings.embed_documents(queries)
    except (openai.APITimeoutError, httpx.TimeoutException) as exc:
        raise HTTPException(status_code=504, detail="Embedding provider timed out.") from exc
    except (openai.OpenAIError, httpx.HTTPError) as exc:
        raise HTTPException(status_code=502, detail="Embedding provider request failed.") from exc

    candidate_k = min(doc_count, max(k * 2, 6))
    best_by_page: dict[tuple[str, int], tuple[Document, float]] = {}

    for vector in query_vectors:
        matches = store.similarity_search_with_score_by_vector(vector, k=candidate_k)
        for doc, score in matches:
            key = (doc.metadata["document"], doc.metadata["page"])
            existing = best_by_page.get(key)
            if existing is None or score > existing[1]:
                best_by_page[key] = (doc, float(score))

    relevant = [
        (doc, score)
        for doc, score in best_by_page.values()
        if score >= MIN_SIMILARITY_SCORE
    ]
    relevant.sort(key=lambda item: item[1], reverse=True)

    return [
        {
            "document": doc.metadata["document"],
            "page": doc.metadata["page"],
            "text": doc.page_content,
        }
        for doc, _score in relevant[:k]
    ]
