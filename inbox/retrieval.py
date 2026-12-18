"""Implement retrieval here. Keep this boundary patchable for offline tests."""
from policies import load_pages

def retrieve(message: str, k: int = 3) -> list[dict]:
    """Return up to k relevant passages with document, page and text."""
    # TODO: build and reuse a vector index over load_pages().
    return []
