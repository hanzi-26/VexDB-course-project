"""VexDB hybrid search client with optional, lazily loaded embeddings."""
from .search import SearchHit, SearchOptions, search

__all__ = ["BGEEncoder", "SearchHit", "SearchOptions", "search"]


def __getattr__(name):
    if name == "BGEEncoder":
        from .embedding import BGEEncoder
        return BGEEncoder
    raise AttributeError(name)
