"""Client utilities; fusion can be imported without loading model runtimes."""
from .search import search,SearchOptions,SearchHit

__all__ = ['BGEEncoder','search','SearchOptions','SearchHit']


def __getattr__(name):
    if name=='BGEEncoder':
        from .embedding import BGEEncoder
        return BGEEncoder
    raise AttributeError(name)

__version__ = "0.2.0rc1"
