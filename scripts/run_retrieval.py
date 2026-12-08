"""Fit popularity, item-kNN and two-tower retrievers; evaluate on logged vs full-information test sets."""
from k2s.config import Config
from k2s.pipeline import run_retrieval

if __name__ == "__main__":
    out = run_retrieval(Config())
    print(out.to_string(index=False))
