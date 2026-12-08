"""Train LightGBM rankers; evaluate on logged impressions vs fully observed candidates."""
from k2s.config import Config
from k2s.pipeline import run_ranking

if __name__ == "__main__":
    out = run_ranking(Config())
    print(out.to_string(index=False))
