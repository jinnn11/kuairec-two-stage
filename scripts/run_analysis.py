"""Bootstrap CIs, two-tower seed check, and validation/test pipeline selection."""
import json
import sys

from k2s.analysis import bootstrap, seed_check, selection
from k2s.config import Config

if __name__ == "__main__":
    cfg = Config()
    steps = sys.argv[1:] or ["bootstrap", "selection", "seeds"]
    if "bootstrap" in steps:
        print(json.dumps(bootstrap(cfg), indent=2), flush=True)
    if "selection" in steps:
        print(json.dumps(selection(cfg), indent=2), flush=True)
    if "seeds" in steps:
        print(seed_check(cfg).to_string(index=False), flush=True)
