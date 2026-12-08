"""Remove small-matrix pairs from the big matrix and split it by time."""
import json

from k2s.config import Config
from k2s.data import prepare

if __name__ == "__main__":
    print(json.dumps(prepare(Config()), indent=2))
