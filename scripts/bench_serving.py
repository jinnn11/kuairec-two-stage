"""Start the FastAPI server locally and measure end-to-end request latency.

Sequential requests (one client, no concurrency) against random users; reports
client-side p50/p95/p99 and the server's per-stage timings. Output:
results/serving_latency.json (or results/serving_latency_union.json with `--pipeline union`)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time

import httpx
import numpy as np
import pandas as pd

PORT = 8765
N_WARMUP, N_REQUESTS = 50, 1000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default="two_tower", choices=["two_tower", "union"])
    pipeline = ap.parse_args().pipeline
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "k2s.serve:create_app", "--factory",
                             "--port", str(PORT), "--log-level", "warning"],
                            env={**os.environ, "K2S_PIPELINE": pipeline})
    url = f"http://127.0.0.1:{PORT}"
    try:
        for _ in range(120):
            try:
                if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(1)
        users = pd.read_parquet("data/processed/big.parquet", columns=["user_id"]).user_id.unique()
        rng = np.random.default_rng(0)
        sample = rng.choice(users, N_WARMUP + N_REQUESTS)
        client_ms, stages = [], []
        with httpx.Client(base_url=url, timeout=10) as c:
            for n, u in enumerate(sample):
                t0 = time.perf_counter()
                r = c.get(f"/recommend/{int(u)}", params={"k": 10})
                dt = (time.perf_counter() - t0) * 1e3
                r.raise_for_status()
                if n >= N_WARMUP:
                    client_ms.append(dt)
                    stages.append(r.json()["timings_ms"])
    finally:
        proc.terminate()
        proc.wait(timeout=10)

    def pct(a):
        a = np.asarray(a)
        return {"p50": round(float(np.percentile(a, 50)), 2), "p95": round(float(np.percentile(a, 95)), 2),
                "p99": round(float(np.percentile(a, 99)), 2), "mean": round(float(a.mean()), 2)}

    st = pd.DataFrame(stages)
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    out = {
        "pipeline": pipeline, "requests": N_REQUESTS, "warmup": N_WARMUP, "concurrency": 1, "k": 10,
        "candidates": 400 if pipeline == "union" else 200,
        "machine": f"{chip or platform.processor()} ({platform.system()} {platform.release()}), CPU only",
        "client_latency_ms": pct(client_ms),
        "server_stage_ms": {c: pct(st[c]) for c in st.columns},
    }
    name = "serving_latency.json" if pipeline == "two_tower" else "serving_latency_union.json"
    with open(f"results/{name}", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
