"""Concurrent load test of GET /recommend/{user_id} on this machine.

Server: the same settings as the sequential benchmark for the selected pipeline
(K2S_PIPELINE=union: item-kNN + two-tower, 400 candidates, LightGBM; plain `uvicorn`
defaults) with 1, 2 and 4 worker processes. Client: asyncio + httpx on the same machine,
spread over min(4, in-flight) processes that start together at a barrier, keeping 1, 4, 16
and 64 requests in flight; 2,000 timed requests per run, every level repeated 5 times
with a fresh client pool, user ids drawn from the serving users.

uvicorn workers share one listening socket and each keep-alive connection stays on the
worker that accepted it, so with several workers the result depends on where the client's
connections land. Each response carries the worker pid; the per-run placement is recorded.
With 1 request in flight there is one connection, so every worker count measures one worker.

Output: results/serving_load.json (median [min-max] over the repeats, plus every run).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from importlib.metadata import version

import httpx
import numpy as np
import pandas as pd

from k2s.config import Config
from k2s.serve import load_or_fit_knn

PORT = 8766
LEVELS = (1, 4, 16, 64)
WORKERS = (1, 2, 4)
N_REQUESTS, N_WARMUP = 2000, 200
CLIENT_PROCS = 4


def start_server(workers: int) -> subprocess.Popen:
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "k2s.serve:create_app", "--factory", "--port", str(PORT),
                             "--log-level", "warning", "--workers", str(workers)],
                            env={**os.environ, "K2S_PIPELINE": "union"})
    for _ in range(180):
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=1).status_code == 200:
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(1)
    proc.terminate()
    raise RuntimeError("server did not start")


async def run_client(users: np.ndarray, concurrency: int, barrier=None) -> dict:
    lat, server, pids, errors = [], [], [], 0
    queue = list(users)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{PORT}", timeout=30, limits=limits) as client:
        if barrier is not None:
            barrier.wait()  # every client process starts together
        start = time.time()

        async def worker():
            nonlocal errors
            while queue:
                u = int(queue.pop())
                t0 = time.perf_counter()
                try:
                    r = await client.get(f"/recommend/{u}", params={"k": 10})
                    if r.status_code == 200:
                        body = r.json()
                        server.append(body["timings_ms"]["total"])
                        pids.append(body["worker_pid"])
                    else:
                        errors += 1
                except httpx.HTTPError:
                    errors += 1
                lat.append((time.perf_counter() - t0) * 1e3)

        await asyncio.gather(*[worker() for _ in range(concurrency)])
        end = time.time()
    return {"lat": lat, "server": server, "pids": pids, "errors": errors, "start": start, "end": end}


def _client_proc(args):
    users, concurrency, barrier = args
    return asyncio.run(run_client(users, concurrency, barrier))


def run_once(users: np.ndarray, concurrency: int) -> dict:
    procs = min(CLIENT_PROCS, concurrency)
    parts = np.array_split(users, procs)
    if procs == 1:
        results = [_client_proc((parts[0], concurrency, None))]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Manager() as manager, ctx.Pool(procs) as pool:  # fresh client pool for every run
            barrier = manager.Barrier(procs)
            results = pool.map(_client_proc, [(p, concurrency // procs, barrier) for p in parts], chunksize=1)
    wall = max(r["end"] for r in results) - min(r["start"] for r in results)
    lat = np.concatenate([r["lat"] for r in results])
    server = np.concatenate([r["server"] for r in results])
    per_pid = Counter(int(p) for r in results for p in r["pids"])
    n = len(users)

    def pct(a):
        return {q: round(float(np.percentile(a, p)), 2) for q, p in [("p50", 50), ("p95", 95), ("p99", 99)]}

    return {"in_flight": concurrency, "client_processes": procs, "requests": n,
            "errors": int(sum(r["errors"] for r in results)), "seconds": round(wall, 3),
            "throughput_rps": round(n / wall, 1), "latency_ms": pct(lat), "server_handler_ms": pct(server),
            "requests_per_worker": sorted(per_pid.values(), reverse=True),
            "connections_per_worker_est": sorted((round(c * concurrency / n) for c in per_pid.values()), reverse=True)}


def bench(workers: int, users: np.ndarray, rng, repeats: int) -> list[dict]:
    proc = start_server(workers)
    try:
        run_once(rng.choice(users, N_WARMUP), max(LEVELS))  # warm every worker
        out = []
        for c in LEVELS:
            for rep in range(repeats):
                res = run_once(rng.choice(users, N_REQUESTS), c)
                res.update(workers=workers, repeat=rep)
                print(json.dumps({k: res[k] for k in ["workers", "in_flight", "repeat", "throughput_rps",
                                                      "connections_per_worker_est", "errors"]}), flush=True)
                out.append(res)
        return out
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def summarize(runs: list[dict]) -> list[dict]:
    df = pd.DataFrame([{"workers": r["workers"], "in_flight": r["in_flight"], "rps": r["throughput_rps"],
                        "p50": r["latency_ms"]["p50"], "p95": r["latency_ms"]["p95"], "p99": r["latency_ms"]["p99"],
                        "errors": r["errors"], "layout": str(r["connections_per_worker_est"])} for r in runs])
    rows = []
    for (w, c), g in df.groupby(["workers", "in_flight"]):
        rows.append({"workers": int(w), "in_flight": int(c), "repeats": int(len(g)), "errors": int(g.errors.sum()),
                     **{f"{m}_median": float(g[m].median()) for m in ["rps", "p50", "p95", "p99"]},
                     **{f"{m}_range": [float(g[m].min()), float(g[m].max())] for m in ["rps", "p95"]},
                     "connection_layouts": dict(Counter(g.layout))})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repeats", type=int, default=5, help="runs per level (default 5)")
    args = ap.parse_args()
    cfg = Config()
    load_or_fit_knn(cfg)  # build or validate the shared item-kNN cache before any worker starts
    users = pd.read_parquet(cfg.work_dir / "big.parquet", columns=["user_id"]).user_id.unique()
    rng = np.random.default_rng(0)
    runs = []
    for w in WORKERS:
        runs += bench(w, users, rng, args.repeats)
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    ncpu = subprocess.run(["sysctl", "-n", "hw.ncpu"], capture_output=True, text=True).stdout.strip()
    out = {
        "endpoint": "GET /recommend/{user_id}?k=10", "pipeline": "union (item-kNN + two-tower, 400 candidates) + LightGBM",
        "machine": f"{chip} ({ncpu} cores, {platform.system()} {platform.release()}), CPU only; client on the same machine",
        "server": f"uvicorn {version('uvicorn')} defaults (--factory, --log-level warning), --workers 1/2/4; "
                  "sync endpoint in the threadpool",
        "client": f"asyncio + httpx in min({CLIENT_PROCS}, N) spawned processes started at a barrier, "
                  "N requests in flight in total, keep-alive connections",
        "requests_per_run": N_REQUESTS, "repeats_per_level": args.repeats, "warmup_requests": N_WARMUP,
        "placement_note": "workers share one socket; each keep-alive connection stays on the worker that accepted it. "
                          "connections_per_worker_est = round(requests on that worker x in-flight / requests).",
        "summary": summarize(runs), "runs": runs,
    }
    with open("results/serving_load.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
