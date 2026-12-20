"""Chapter 8: KV cache capacity against the bytes-per-token formula, and Little's law at the capacity load.

Part 1, capacity. One vLLM server for Llama-3.1-8B-Instruct in BF16 (--max-model-len 32832, --max-num-seqs 1024 so the
sequence limit does not cap the short contexts, prefix caching off). The startup log gives the KV cache size in tokens.
For each context length L (1K to 32K), --oversubscribe x (KV tokens / L) requests are sent at once, each a prompt of
L - 64 random token ids (distinct per request, so no blocks are shared) with 64 output tokens (ignore_eos), so every
sequence ends at L tokens. /metrics is sampled every 100 ms: vllm:num_requests_running, vllm:num_requests_waiting,
vllm:kv_cache_usage_perc and the vllm:num_preemptions counter. Reported per L: the peak number of running requests
before the first preemption, the peak over the whole run, the preemptions and the peak KV usage, against
KV tokens / L and against the formula's (memory for the cache) / (L x bytes per token).

Part 2, Little's law. A server with the Chapter 8 load-study settings (--max-model-len 2048, prefix caching off), a 60 s
warm-up and then --rate requests/s for --load-s s with loadgen.py (512-token prompts, 128 tokens, ignore_eos as in the
chapter's load sweep). Mean requests in the system = mean of num_requests_running + num_requests_waiting sampled every
100 ms between 10 s after the start and the last arrival, against arrival rate x mean end-to-end latency, with the
latency from the client and from the server's vllm:e2e_request_latency_seconds histogram.

    python kv_littles_law.py --prompts prompts_single.jsonl --out kv_littles_law.json --raw raw/
"""
import argparse
import asyncio
import json
import os
import random
import statistics
import time

import aiohttp

from vllm_probe import Sampler, Server, gpu_state, metric

MODEL, REV = "meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659"
LAYERS, KV_HEADS, HEAD_DIM, BYTES = 32, 8, 128, 2
BYTES_PER_TOKEN = 2 * LAYERS * KV_HEADS * HEAD_DIM * BYTES          # Chapter 8 formula: 131,072 B = 128 KiB
NAMES = ["vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc", "vllm:num_preemptions_total"]
OUT_TOKENS = 64


async def burst(url, n, prompt_len, seed):
    rng = random.Random(seed)
    async def one(session, ids):
        body = {"model": MODEL, "prompt": ids, "max_tokens": OUT_TOKENS, "ignore_eos": True, "temperature": 0.0}
        try:
            async with session.post(url + "/v1/completions", json=body) as r:
                j = await r.json()
                return j["usage"]["completion_tokens"] if r.status == 200 else -1
        except Exception:  # noqa: BLE001
            return -1
    timeout = aiohttp.ClientTimeout(total=None, sock_read=1800)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
        prompts = [[rng.randrange(1000, 120000) for _ in range(prompt_len)] for _ in range(n)]
        return await asyncio.gather(*(one(session, p) for p in prompts))


def capacity(a):
    args = ["--revision", REV, "--dtype", "bfloat16", "--max-model-len", "32832", "--max-num-seqs", "1024",
            "--no-enable-prefix-caching"]
    res = {"vllm_args": args, "bytes_per_token_formula": BYTES_PER_TOKEN, "gpu_start": gpu_state(), "contexts": {}}
    with Server(MODEL, args, os.path.join(a.raw, "server_capacity.log")) as s:
        res["startup_s"], res["startup"], kv = s.startup_s, s.startup_lines(), s.kv_tokens()
        res["kv_cache_tokens_startup"] = kv
        res["kv_cache_gib_implied"] = round(kv * BYTES_PER_TOKEN / 2**30, 2) if kv else None
        s.load(a.prompts, 4, 40, offset=900, seed=900)                                           # warm-up
        for L in map(int, a.contexts.split(",")):
            pred = kv / L
            n = min(1024 + 256, int(a.oversubscribe * pred) + 1)
            sm = Sampler(s, NAMES, 0.1); sm.start(); t0 = time.time()
            outs = asyncio.run(burst(s.url, n, L - OUT_TOKENS, seed=L))
            rows = sm.stop(); wall = time.time() - t0
            pre0 = rows[0][1]["vllm:num_preemptions_total"] if rows else 0
            first = next((i for i, (_, v) in enumerate(rows) if v["vllm:num_preemptions_total"] > pre0), None)
            before = rows[:first] if first is not None else rows
            r = {"sent": n, "completed": sum(o == OUT_TOKENS for o in outs), "failed": sum(o < 0 for o in outs),
                 "predicted_from_startup_kv": round(pred, 1),
                 "peak_running_before_first_preemption": max((v["vllm:num_requests_running"] for _, v in before), default=None),
                 "peak_running": max((v["vllm:num_requests_running"] for _, v in rows), default=None),
                 "preemptions": (rows[-1][1]["vllm:num_preemptions_total"] - pre0) if rows else None,
                 "first_preemption_s": round(rows[first][0] - t0, 2) if first is not None else None,
                 "peak_kv_usage": max((v["vllm:kv_cache_usage_perc"] for _, v in rows), default=None),
                 "wall_s": round(wall, 1), "samples": len(rows)}
            res["contexts"][str(L)] = r
            json.dump([(round(t - t0, 2), v) for t, v in rows], open(os.path.join(a.raw, f"capacity_trace_{L}.json"), "w"))
            print("ctx", L, json.dumps(r), flush=True)
    res["gpu_end"] = gpu_state()
    return res


def littles_law(a):
    args = ["--revision", REV, "--dtype", "bfloat16", "--max-model-len", "2048", "--no-enable-prefix-caching"]
    res = {"vllm_args": args, "rate": a.rate, "load_s": a.load_s, "gpu_start": gpu_state()}
    with Server(MODEL, args, os.path.join(a.raw, "server_little.log")) as s:
        res["startup_s"], res["startup"] = s.startup_s, s.startup_lines()
        w = s.load(a.prompts, a.rate, int(a.rate * 60), offset=600, seed=900)
        res["warmup"] = {k: w.get(k) for k in ("completed", "slo_attainment", "sent_rate")}
        m0 = s.metrics(); sm = Sampler(s, NAMES, 0.1); sm.start()
        ld = s.load(a.prompts, a.rate, int(a.rate * a.load_s), offset=0, seed=0)
        rows = sm.stop(); m1 = s.metrics()
    t_start = ld["client_start_unix"]; t_last = t_start + (int(a.rate * a.load_s) - 1) / ld["sent_rate"]
    win = [v for t, v in rows if t_start + 10 <= t <= t_last]
    run_ = [v["vllm:num_requests_running"] for v in win]; wait = [v["vllm:num_requests_waiting"] for v in win]
    d = lambda n: metric(m1, n) - metric(m0, n)  # noqa: E731
    n_srv = d("vllm:e2e_request_latency_seconds_count")
    w_srv = d("vllm:e2e_request_latency_seconds_sum") / n_srv if n_srv else None
    lam = ld["sent_rate"]
    res.update({
        "load": {k: ld.get(k) for k in ("completed", "failed", "duration_s", "request_throughput", "output_token_throughput",
                                       "slo_attainment", "ttft_ms", "tpot_ms", "e2e_ms", "sent_rate", "send_lag_ms")},
        "window_s": [10, round(t_last - t_start, 1)], "samples": len(win),
        "mean_running": statistics.fmean(run_), "mean_waiting": statistics.fmean(wait),
        "mean_in_system": statistics.fmean(r + q for r, q in zip(run_, wait)),
        "p50_in_system": statistics.median(r + q for r, q in zip(run_, wait)),
        "arrival_rate": lam, "w_client_s": ld["e2e_ms"]["mean"] / 1e3, "w_server_s": w_srv, "server_requests": n_srv,
        "little_client": lam * ld["e2e_ms"]["mean"] / 1e3, "little_server": lam * w_srv if w_srv else None,
        "gpu_end": gpu_state()})
    res["ratio_measured_to_little_client"] = round(res["mean_in_system"] / res["little_client"], 3)
    json.dump([(round(t - t_start, 2), v) for t, v in rows], open(os.path.join(a.raw, "little_trace.json"), "w"))
    print("little", json.dumps({k: res[k] for k in ("mean_in_system", "little_client", "little_server", "mean_running",
                                                   "mean_waiting", "arrival_rate", "w_client_s", "w_server_s")}), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True); ap.add_argument("--out", required=True); ap.add_argument("--raw", required=True)
    ap.add_argument("--contexts", default="1024,4096,8192,16384,32768"); ap.add_argument("--oversubscribe", type=float, default=1.25)
    ap.add_argument("--rate", type=float, default=48); ap.add_argument("--load-s", type=float, default=120)
    ap.add_argument("--parts", default="capacity,little")
    a = ap.parse_args()
    os.makedirs(a.raw, exist_ok=True)
    res = {"model": MODEL, "revision": REV}
    for part in a.parts.split(","):
        try:
            res[part] = capacity(a) if part == "capacity" else littles_law(a)
        except Exception as e:  # noqa: BLE001
            res[part] = {"error": f"{type(e).__name__}: {e}"[-4000:]}
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
