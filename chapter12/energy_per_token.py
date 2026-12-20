"""GPU board energy per output token for vLLM serving (Chapters 1, 2, 9 and 12).

For each model configuration: start `vllm serve` (Chapter 8's flags: --max-model-len 2048, prefix caching off), measure
60 s of idle power with the model loaded, then

    batch 1    20 requests one after another (Chapter 8 prompts, 128 output tokens, temperature 0, ignore_eos as
               chapter08/loadgen.py), 3 warm-up requests first
    capacity   chapter08/loadgen.py at the Chapter 8 capacity load for 120 s after a 60 s warm-up at the same rate

Energy: NVML's total-energy counter (nvmlDeviceGetTotalEnergyConsumption, millijoules) read at the start and end of each
window, and nvidia-smi power.draw / power.draw.instant sampled every 100 ms for the whole job as a check. Net energy =
window energy - idle power x window length. This is GPU board energy only, not CPU, memory, network or node energy.

    python energy_per_token.py --config llama_bf16 --model meta-llama/Llama-3.1-8B-Instruct --dtype bfloat16 \
        --capacity-rate 48 --prompts prompts_single.jsonl --loadgen ../chapter08/loadgen.py --out out/llama_bf16.json
"""
import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import time
import urllib.request

import httpx
import pynvml

GPU_Q = "name,driver_version,clocks.sm,clocks.max.sm,clocks.mem,power.draw,power.limit,temperature.gpu,clocks_event_reasons.active"


def bus_id():
    return subprocess.check_output(["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader"], text=True).split()[0]


class Energy:
    def __init__(self):
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByPciBusId(bus_id())

    def mj(self):
        return pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h)

    def window(self, fn):
        e0, t0 = self.mj(), time.perf_counter()
        out = fn()
        return out, (self.mj() - e0) / 1e3, time.perf_counter() - t0


def gpu_state():
    return subprocess.getoutput(f"nvidia-smi --query-gpu={GPU_Q} --format=csv,noheader")


class Server:
    def __init__(self, model, dtype, extra, log):
        with socket.socket() as s:
            s.bind(("", 0)); self.port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.cmd = ["vllm", "serve", model, "--max-model-len", "2048", "--no-enable-prefix-caching", "--port", str(self.port)]
        self.cmd += (["--dtype", dtype] if dtype else []) + extra
        self.logp = log

    def __enter__(self):
        self.t0 = time.time(); self.log = open(self.logp, "w")
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT)
        for _ in range(1500):
            if self.proc.poll() is not None:
                raise RuntimeError("vllm exited:\n" + open(self.logp).read()[-4000:])
            try:
                urllib.request.urlopen(self.url + "/health", timeout=2); self.startup_s = time.time() - self.t0
                return self
            except Exception:
                time.sleep(1)
        raise TimeoutError("vllm did not start")

    def __exit__(self, *exc):
        self.proc.terminate()
        try:
            self.proc.wait(60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close(); time.sleep(5)

    def startup_lines(self):
        keys = ("non-default args", "KV cache", "Maximum concurrency", "attention backend", "Selected", "Model loading took",
                "weights", "quantization", "Using", "kernel")
        return [l.strip()[-240:] for l in open(self.logp) if any(k in l for k in keys)
                and "Capturing CUDA graphs" not in l][:40]


def one(client, url, model, prompt, max_tokens):
    """One streamed completion, same request body as chapter08/loadgen.py (ignore_eos, skip_special_tokens off)."""
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0, "stream": True,
            "ignore_eos": True, "skip_special_tokens": False, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter(); first = None; n = 0
    with client.stream("POST", f"{url}/v1/completions", json=body, timeout=120) as r:
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("choices") and d["choices"][0].get("text") is not None and first is None:
                first = time.perf_counter()
            if d.get("usage"):
                n = d["usage"]["completion_tokens"]
    t1 = time.perf_counter()
    return {"ttft_ms": 1e3 * (first - t0), "tpot_ms": 1e3 * (t1 - first) / max(1, n - 1), "e2e_ms": 1e3 * (t1 - t0), "out_tokens": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--model", required=True); ap.add_argument("--served-as")
    ap.add_argument("--dtype"); ap.add_argument("--extra", default="", help="extra vLLM flags, space separated")
    ap.add_argument("--capacity-rate", type=float, default=0); ap.add_argument("--prompts", required=True)
    ap.add_argument("--loadgen", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=20); ap.add_argument("--offset", type=int, default=200)
    ap.add_argument("--idle-s", type=float, default=60); ap.add_argument("--deadline", type=float, default=0)
    a = ap.parse_args()
    prompts = [json.loads(l)["prompt"] for l in open(a.prompts)]
    E = Energy()
    res = {"config": a.config, "model": a.model, "dtype": a.dtype, "extra_vllm_args": a.extra, "gpu_start": gpu_state()}
    with Server(a.model, a.dtype, a.extra.split(), os.path.splitext(a.out)[0] + "_server.log") as s:
        res.update(startup_s=round(s.startup_s, 1), vllm_cmd=s.cmd)
        name = s.model_name = json.loads(urllib.request.urlopen(s.url + "/v1/models").read())["data"][0]["id"]
        time.sleep(5)
        _, ej, dt = E.window(lambda: time.sleep(a.idle_s))
        idle_w = ej / dt
        res["idle_loaded"] = {"seconds": round(dt, 1), "joules": round(ej, 1), "watts": round(idle_w, 1)}
        with httpx.Client() as c:
            for p in prompts[900:903]:                                       # warm-up, prompts the runs do not use
                one(c, s.url, name, p, 128)
            rows = []

            def batch1():
                for p in prompts[a.offset:a.offset + a.n]:
                    e0, t0 = E.mj(), time.perf_counter()
                    r = one(c, s.url, name, p, 128)
                    r["joules"] = (E.mj() - e0) / 1e3; r["window_s"] = time.perf_counter() - t0
                    rows.append(r)
            _, ej, dt = E.window(batch1)
        tok = sum(r["out_tokens"] for r in rows)
        req_j = sum(r["joules"] for r in rows); req_s = sum(r["window_s"] for r in rows)
        net = req_j - idle_w * req_s
        res["batch1"] = {
            "requests": len(rows), "output_tokens": tok, "tpot_ms_median": statistics.median(r["tpot_ms"] for r in rows),
            "tpot_ms_min_max": [min(r["tpot_ms"] for r in rows), max(r["tpot_ms"] for r in rows)],
            "ttft_ms_median": statistics.median(r["ttft_ms"] for r in rows),
            "energy_j_in_requests": round(req_j, 1), "request_time_s": round(req_s, 2),
            "mean_power_w": round(req_j / req_s, 1), "net_energy_j": round(net, 1),
            "j_per_output_token": round(req_j / tok, 4), "net_j_per_output_token": round(net / tok, 4),
            "j_per_request": round(req_j / len(rows), 2), "net_j_per_request": round(net / len(rows), 2),
            "whole_window": {"seconds": round(dt, 1), "joules": round(ej, 1)}, "per_request": rows}
        print(a.config, "batch1", json.dumps({k: v for k, v in res["batch1"].items() if k != "per_request"}), flush=True)
        if a.capacity_rate and not (a.deadline and time.time() > a.deadline - 240):
            R = a.capacity_rate
            lg = lambda num, off, seed: [sys.executable, a.loadgen, "--url", s.url, "--model", name, "--prompts", a.prompts,  # noqa: E731
                                         "--rate", str(R), "--num", str(num), "--max-tokens", "128", "--offset", str(off),
                                         "--seed", str(seed)]
            w = subprocess.run(lg(int(R * 60), 900, 900), capture_output=True, text=True)
            g0 = gpu_state()
            p, ej, dt = E.window(lambda: subprocess.run(lg(int(R * 120), 0, 0), capture_output=True, text=True))
            if p.returncode:
                res["capacity"] = {"error": p.stderr[-2000:]}
            else:
                o = json.loads(p.stdout)
                tok = o["output_token_throughput"] * o["duration_s"]
                net = ej - idle_w * dt
                res["capacity"] = {
                    "rate_req_s": R, "warmup_completed": json.loads(w.stdout).get("completed") if w.returncode == 0 else w.stderr[-500:],
                    "completed": o["completed"], "failed": o["failed"], "slo_attainment": o["slo_attainment"],
                    "sent_rate": o["sent_rate"], "duration_s": round(o["duration_s"], 1), "output_tokens": round(tok),
                    "output_token_throughput": round(o["output_token_throughput"]), "tpot_ms_p50": o["tpot_ms"]["p50"],
                    "ttft_ms_p99": o["ttft_ms"]["p99"], "energy_window_s": round(dt, 1), "energy_j": round(ej, 1),
                    "mean_power_w": round(ej / dt, 1), "net_energy_j": round(net, 1),
                    "j_per_output_token": round(ej / tok, 4), "net_j_per_output_token": round(net / tok, 4),
                    "j_per_request": round(ej / o["completed"], 2), "net_j_per_request": round(net / o["completed"], 2),
                    "gpu_start": g0, "gpu_end": gpu_state()}
            print(a.config, "capacity", json.dumps({k: v for k, v in res["capacity"].items() if "gpu" not in k}), flush=True)
        elif a.capacity_rate:
            res["capacity"] = {"skipped": "deadline"}
        res["startup_lines"] = s.startup_lines()
    res["gpu_end"] = gpu_state()
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
