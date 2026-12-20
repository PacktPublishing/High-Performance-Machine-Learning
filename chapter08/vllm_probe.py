"""Helpers for the Chapter 8 serving measurements: start and stop a vLLM server, read its Prometheus metrics, sample
them in the background, and run chapter08/loadgen.py against it.

Used by draft_speculation.py and kv_littles_law.py.
"""
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
LOADGEN = os.path.join(HERE, "loadgen.py")
GPU_Q = "name,driver_version,clocks.sm,clocks.max.sm,clocks.mem,power.draw,power.limit,temperature.gpu,clocks_event_reasons.active"
STARTUP_KEYS = ("non-default args", "KV cache", "Maximum concurrency", "attention backend", "Attention backend", "chunked",
                "max_num_batched_tokens", "max_num_seqs", "peculative", "draft", "Model loading took", "CUDA graph", "memory")


def gpu_state():
    return subprocess.getoutput(f"nvidia-smi --query-gpu={GPU_Q} --format=csv,noheader")


def parse_metrics(text):
    """Prometheus text -> {name{labels}: value} for the vllm: series."""
    out = {}
    for line in text.splitlines():
        if line.startswith("vllm:"):
            name, _, val = line.rpartition(" ")
            try:
                out[name] = float(val)
            except ValueError:
                pass
    return out


def metric(m, name, **labels):
    """Sum of the series called `name` whose labels include `labels`."""
    tot = 0.0
    for k, v in m.items():
        base = k.split("{", 1)[0]
        if base != name:
            continue
        if all(f'{lk}="{lv}"' in k for lk, lv in labels.items()):
            tot += v
    return tot


def per_pos(m, name="vllm:spec_decode_num_accepted_tokens_per_pos_total"):
    pos = {}
    for k, v in m.items():
        if k.startswith(name + "{"):
            p = re.search(r'position="(\d+)"', k)
            if p:
                pos[int(p.group(1))] = pos.get(int(p.group(1)), 0) + v
    return [pos[i] for i in sorted(pos)]


class Server:
    def __init__(self, model, args, log_path, env=None):
        with socket.socket() as s:
            s.bind(("", 0)); self.port = s.getsockname()[1]
        self.url, self.model = f"http://127.0.0.1:{self.port}", model
        self.cmd = ["vllm", "serve", model, "--port", str(self.port)] + list(args)
        self.log_path, self.env = log_path, env

    def __enter__(self):
        self.t0 = time.time(); self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT,
                                     env=dict(os.environ, **(self.env or {})))
        for _ in range(1800):
            if self.proc.poll() is not None:
                raise RuntimeError("vllm exited:\n" + open(self.log_path, errors="replace").read()[-6000:])
            try:
                urllib.request.urlopen(self.url + "/health", timeout=2)
                self.startup_s = round(time.time() - self.t0, 1)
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
        return [l.strip()[-300:] for l in open(self.log_path, errors="replace")
                if any(k in l for k in STARTUP_KEYS) and "POST /v1" not in l and "Capturing CUDA graphs" not in l][:60]

    def kv_tokens(self):
        for l in open(self.log_path, errors="replace"):
            g = re.search(r"GPU KV cache size: ([\d,]+) tokens", l)
            if g:
                return int(g.group(1).replace(",", ""))
        return None

    def metrics(self):
        return parse_metrics(urllib.request.urlopen(self.url + "/metrics", timeout=10).read().decode())

    def load(self, prompts, rate, num, offset=0, seed=0, max_tokens=128, honor_eos=False, slo=(500, 50)):
        cmd = [sys.executable, LOADGEN, "--url", self.url, "--model", self.model, "--prompts", prompts, "--rate", str(rate),
               "--num", str(num), "--max-tokens", str(max_tokens), "--slo-ttft-ms", str(slo[0]), "--slo-tpot-ms", str(slo[1]),
               "--offset", str(offset), "--seed", str(seed)] + (["--honor-eos"] if honor_eos else [])
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode:
            return {"error": p.stderr[-2000:]}
        out = json.loads(p.stdout)
        out.update(client_start_unix=t0, client_end_unix=time.time(), seed=seed, offset=offset, honor_eos=honor_eos)
        return out


class Sampler(threading.Thread):
    """Samples selected gauges and counters every `period` s into self.rows: (t, {name: value})."""

    def __init__(self, server, names, period=0.1):
        super().__init__(daemon=True)
        self.s, self.names, self.period, self.rows, self.stop_ = server, names, period, [], threading.Event()

    def run(self):
        while not self.stop_.is_set():
            t = time.time()
            try:
                m = self.s.metrics()
                self.rows.append((t, {n: metric(m, n) for n in self.names}))
            except Exception:
                pass
            self.stop_.wait(max(0.0, self.period - (time.time() - t)))

    def stop(self):
        self.stop_.set(); self.join(10)
        return self.rows
