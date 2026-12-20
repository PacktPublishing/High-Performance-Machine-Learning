"""Interleaved runs of the legacy and the context-first prompt builders, and the compiled pipeline against Table 2.9.

The pipeline is the Chapter 2 lab's own code: the setup cells (corpus, BGE-M3, FAISS, Gemma-2B-IT FP16), the
build_prompt_inputs/rag_answer cell and the eval-query cell are read from chapter02_lab.ipynb and executed here.
In one container per GPU:

  A2  ten runs in the order L F F L L F F L L F (L = legacy prompt, F = fixed prompt), each 10 warm-up queries and
      100 measured queries, 20 output tokens; host CPU model, CPU count and GPU clocks recorded at start and end.
  A3  the same harness with the fixed prompt and the Chapter 4 compiled decode (model.forward compiled with
      torch.compile mode="default", static KV cache, transformers' automatic compilation off; Table 4.2's row
      "Compiled forward + static cache, no CUDA graphs") inside the full request: encode, retrieve, prefill, decode.
      It runs after A2 because compiling model.forward changes the model.

    modal run case_study/modal_prompt_builder_compiled_request.py                    # 2 x A100-80GB, H100, T4
    modal run case_study/modal_prompt_builder_compiled_request.py --gpus T4 --a100-containers 0
"""
import json
import pathlib
import sys

import modal

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
OUT = REPO.parent / "tools" / "modal_runs" / "prompt_builder_compiled_request"
sys.path.insert(0, str(HERE))
import experiment_config as cfg  # noqa: E402

ORDER = list("LFFLLFFLLF")
WARMUP, MEASURED, NEW_TOKENS, COMPILED_RUNS = 10, 100, 20, 2
NB_CELLS = ("import os, time, json, gc", "# --- Tiny corpus", "# --- Embedding model", "# --- Build FAISS",
            "# --- Generator", "# Prompt construction", "# A small eval set")

hf_cache = modal.Volume.from_name("hpml-hf-cache", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("util-linux")                                     # lscpu
         .pip_install(*cfg.PIP_PACKAGES)
         .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_file(str(HERE / "experiment_config.py"), "/root/experiment_config.py")
         .add_local_file(str(HERE / "experiments.py"), "/root/experiments.py")
         .add_local_file(str(REPO / "chapter02" / "chapter02_lab.ipynb"), "/root/chapter02_lab.ipynb"))
app = modal.App("hpml-review-followup", image=image)
COMMON = dict(timeout=2 * 3600, cpu=8, memory=32768, volumes={"/cache": hf_cache},
              secrets=[modal.Secret.from_name("huggingface")])


def host_info():
    import os
    import subprocess
    info = {}
    for ln in open("/proc/cpuinfo"):
        if not ln.strip():
            break
        k, _, v = ln.partition(":")
        info[k.strip()] = v.strip()
    lscpu = {}
    for ln in subprocess.getoutput("lscpu").splitlines():
        k, _, v = ln.partition(":")
        lscpu[k.strip()] = v.strip()
    flags = info.get("flags", "").split()
    return {"cpuinfo_model_name": info.get("model name"), "lscpu_model_name": lscpu.get("Model name"),
            "vendor": info.get("vendor_id"), "cpu_family": info.get("cpu family"), "cpu_model_number": info.get("model"),
            "cpu_mhz": info.get("cpu MHz"), "avx512": "avx512f" in flags, "amx": "amx_tile" in flags,
            "cpu_count_visible": os.cpu_count(), "lscpu_cpus": lscpu.get("CPU(s)"),
            "sched_affinity": len(os.sched_getaffinity(0))}


def gpu_state():
    import subprocess
    q = "name,driver_version,clocks.sm,clocks.max.sm,clocks.mem,power.draw,power.limit,temperature.gpu"
    v = subprocess.getoutput(f"nvidia-smi --query-gpu={q} --format=csv,noheader").split(",")
    return dict(zip(q.split(","), [x.strip() for x in v]))


def load_notebook(ns):
    nb = json.load(open("/root/chapter02_lab.ipynb"))
    used = []
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "code" and any(src.lstrip().startswith(h) for h in NB_CELLS) or "def rag_answer" in src:
            exec(compile(src, "chapter02_lab.ipynb", "exec"), ns)
            used.append(src.splitlines()[0][:60])
    return used


def stats(runs_ms):
    import numpy as np
    a = np.array(runs_ms)
    return {"median_ms": float(np.median(a)), "p95_ms": float(np.percentile(a, 95)), "mean_ms": float(a.mean()),
            "p99_ms": float(np.percentile(a, 99)), "n": int(a.size)}


def run_harness(ns, legacy):
    import numpy as np
    ns["LEGACY_PROMPT"] = legacy
    for q in ns["EVAL_QUERIES"][:WARMUP]:
        ns["rag_answer"](q, max_new_tokens=NEW_TOKENS)
    totals, stages, answers = [], [], []
    import time
    t0 = time.perf_counter()
    for q in ns["EVAL_QUERIES"][:MEASURED]:
        r = ns["rag_answer"](q, max_new_tokens=NEW_TOKENS)
        totals.append(r.total_ms)
        stages.append(r.stage_times)
        answers.append(r.answer)
    wall = time.perf_counter() - t0
    out = stats(totals)
    out["throughput_qps"] = MEASURED / wall
    out["stage_median_ms"] = {k: float(np.median([s[k] for s in stages])) for k in stages[0]}
    return out, answers


def run_compiled(ns):
    """Full request with the Chapter 4 compiled decode: encode, retrieve, budgeted prompt, generate()."""
    import time

    import numpy as np
    import torch
    sys.path.insert(0, "/root")
    import experiments as ex
    model, tok, embedder, index, corpus = ns["model"], ns["tokenizer"], ns["embedder"], ns["index"], ns["corpus"]
    off = ex._autocompile_kw() or {}
    model.forward = torch.compile(model.forward, mode="default")
    ns["LEGACY_PROMPT"] = False

    def request(q):
        st = {}
        t_all = time.perf_counter()
        t = time.perf_counter()
        e = embedder.encode(q, normalize_embeddings=True, convert_to_numpy=True)
        torch.cuda.synchronize()
        st["encode_query"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        _, ids = index.search(e.reshape(1, -1).astype("float32"), 5)
        retrieved = [corpus[i] for i in ids[0]]
        st["retrieval"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        inputs = ns["build_prompt_inputs"](q, retrieved)
        st["tokenize_prompt"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        with torch.inference_mode():
            g = model.generate(**inputs, max_new_tokens=NEW_TOKENS, min_new_tokens=NEW_TOKENS, do_sample=False,
                               pad_token_id=tok.eos_token_id, cache_implementation="static", **off)
        torch.cuda.synchronize()
        st["generate_prefill_and_decode"] = (time.perf_counter() - t) * 1000
        text = tok.decode(g[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return (time.perf_counter() - t_all) * 1000, st, text

    t = time.perf_counter()
    request(ns["EVAL_QUERIES"][0])
    first = time.perf_counter() - t
    for q in ns["EVAL_QUERIES"][1:WARMUP]:
        request(q)
    runs = []
    for _ in range(COMPILED_RUNS):
        totals, stages, answers = [], [], []
        t0 = time.perf_counter()
        for q in ns["EVAL_QUERIES"][:MEASURED]:
            ms, st, text = request(q)
            totals.append(ms)
            stages.append(st)
            answers.append(text)
        wall = time.perf_counter() - t0
        r = stats(totals)
        r["throughput_qps"] = MEASURED / wall
        r["stage_median_ms"] = {k: float(np.median([s[k] for s in stages])) for k in stages[0]}
        runs.append(r)
    return {"first_call_s": first, "compile_mode": "default", "static_cache": True, "autocompile_off": bool(off),
            "runs": runs}, answers


def followup(label: str) -> dict:
    import subprocess
    import torch
    res = {"label": label, "gpu_start": gpu_state(), "host": host_info()}
    name = res["gpu_start"]["name"]
    if "A100" in name and "PCIe" in name:
        return {"label": label, "rejected": f"A100 PCIe card ({name})", "host": res["host"]}
    res["versions"] = {"torch": torch.__version__, "torch_cuda": torch.version.cuda,
                       "python": sys.version.split()[0],
                       "driver_cuda": subprocess.getoutput("nvidia-smi | grep -oE 'CUDA (UMD )?Version: [0-9.]+'")
                       .split(":")[-1].strip()}
    import sentence_transformers
    import transformers
    res["versions"].update(transformers=transformers.__version__, sentence_transformers=sentence_transformers.__version__)
    ns = {}
    res["notebook_cells_used"] = load_notebook(ns)
    # A1: one decoded prompt per path and variant (the last 30 tokens show whether the question survived)
    sys.path.insert(0, "/root")
    import experiments as ex
    tok = ns["tokenizer"]
    q = ns["EVAL_QUERIES"][0]
    retrieved = ns["rag_answer"](q, max_new_tokens=2).retrieved
    dec = {}
    for leg in (True, False):
        nb_ids = ns["build_prompt_inputs"](q, retrieved, legacy=leg)["input_ids"][0].tolist()
        ex_ids = ex._prompt(tok, legacy=leg)["input_ids"][0].tolist()
        tag = "legacy" if leg else "fixed"
        dec[f"notebook_{tag}"] = {"tokens": len(nb_ids), "tail": tok.decode(nb_ids[-30:])}
        dec[f"case_study_{tag}"] = {"tokens": len(ex_ids), "tail": tok.decode(ex_ids[-30:])}
    res["decoded_prompts"] = dec
    # A2: interleaved legacy / fixed
    res["a2_runs"], answers = [], {}
    for i, v in enumerate(ORDER):
        r, ans = run_harness(ns, legacy=(v == "L"))
        r.update(variant="legacy" if v == "L" else "fixed", position=i)
        res["a2_runs"].append(r)
        answers.setdefault(r["variant"], ans)
        print(label, i, v, round(r["median_ms"], 1), flush=True)
    res["gpu_after_a2"] = gpu_state()
    # A3: compiled decode in the full request, fixed prompt
    try:
        res["a3_compiled"], answers["compiled_fixed"] = run_compiled(ns)
    except Exception as e:  # noqa: BLE001
        res["a3_compiled"] = {"error": f"{type(e).__name__}: {e}"[-2000:]}
    res["answers_first20"] = {k: [{"question": qq, "answer": a} for qq, a in zip(ns["EVAL_QUERIES"][:20], v[:20])]
                              for k, v in answers.items()}
    res["gpu_end"] = gpu_state()
    return res


FUNCS = {g: app.function(name=f"followup_{g.lower().replace('-', '_').replace('!', '')}", gpu=m, **COMMON)(followup)
         for g, m in (("A100-80GB", "A100-80GB"), ("H100", "H100!"), ("T4", "T4"))}


@app.local_entrypoint()
def main(gpus: str = "H100,T4", a100_containers: int = 2, a100_max_attempts: int = 12, batch: int = 3):
    """A100 containers are requested in batches until `a100_containers` land on an A100-SXM4 card; a container on a
    PCIe card rejects itself at start (a few seconds of GPU time). At most `a100_max_attempts` requests."""
    import datetime
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M")

    def save(label, call):
        try:
            r = call.get()
        except Exception as e:  # noqa: BLE001
            r = {"label": label, "error": repr(e)[-2000:]}
        (OUT / f"{label}_{stamp}.json").write_text(json.dumps(r, indent=1))
        print("wrote", label, r.get("rejected") or r.get("error") or "ok", flush=True)
        return r
    others = [(g, FUNCS[g].spawn(g)) for g in gpus.split(",") if g]
    good, attempt = 0, 0
    while good < a100_containers and attempt < a100_max_attempts:
        n = min(batch, a100_max_attempts - attempt)
        calls = [(f"A100-80GB_a{attempt + i + 1}", FUNCS["A100-80GB"].spawn(f"A100-80GB_a{attempt + i + 1}"))
                 for i in range(n)]
        attempt += n
        for label, call in calls:
            r = save(label, call)
            good += int("rejected" not in r and "error" not in r)
    print(f"A100: {good} SXM containers in {attempt} requests", flush=True)
    for label, call in others:
        save(label, call)
