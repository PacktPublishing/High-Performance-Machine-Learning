"""Chapter 5 (and Chapter 11): compiled decode step time at a given batch size, in Hugging Face transformers.

One process measures one (model, batch) point, as Chapter 4's compiled decode: model.forward = torch.compile(
model.forward, mode="default"), static KV cache, transformers' automatic compilation off, greedy, min_new_tokens =
max_new_tokens so every sequence decodes the full length.

    prompt          the first prompt of Chapter 8's prompts_single.jsonl, tokenized, repeated and cut to --context
                    tokens; the same prompt in every row of the batch
    ms per step     (t(N new tokens) - t(1 new token)) / (N - 1), each t the median of --iters generate() calls after
                    2 warm-up calls (the timer of case_study/experiments.py)
    tokens/s        batch x 1000 / ms per step
    floor           bytes read per step / bandwidth: the weights once (input embedding table excluded unless it is
                    tied to the output layer) plus every sequence's KV cache at the mean context of the timed steps
    --profile       torch.profiler over generate(1) and generate(5): kernels that appear in the four extra decode
                    steps, with time per step (CUDA time of generate(5) minus generate(1), divided by 4)

    python decode_batch_step.py --model meta-llama/Llama-3.1-8B-Instruct --dtype bfloat16 --batch 32 --out b32.json
"""
import argparse
import collections
import json
import statistics
import subprocess
import time

DATASHEET_TBS = {"H100": 3.35, "H200": 4.8}


def cuda_time(fn, warmup=2, iters=10):
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(iters):
        torch.cuda.synchronize(); t0 = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
    return statistics.median(ts), [round(t, 5) for t in ts]


def kernels(prof):
    agg = collections.defaultdict(lambda: [0, 0.0])
    for e in prof.events():
        if getattr(e, "device_type", None) is not None and str(e.device_type).endswith("CUDA") and e.device_time > 0:
            agg[e.name][0] += 1; agg[e.name][1] += e.device_time
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--revision")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--batch", type=int, default=1); ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--new", type=int, default=65); ap.add_argument("--iters", type=int, default=7)
    ap.add_argument("--prompts", required=True); ap.add_argument("--profile", action="store_true")
    ap.add_argument("--mode", default="default", choices=["default", "eager"]); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch, transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    smi = lambda: subprocess.getoutput("nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader")  # noqa: E731
    g0 = smi()
    dt = getattr(torch, a.dtype)
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, dtype=dt, device_map="cuda",
                                                 attn_implementation="sdpa").eval()
    ids = tok(json.loads(open(a.prompts).readline())["prompt"], add_special_tokens=True)["input_ids"]
    ids = (ids * (a.context // len(ids) + 1))[:a.context]
    inp = {"input_ids": torch.tensor([ids] * a.batch, device="cuda")}
    inp["attention_mask"] = torch.ones_like(inp["input_ids"])
    kw = {}
    if a.mode == "default":
        kw = {"cache_implementation": "static"}
        if hasattr(GenerationConfig(), "disable_compile"):
            kw["disable_compile"] = True
        model.forward = torch.compile(model.forward, mode="default")
    gen = lambda n: (lambda: model.generate(**inp, max_new_tokens=n, min_new_tokens=n, do_sample=False,  # noqa: E731
                                            pad_token_id=tok.eos_token_id, **kw))
    cfg = model.config
    tied = bool(getattr(cfg, "tie_word_embeddings", False))
    emb = model.get_input_embeddings().weight
    seen, wbytes = set(), 0
    for p in model.parameters():
        if p.data_ptr() in seen or (p is emb and not tied):
            continue
        seen.add(p.data_ptr()); wbytes += p.numel() * p.element_size()
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    kv_tok = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * hd * torch.tensor([], dtype=dt).element_size()
    kv_step = kv_tok * a.batch * (a.context + a.new / 2)
    res = {"model": a.model, "revision": a.revision, "dtype": a.dtype, "mode": a.mode, "batch": a.batch, "context": a.context,
           "new_tokens": a.new, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
           "transformers": transformers.__version__, "weight_bytes_read_per_step": wbytes, "kv_bytes_per_token": kv_tok,
           "kv_bytes_read_per_step": int(kv_step), "gpu_start": g0}
    try:
        with torch.inference_mode():
            torch.cuda.synchronize(); t = time.perf_counter(); gen(a.new)(); torch.cuda.synchronize()
            res["first_call_s"] = round(time.perf_counter() - t, 2)
            (t1, r1), (tn, rn) = cuda_time(gen(1), iters=a.iters), cuda_time(gen(a.new), iters=a.iters)
            res.update(t_first_token_s=t1, t_all_tokens_s=tn, timings_1=r1, timings_n=rn)
            ms = (tn - t1) / (a.new - 1) * 1e3
            res.update(ms_per_step=round(ms, 4), tokens_per_s=round(a.batch * 1e3 / ms, 1))
            if a.profile:
                from torch.profiler import ProfilerActivity, profile
                out = {}
                for n in (1, 5):
                    gen(n)(); torch.cuda.synchronize()
                    with profile(activities=[ProfilerActivity.CUDA]) as pr:
                        gen(n)(); torch.cuda.synchronize()
                    out[n] = kernels(pr)
                rows = []
                for k, (c5, t5) in out[5].items():
                    c1, t1_ = out[1].get(k, [0, 0.0])
                    if c5 > c1:
                        rows.append({"kernel": k[:160], "launches_per_step": (c5 - c1) / 4, "us_per_step": round((t5 - t1_) / 4, 1)})
                rows.sort(key=lambda r: -r["us_per_step"])
                res["decode_kernels_per_step"] = rows[:15]
                res["decode_kernel_us_per_step_total"] = round(sum(r["us_per_step"] for r in rows), 1)
        res["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    except torch.OutOfMemoryError as e:
        res["oom"] = str(e)[:300]
    name = res["gpu"]; g = "H200" if "H200" in name else "H100" if "H100" in name else None
    if g and "ms_per_step" in res:
        fl = (wbytes + kv_step) / (DATASHEET_TBS[g] * 1e12) * 1e3
        res.update(datasheet_tbs=DATASHEET_TBS[g], floor_ms=round(fl, 4), weight_floor_ms=round(wbytes / (DATASHEET_TBS[g] * 1e12) * 1e3, 4),
                   floor_fraction=round(fl / res["ms_per_step"], 3))
    res["gpu_end"] = smi()
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res.get(k) for k in ("model", "batch", "ms_per_step", "tokens_per_s", "floor_ms", "floor_fraction",
                                               "first_call_s", "peak_mem_gb", "oom")}), flush=True)


if __name__ == "__main__":
    main()
