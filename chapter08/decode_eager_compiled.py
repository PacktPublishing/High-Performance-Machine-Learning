"""Chapter 8, Table 8.6: eager and compiled single-request decode of Llama-3.1-8B-Instruct (BF16) with the chapter's
512-token prompts and 128 output tokens, in Hugging Face transformers. One process measures one variant:

    eager             dynamic KV cache, SDPA attention
    compile_default   model.forward = torch.compile(model.forward, mode="default"), static KV cache, transformers'
                      automatic compilation off (Chapter 4's compiled decode without CUDA graphs)
    compile_graphs    the same with mode="reduce-overhead" (CUDA graphs)

ms per token = (t(128 new tokens) - t(1 new token)) / 127, each t the median of 10 generate() calls after 2 warm-up
calls (the timer of case_study/experiments.py). Prompt: the first prompt of prompts_single.jsonl (Chapter 8's workload).

    python decode_eager_compiled.py --variant eager --prompts prompts_single.jsonl --out r1_eager.json
"""
import argparse, json, statistics, subprocess, sys, time

MODEL, NEW = "meta-llama/Llama-3.1-8B-Instruct", 128


def cuda_time(fn, warmup=2, iters=10):
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(iters):
        torch.cuda.synchronize(); t0 = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def main(variant, prompts, out):
    import torch, transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    smi = lambda: subprocess.getoutput("nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader")  # noqa: E731
    g0 = smi()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
    text = json.loads(open(prompts).readline())["prompt"]
    ids = tok(text, return_tensors="pt").to("cuda")
    kw = {}
    if variant.startswith("compile"):
        kw = {"cache_implementation": "static"}
        if hasattr(GenerationConfig(), "disable_compile"):
            kw["disable_compile"] = True
        model.forward = torch.compile(model.forward, mode="default" if variant == "compile_default" else "reduce-overhead")
    gen = lambda n: (lambda: model.generate(**ids, max_new_tokens=n, min_new_tokens=n, do_sample=False,  # noqa: E731
                                            pad_token_id=tok.eos_token_id, **kw))
    with torch.inference_mode():
        torch.cuda.synchronize(); t = time.perf_counter(); gen(NEW)(); torch.cuda.synchronize(); first = time.perf_counter() - t
        t1, tn = cuda_time(gen(1)), cuda_time(gen(NEW))
    res = {"variant": variant, "model": MODEL, "dtype": "bfloat16", "prompt_tokens": int(ids["input_ids"].shape[1]), "new_tokens": NEW,
           "first_call_s": first, "t_first_token_s": t1, "t_all_tokens_s": tn, "ms_per_token": (tn - t1) / (NEW - 1) * 1e3,
           "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9, "torch": torch.__version__, "transformers": transformers.__version__,
           "gpu_start": g0, "gpu_end": smi()}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("variant", "ms_per_token", "first_call_s")}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["eager", "compile_default", "compile_graphs"], required=True)
    ap.add_argument("--prompts", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    main(a.variant, a.prompts, a.out)
