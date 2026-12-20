"""Chapter 6 (PyTorch 2.14.1 / Triton 3.8.0): the Triton RMSNorm inside eager and compiled Gemma-2B decode.

One process measures one variant:

    eager            unpatched model, dynamic KV cache (Chapter 4 baseline, as ch6_gemma_decode_2p14.py)
    eager_triton     every RMSNorm module (37 in Gemma-2B) patched with the notebook's rmsnorm_fwd_kernel, called
                     through the registered operator below
    eager_triton_nb  the same kernel through the notebook's plain launcher rmsnorm() (no operator registration),
                     as ch6_gemma_decode_2p14.py; compile cannot trace this path without the registration
    compile          model.forward = torch.compile(model.forward, mode="default") with the static KV cache and
                     transformers' automatic compilation off (Chapter 4's compiled decode without CUDA graphs)
    compile_triton   the same compiled decode with the patched RMSNorm modules

The Triton kernel is the notebook's rmsnorm_fwd_kernel, unchanged, registered as a custom operator with
torch.library.triton_op and launched through wrap_triton (Code 6.8), so torch.compile can trace into it. The same
operator is used in eager_triton, so both Triton variants run the same kernel through the same entry point. Gemma's
RMSNorm scales by (1 + w), so the patch passes the precomputed FP32 tensor (1 + w) as the kernel's weight; each
patched module is checked against its original forward before timing.

Decode timing is Chapter 4's: Gemma-2B-IT FP16, SDPA attention, the 512-token prompt of case_study/experiments.py,
decode ms per token = (t(20 new tokens) - t(1 new token)) / 19, each t the median of 10 calls after 2 warm-up calls.
Graph breaks: torch._dynamo's counters (and TORCH_LOGS=graph_breaks in the job log).

    python ch6_rmsnorm_compiled_decode.py --variant compile_triton --out r1_compile_triton.json
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CASE = os.environ.get("CH6_CASE_STUDY", os.path.join(HERE, "..", "..", "case_study"))
sys.path.insert(0, CASE)
import ch6_measure_2p14 as cm  # noqa: E402
import matmul_sizes_2p14 as ms  # noqa: E402

VARIANTS = ("eager", "eager_triton", "compile", "compile_triton", "eager_triton_nb")


def register_op(kernel):
    import torch
    import triton
    from torch.library import triton_op, wrap_triton

    @triton_op("ch6dec::rmsnorm", mutates_args={})
    def rmsnorm_op(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        n_rows, n_cols = x.shape
        out = torch.empty_like(x)
        wrap_triton(kernel)[(n_rows,)](x, weight, out, x.stride(0), out.stride(0), n_cols, eps,
                                       BLOCK_SIZE=triton.next_power_of_2(n_cols))
        return out
    return torch.ops.ch6dec.rmsnorm


def main(variant, out):
    import torch
    import torch._dynamo as dynamo
    from torch._dynamo.utils import counters
    import transformers
    import experiments as ex
    import experiment_config as cfg
    state_before = cm.gpu_state()
    ns = cm.load_defs()
    op = register_op(ns["rmsnorm_fwd_kernel"])
    tok, model = ex._generator()
    inputs = ex._prompt(tok)
    norms = [(n, m) for n, m in model.named_modules() if type(m).__name__.endswith("RMSNorm")]
    patched = "triton" in variant
    launch = ns["rmsnorm"] if variant == "eager_triton_nb" else op
    if patched:
        for name, m in norms:
            eps = float(getattr(m, "eps", getattr(m, "variance_epsilon", 1e-6)))
            w1 = (1.0 + m.weight.detach().float()).contiguous()
            orig = m.forward

            def fwd(x, _w=w1, _eps=eps):
                shp = x.shape
                return launch(x.reshape(-1, shp[-1]).contiguous(), _w, _eps).view(shp)
            probe = torch.randn(4, m.weight.shape[0], device="cuda", dtype=torch.float16)
            with torch.inference_mode():
                a, b = orig(probe), fwd(probe)
            if not torch.allclose(a.float(), b.float(), atol=1e-2, rtol=1e-2):
                raise SystemExit(f"{name}: Triton RMSNorm does not match {type(m).__name__}.forward")
            m.forward = fwd
    kw = {}
    compiled = variant.startswith("compile")
    if compiled:
        kw = {"cache_implementation": "static", **(ex._autocompile_kw() or {})}
        dynamo.reset()
        model.forward = torch.compile(model.forward, mode="default")

    def gen(n):
        return lambda: model.generate(**inputs, max_new_tokens=n, min_new_tokens=n, do_sample=False,
                                      pad_token_id=tok.eos_token_id, **kw)

    with torch.inference_mode():
        torch.cuda.synchronize(); t0 = time.perf_counter()
        gen(cfg.NEW_TOKENS)()                    # first call: compilation and Triton JIT
        torch.cuda.synchronize(); first = time.perf_counter() - t0
        t1 = ex._cuda_time(gen(1))
        tn = ex._cuda_time(gen(cfg.NEW_TOKENS))
        ids = gen(cfg.NEW_TOKENS)()[0, inputs["input_ids"].shape[1]:].tolist()
    gb = dict(counters.get("graph_break", {}))
    res = {"kind": "rmsnorm_in_compiled_decode", "variant": variant,
           "env": {**ms.env_info(" ".join(["python"] + sys.argv)), "transformers": transformers.__version__},
           "gpu_state_before": state_before, "model": cfg.MODELS["generator"], "dtype": cfg.DTYPE,
           "prompt_tokens": int(inputs["input_ids"].shape[1]), "new_tokens": cfg.NEW_TOKENS,
           "rmsnorm_modules": len(norms), "rmsnorm_modules_patched": len(norms) if patched else 0,
           "compile_mode": "default" if compiled else None, "kv_cache": "static" if compiled else "dynamic",
           "first_call_s": first, "t_first_token_s": t1, "t_all_tokens_s": tn,
           "decode_ms_per_token": (tn - t1) / (cfg.NEW_TOKENS - 1) * 1000,
           "graph_breaks": {"total": sum(gb.values()), "reasons": {str(k)[:300]: v for k, v in gb.items()}},
           "unique_graphs": counters.get("stats", {}).get("unique_graphs"),
           "greedy_tokens": ids, "gpu_state_after": cm.gpu_state()}
    json.dump(res, open(out, "w"), indent=2)
    print(json.dumps({"variant": variant, "decode_ms_per_token": round(res["decode_ms_per_token"], 3),
                      "first_call_s": round(first, 1), "graph_breaks": res["graph_breaks"]["total"]}), flush=True)


def aggregate(out, files):
    import statistics
    runs = [json.load(open(f)) for f in files]
    by = {v: [r for r in runs if r["variant"] == v] for v in VARIANTS}

    def st(xs):
        return {"median": statistics.median(xs), "min": min(xs), "max": max(xs), "n": len(xs), "values": xs}
    summ = {v: {"decode_ms_per_token": st([r["decode_ms_per_token"] for r in rs]),
                "first_call_s": st([r["first_call_s"] for r in rs]),
                "graph_breaks": sorted({r["graph_breaks"]["total"] for r in rs}),
                "graph_break_reasons": rs[0]["graph_breaks"]["reasons"] if rs else {},
                "rmsnorm_modules_patched": rs[0]["rmsnorm_modules_patched"] if rs else None}
            for v, rs in by.items() if rs}
    save = {}
    for base, tri in (("eager", "eager_triton"), ("compile", "compile_triton"), ("eager", "eager_triton_nb")):
        if base in summ and tri in summ:
            b, t = summ[base]["decode_ms_per_token"]["median"], summ[tri]["decode_ms_per_token"]["median"]
            # paired by round: each round ran the four variants back to back
            pr = [x["decode_ms_per_token"] / y["decode_ms_per_token"] for x, y in
                  zip(sorted(by[tri], key=lambda r: r["round"]), sorted(by[base], key=lambda r: r["round"]))]
            save[f"{base}:{tri}"] = {"ms_saved_per_token": b - t, "triton_over_base_median": t / b,
                          "triton_over_base_per_round": st(pr)}
    tok_ref = by["eager"][0]["greedy_tokens"] if by["eager"] else None
    same = {v: all(r["greedy_tokens"] == tok_ref for r in rs) for v, rs in by.items() if rs}
    res = {"summary": summ, "triton_rmsnorm_saving": save, "same_greedy_tokens_as_eager": same,
           "env": runs[0]["env"], "model": runs[0]["model"], "dtype": runs[0]["dtype"],
           "prompt_tokens": runs[0]["prompt_tokens"], "new_tokens": runs[0]["new_tokens"],
           "rmsnorm_modules": runs[0]["rmsnorm_modules"],
           "rounds": [{"round": r["round"], "position": r["position"], "variant": r["variant"],
                       "decode_ms_per_token": r["decode_ms_per_token"], "first_call_s": r["first_call_s"],
                       "gpu_state_before": r["gpu_state_before"], "gpu_state_after": r["gpu_state_after"]}
                      for r in sorted(runs, key=lambda r: (r["round"], r["position"]))]}
    json.dump(res, open(out, "w"), indent=2)
    print(json.dumps({v: round(s["decode_ms_per_token"]["median"], 3) for v, s in summ.items()}), json.dumps(save))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="?", default="run", choices=["run", "aggregate"])
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--position", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("files", nargs="*")
    a = ap.parse_args()
    if a.what == "aggregate":
        aggregate(a.out, a.files)
    else:
        main(a.variant, a.out)
        d = json.load(open(a.out)); d["round"], d["position"] = a.round, a.position
        json.dump(d, open(a.out, "w"), indent=2)
