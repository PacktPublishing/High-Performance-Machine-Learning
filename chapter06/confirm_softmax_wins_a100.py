import os
"""Rigorously confirm (or refute) the apparent 'fused beats F.softmax' shapes from the
first sweep. For each candidate shape we run the full cuda_time measurement 5 independent
times and count how often the hand-fused kernel actually beats F.softmax. A real advantage
reproduces across trials; a noise artifact flip-flops.

Same kernel/launcher/timing as the companion notebook. Real A100 80GB via Modal.

Usage:
    modal run confirm_softmax_wins_a100.py
"""
import modal, pathlib

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "numpy<2", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("triton==3.2.0")
)
app = modal.App("ch6-softmax-confirm-a100", image=image)
BASE = os.path.dirname(os.path.abspath(__file__))

with image.imports():
    import torch, numpy as np, triton
    import triton.language as tl
    import torch.nn.functional as F

    def cuda_time(fn, iters=50, warmup=10):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record(); fn(); e.record(); torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
        return float(np.median(np.array(times)))

    @triton.jit
    def softmax_kernel(out_ptr, in_ptr, in_row_stride, out_row_stride,
                       n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
        row_start = tl.program_id(0)
        num_programs = tl.num_programs(0)
        for row in range(row_start, n_rows, num_programs):
            col_offsets = tl.arange(0, BLOCK_SIZE)
            mask = col_offsets < n_cols
            row_ptr = in_ptr + row * in_row_stride + col_offsets
            x = tl.load(row_ptr, mask=mask, other=-float('inf'))
            x = x.to(tl.float32)
            x = x - tl.max(x, axis=0)
            num = tl.exp(x)
            denom = tl.sum(num, axis=0)
            y = num / denom
            out_row_ptr = out_ptr + row * out_row_stride + col_offsets
            tl.store(out_row_ptr, y, mask=mask)

    def softmax(x):
        n_rows, n_cols = x.shape
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        out = torch.empty_like(x)
        grid = (min(n_rows, 2048),)
        softmax_kernel[grid](out, x, x.stride(0), out.stride(0), n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        return out


@app.function(gpu="A100-80GB", timeout=3600)
def confirm():
    dev = "cuda"
    candidates = [
        ("float16", 4096, 4096), ("float16", 4096, 8192), ("float16", 8192, 2048),
        ("bfloat16", 4096, 8192), ("bfloat16", 8192, 2048), ("bfloat16", 4096, 2048),
        ("float16", 4096, 2048),
    ]
    dt_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    TRIALS = 5
    out = []
    for (dt_name, M, N) in candidates:
        dt = dt_map[dt_name]
        rec = {"dtype": dt_name, "M": M, "N": N, "trials": []}
        fused_wins = 0
        for t in range(TRIALS):
            x = torch.randn(M, N, device=dev, dtype=dt)
            f_ms = cuda_time(lambda: softmax(x))
            t_ms = cuda_time(lambda: F.softmax(x, dim=1))
            ratio = t_ms / f_ms  # >1 means fused faster
            rec["trials"].append({"fused_ms": f_ms, "torch_ms": t_ms, "torch_over_fused": ratio})
            if ratio > 1.0:
                fused_wins += 1
            x = None; torch.cuda.empty_cache()
        ratios = [tr["torch_over_fused"] for tr in rec["trials"]]
        rec["fused_wins_of_trials"] = f"{fused_wins}/{TRIALS}"
        rec["ratio_min"] = min(ratios); rec["ratio_med"] = float(np.median(ratios)); rec["ratio_max"] = max(ratios)
        out.append(rec)
    env = {"gpu": torch.cuda.get_device_name(0),
           "cc": ".".join(map(str, torch.cuda.get_device_capability(0))),
           "torch": torch.__version__, "triton": triton.__version__}
    return {"env": env, "results": out}


@app.local_entrypoint()
def main():
    import json
    res = confirm.remote()
    outdir = pathlib.Path(BASE) / "results_a100"; outdir.mkdir(exist_ok=True)
    (outdir / "softmax_win_confirm.json").write_text(json.dumps(res, indent=2))
    print("env:", res["env"])
    print(f"{'dtype':9s}{'M':>7s}{'N':>7s}  {'wins':>6s}  {'ratio min/med/max (t/fused, >1=fused faster)':>44s}")
    for r in res["results"]:
        print(f"{r['dtype']:9s}{r['M']:7d}{r['N']:7d}  {r['fused_wins_of_trials']:>6s}  "
              f"{r['ratio_min']:.2f} / {r['ratio_med']:.2f} / {r['ratio_max']:.2f}")
    print(f"\nWROTE {outdir/'softmax_win_confirm.json'}")
