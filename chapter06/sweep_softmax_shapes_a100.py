import os
"""A100 softmax shape/dtype sweep to locate the regime (if any) where the chapter's
hand-fused Triton softmax beats torch's F.softmax.

Uses the EXACT kernel, launcher, naive baseline, and CUDA-event timing helper from
chapter06_companion_v4.ipynb (cells 3, 7, 9) so the numbers are directly comparable to
the recorded results_a100/ run. Nothing here is fabricated: it runs on a real A100 80GB
through the author's Modal account and prints/returns the measured medians.

Usage:
    modal run sweep_softmax_shapes_a100.py
"""
import modal, pathlib

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "numpy<2", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("triton==3.2.0")
)
app = modal.App("ch6-softmax-sweep-a100", image=image)

BASE = os.path.dirname(os.path.abspath(__file__))

# Deferred to the container. Defining the kernel at MODULE scope here is what lets Triton's
# JIT find `tl` in the kernel's globals (a @triton.jit defined inside a function cannot).
with image.imports():
    import torch, numpy as np, triton
    import triton.language as tl
    import torch.nn.functional as F

    # --- cuda_time: identical to companion cell 3 ---
    def cuda_time(fn, iters=50, warmup=10):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record(); fn(); e.record(); torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
        times = np.array(times)
        return float(np.median(times)), float(np.percentile(times, 10)), float(np.percentile(times, 90))

    # --- softmax_kernel + launcher: identical to companion cell 7 ---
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
        softmax_kernel[grid](out, x, x.stride(0), out.stride(0),
                             n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        return out

    # --- naive baseline: identical to companion cell 9 ---
    def naive_softmax(x):
        x_max = x.max(dim=1, keepdim=True)[0]
        z = x - x_max
        num = torch.exp(z)
        denom = num.sum(dim=1, keepdim=True)
        return num / denom


@app.function(gpu="A100-80GB", timeout=3600)
def sweep():
    dev = "cuda"
    dtypes = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    # Rows chosen so total elements stay in a sane range; columns span small->large.
    shapes = [
        (4096, 512), (4096, 1024), (4096, 2048), (4096, 4096), (4096, 8192), (2048, 16384),
        (8192, 1024), (8192, 2048), (16384, 512), (16384, 1024), (1024, 2048), (512, 4096),
        (4096, 1000), (4096, 3000), (4096, 100), (65536, 256),
    ]

    rows = []
    for dt_name, dt in dtypes.items():
        for (M, N) in shapes:
            rec = {"dtype": dt_name, "M": M, "N": N}
            try:
                x = torch.randn(M, N, device=dev, dtype=dt)
                y_t = softmax(x)
                y_r = torch.softmax(x, axis=1)
                atol = 1e-5 if dt == torch.float32 else 3e-2
                rec["correct"] = bool(torch.allclose(y_t.float(), y_r.float(), atol=atol))
                n_naive = cuda_time(lambda: naive_softmax(x))
                n_triton = cuda_time(lambda: softmax(x))
                n_torch = cuda_time(lambda: F.softmax(x, dim=1))
                rec["naive_ms"] = n_naive[0]
                rec["fused_ms"] = n_triton[0]
                rec["torch_ms"] = n_torch[0]
                rec["fused_over_naive"] = n_naive[0] / n_triton[0]
                # >1 means the hand-fused kernel is FASTER than F.softmax
                rec["torch_over_fused"] = n_torch[0] / n_triton[0]
            except Exception as ex:
                rec["error"] = f"{type(ex).__name__}: {ex}"
            rows.append(rec)
            x = None
            torch.cuda.empty_cache()

    env = {
        "torch": torch.__version__, "triton": triton.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "cc": ".".join(map(str, torch.cuda.get_device_capability(0))),
    }
    return {"env": env, "rows": rows}


@app.local_entrypoint()
def main():
    import json
    res = sweep.remote()
    outdir = pathlib.Path(BASE) / "results_a100"
    outdir.mkdir(exist_ok=True)
    (outdir / "softmax_shape_sweep.json").write_text(json.dumps(res, indent=2))
    print("env:", res["env"])
    print(f"{'dtype':9s} {'M':>6s} {'N':>6s} {'naive':>9s} {'fused':>9s} {'torch':>9s} "
          f"{'f/naive':>8s} {'t/fused':>8s}  wins?")
    for r in res["rows"]:
        if "error" in r:
            print(f"{r['dtype']:9s} {r['M']:6d} {r['N']:6d}  ERROR: {r['error']}")
            continue
        win = "FUSED" if r["torch_over_fused"] > 1.0 else "torch"
        print(f"{r['dtype']:9s} {r['M']:6d} {r['N']:6d} "
              f"{r['naive_ms']:9.4f} {r['fused_ms']:9.4f} {r['torch_ms']:9.4f} "
              f"{r['fused_over_naive']:8.2f} {r['torch_over_fused']:8.2f}  {win}")
    print(f"\nWROTE {outdir/'softmax_shape_sweep.json'}")
