"""Chapter 5: empirical roofline of one GPU from a BF16 GEMM sweep and a device-to-device copy.

    skinny sweep   C[M, N] = A[M, K] @ B[K, N] in BF16 with N = K = 4,096 and M = 1, 2, 4, ..., 8,192
    square sweep   M = N = K = 256, 512, ..., 16,384
    copy           y.copy_(x) for 64 MiB to 4 GiB FP32 buffers (bytes moved = read + write, as exp_roofs in
                   case_study/experiments_extra.py)

Arithmetic intensity of a GEMM = 2MKN / [s(MK + KN + MN)] with s = 2 bytes (each operand read once, the output written
once: Chapter 5's formula). Each point is the median of `--iters` CUDA-event timings after `--warmup` calls; the whole
sweep is repeated `--repeats` times in one process, and the JSON keeps every repeat and the median across repeats.
Measured memory roof = the largest median copy rate; measured compute roof = the largest median GEMM rate; measured
ridge = compute roof / memory roof. GEMM operands rotate through --l2-rotate-mb of distinct buffers so that small
operands are read from device memory, not from L2; the skinny sweep is also run without rotation (warm L2) for
comparison.

    python empirical_roofline.py --out roofline.json
"""
import argparse
import json
import statistics
import subprocess
import time

import torch

DATASHEET = {"H100": {"bf16_dense_tflops": 989.0, "hbm_tbs": 3.35}, "H200": {"bf16_dense_tflops": 989.0, "hbm_tbs": 4.8}}


def ev_time(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); e.synchronize()
        ts.append(s.elapsed_time(e) / 1e3)
    return statistics.median(ts)


def gemm_point(m, n, k, warmup, iters, rotate_mb=0):
    """rotate_mb > 0: cycle through enough distinct operand pairs that each call reads operands not left in L2 by the
    previous calls (H100 L2 = 50 MB; a 4,096 x 4,096 BF16 weight is 32 MiB and stays L2-resident without rotation)."""
    flop, byt = 2 * m * n * k, 2 * (m * k + k * n + m * n)
    nbuf = max(1, -(-rotate_mb * 2 ** 20 // byt)) if rotate_mb else 1
    ops = [(torch.randn(m, k, device="cuda", dtype=torch.bfloat16), torch.randn(k, n, device="cuda", dtype=torch.bfloat16))
           for _ in range(nbuf)]
    reps = max(1, int(2e9 // (2 * m * n * k)))          # small GEMMs: several per timing so one timing lasts >~ 10 us
    reps = max(min(reps, 200), min(nbuf, 200))

    def f():
        for i in range(reps):
            a, b = ops[i % nbuf]
            torch.matmul(a, b)
    t = ev_time(f, warmup, iters) / reps
    del ops
    return {"M": m, "N": n, "K": k, "time_us": round(t * 1e6, 3), "tflops": round(flop / t / 1e12, 2),
            "ai_flop_per_byte": round(flop / byt, 2), "gbs_min_bytes": round(byt / t / 1e9, 1), "reps_per_timing": reps,
            "operand_sets": nbuf}


def copy_point(nbytes, warmup, iters):
    x = torch.empty(nbytes // 4, device="cuda", dtype=torch.float32); y = torch.empty_like(x)
    t = ev_time(lambda: y.copy_(x), warmup, iters)
    return {"bytes_per_buffer": nbytes, "time_us": round(t * 1e6, 2), "gbs": round(2 * nbytes / t / 1e9, 1)}


def smi():
    return subprocess.getoutput("nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,"
                                "clocks_event_reasons.active --format=csv,noheader")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=5); ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--max-square", type=int, default=16384)
    ap.add_argument("--l2-rotate-mb", type=int, default=256, help="operand bytes cycled through per timing (0 = warm L2)")
    a = ap.parse_args()
    name = torch.cuda.get_device_name(0)
    gpu = "H200" if "H200" in name else "H100" if "H100" in name else name
    skinny = [2 ** i for i in range(14)]
    square = [s for s in (256, 512, 1024, 2048, 4096, 8192, 12288, 16384) if s <= a.max_square]
    copies = [64 << 20, 256 << 20, 1 << 30, 4 << 30]
    res = {"gpu": name, "torch": torch.__version__, "cuda": torch.version.cuda, "cublas_note": "torch.matmul (cuBLAS/cuBLASLt)",
           "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
           "datasheet": DATASHEET.get(gpu), "l2_rotate_mb": a.l2_rotate_mb, "gpu_state_start": smi(), "repeats": []}
    t0 = time.time()
    for r in range(a.repeats):
        rot = a.l2_rotate_mb
        rep = {"skinny_n_k_4096": [gemm_point(m, 4096, 4096, a.warmup, a.iters, rot) for m in skinny],
               "square": [gemm_point(s, s, s, a.warmup, a.iters, rot) for s in square],
               "skinny_n_k_4096_warm_l2": [gemm_point(m, 4096, 4096, a.warmup, a.iters, 0) for m in skinny],
               "copy": [copy_point(b, a.warmup, a.iters) for b in copies], "gpu_state": smi()}
        res["repeats"].append(rep)
        print(f"repeat {r}: square max {max(p['tflops'] for p in rep['square'])} TFLOP/s, "
              f"copy max {max(p['gbs'] for p in rep['copy'])} GB/s, {rep['gpu_state']}", flush=True)
    med = lambda key, i, f: statistics.median(rep[key][i][f] for rep in res["repeats"])  # noqa: E731
    rng = lambda key, i, f: [min(rep[key][i][f] for rep in res["repeats"]), max(rep[key][i][f] for rep in res["repeats"])]  # noqa: E731
    summ = {}
    for key in ("skinny_n_k_4096", "square", "skinny_n_k_4096_warm_l2"):
        summ[key] = [{**{k: res["repeats"][0][key][i][k] for k in ("M", "N", "K", "ai_flop_per_byte")},
                      "tflops": med(key, i, "tflops"), "tflops_range": rng(key, i, "tflops"), "time_us": med(key, i, "time_us"),
                      "gbs_min_bytes": med(key, i, "gbs_min_bytes")} for i in range(len(res["repeats"][0][key]))]
    summ["copy"] = [{"bytes_per_buffer": res["repeats"][0]["copy"][i]["bytes_per_buffer"], "gbs": med("copy", i, "gbs"),
                     "gbs_range": rng("copy", i, "gbs")} for i in range(len(copies))]
    mem = max(p["gbs"] for p in summ["copy"])
    comp = max(p["tflops"] for p in summ["skinny_n_k_4096"] + summ["square"])
    summ["measured_memory_roof_gbs"] = mem
    summ["measured_compute_roof_tflops"] = comp
    summ["measured_ridge_flop_per_byte"] = round(comp * 1e12 / (mem * 1e9), 1)
    ds = DATASHEET.get(gpu)
    if ds:
        summ["memory_roof_pct_of_datasheet"] = round(100 * mem / (ds["hbm_tbs"] * 1e3), 1)
        summ["compute_roof_pct_of_datasheet"] = round(100 * comp / ds["bf16_dense_tflops"], 1)
        summ["datasheet_ridge_flop_per_byte"] = round(ds["bf16_dense_tflops"] / ds["hbm_tbs"], 1)
    # first skinny M whose GEMM reaches 90% of the compute roof
    summ["skinny_first_m_at_90pct_of_compute_roof"] = next((p["M"] for p in summ["skinny_n_k_4096"] if p["tflops"] >= 0.9 * comp), None)
    res["summary"] = summ
    res["gpu_state_end"] = smi(); res["wall_s"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if not isinstance(v, list)}), flush=True)


if __name__ == "__main__":
    main()
