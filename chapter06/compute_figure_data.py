"""Validate and derive every number used in the Chapter 6 figures.

Nothing here is hand-typed into a plot. This script starts from two sources of
truth and computes the rest:

  1. Measured timings from the executed companion notebook, run on an NVIDIA
     A100 80GB PCIe via Modal (chapter06_companion_v4_executed.ipynb). The
     per-kernel medians are read straight out of the CSVs the notebook wrote to
     results_a100/ (softmax, matmul, autotuning), so the figures cannot drift
     from the recorded run. The single vector-add median has no CSV and is
     transcribed from the executed notebook (cell 5), with the cell noted.
  2. The A100 80GB PCIe datasheet peaks (NVIDIA A100 product datasheet):
       FP32                  19.5  TFLOP/s
       FP16 tensor core     312    TFLOP/s   (FP16 in, FP32 accumulate)
       memory bandwidth    1935    GB/s      (80GB PCIe; the SXM part is 2039)

It then:
  - builds the roofline ceilings and per-kernel (arithmetic-intensity, achieved
    throughput) points, with an explicit FLOP-counting convention;
  - cross-checks that each memory-bound kernel's achieved throughput equals its
    measured effective bandwidth times its arithmetic intensity (the two must
    agree by construction, so a mismatch means a transcription error);
  - works a tiny online-softmax recurrence by hand and asserts it equals the
    reference softmax to machine precision, so the numbers printed in the
    state-diagram figure are provably correct;
  - writes figure_data.json next to this file and a copy into the figures
    directory for generate_all_figures.py.

Run:  python compute_figure_data.py
"""

import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE / "results_a100"

# ----------------------------------------------------------------------------
# 1. Hardware peaks (NVIDIA A100 80GB PCIe)
# ----------------------------------------------------------------------------
A100_FP32_TFLOPS = 19.5      # single precision (non-tensor)
A100_FP16_TC_TFLOPS = 312.0  # FP16 with FP32 accumulate, tensor cores
A100_BW_GBPS = 1935.0        # 80GB PCIe HBM2e bandwidth

FP32_PEAK = A100_FP32_TFLOPS * 1e12       # FLOP/s
FP16_PEAK = A100_FP16_TC_TFLOPS * 1e12    # FLOP/s
BW = A100_BW_GBPS * 1e9                    # bytes/s

# Ridge points: intensity where the sloped memory roof meets each flat roof.
ridge_fp32 = FP32_PEAK / BW
ridge_fp16 = FP16_PEAK / BW


# ----------------------------------------------------------------------------
# 2. Measured timings (read from results_a100/, the A100 80GB PCIe run;
#    torch 2.6.0+cu124 / triton 3.2.0; see results_a100/environment.json).
# ----------------------------------------------------------------------------
def _read_csv(name):
    with open(RESULTS / name) as f:
        return list(csv.DictReader(f))


# --- softmax: two FP16 shapes x {naive, fused Triton, F.softmax} ---
# The representative square shape 4096x4096 is a near-tie with the library; the
# tall 8192x2048 shape is where the hand kernel pulls clearly ahead because the
# library selects a slower kernel for that row-to-column ratio.
_sm = _read_csv("softmax_benchmarks.csv")
_sm_by = {}
for r in _sm:
    _sm_by.setdefault((int(r["M"]), int(r["N"])), {})[r["impl"]] = float(r["median_ms"])

SOFTMAX_SHAPES = [(4096, 4096), (8192, 2048)]   # representative first, win second
SOFTMAX_DTYPE = "FP16"
# The roofline softmax point uses the representative square shape.
SM_ROOFLINE_SHAPE = (4096, 4096)

# cell 5 : vector add (1,000,003 elements, FP32). No CSV; transcribed from the
#          executed notebook (cell 5 printed "0.0660 ms ... ~ 182 GB/s").
VADD_N = 1_000_003
VADD_MS = 0.0660
VADD_BW_REPORTED = 182.0     # GB/s printed by the notebook

# --- matmul: hand kernel vs cuBLAS at M=N=K=1024, FP16 in / FP16 out ---
_mm = {r["impl"]: r for r in _read_csv("matmul_benchmarks.csv")}
MM_SMALL = int(_mm["triton_hand"]["M"])
MM_TRITON_MS = float(_mm["triton_hand"]["median_ms"])
MM_CUBLAS_MS = float(_mm["cublas"]["median_ms"])

# --- autotuned matmul at M=N=K=2048 ---
_at = _read_csv("autotuning_benchmarks.csv")[0]
MM_LARGE = int(_at["M"])
AUTOTUNE_FIRST_MS = float(_at["first_call_ms"])
AUTOTUNE_STEADY_MS = float(_at["steady_median_ms"])


def tflops(flops, ms):
    return flops / (ms * 1e-3) / 1e12


# ----------------------------------------------------------------------------
# 3. Roofline points
# ----------------------------------------------------------------------------
# FLOP-counting convention: every arithmetic op counts as 1 FLOP, including the
# transcendental exp (this is the usual convention for roofline sketches). A
# matmul counts the standard 2*M*N*K. Bytes count the minimum DRAM traffic the
# operation must do: read each input once, write each output once.

def vector_add_point():
    flops = VADD_N                       # one add per element
    bytes_moved = 3 * VADD_N * 4         # read x, read y, write out (FP32)
    ai = flops / bytes_moved
    achieved = tflops(flops, VADD_MS)
    return ai, achieved


def softmax_point():
    R, D = SM_ROOFLINE_SHAPE
    fused_ms = _sm_by[SM_ROOFLINE_SHAPE]["fused_triton"]
    # per row: max(~D) + subtract(D) + exp(D) + sum(D) + divide(D) = 5D
    flops = 5 * R * D
    bytes_moved = 2 * R * D * 2          # read x once, write out once (FP16 = 2 B)
    ai = flops / bytes_moved             # = 5/4 = 1.25, independent of shape
    achieved = tflops(flops, fused_ms)
    return ai, achieved


def matmul_point(n, ms):
    flops = 2 * n * n * n
    bytes_moved = 2 * (3 * n * n)        # read A, read B, write C (FP16 = 2 B)
    ai = flops / bytes_moved
    achieved = tflops(flops, ms)
    return ai, achieved


vadd_ai, vadd_tflops = vector_add_point()
sm_ai, sm_tflops = softmax_point()
mm_small_ai, mm_small_tflops = matmul_point(MM_SMALL, MM_TRITON_MS)
cublas_ai, cublas_tflops = matmul_point(MM_SMALL, MM_CUBLAS_MS)
mm_large_ai, mm_large_tflops = matmul_point(MM_LARGE, AUTOTUNE_STEADY_MS)


# --- consistency check: for a memory-bound kernel, achieved throughput must
#     equal (achieved bandwidth) * (arithmetic intensity). We derive the
#     effective bandwidth from bytes/time and confirm the roofline point agrees.
def check_memory_bound(name, ai, achieved_tflops, bytes_moved, ms):
    eff_bw = bytes_moved / (ms * 1e-3)               # bytes/s
    implied = eff_bw * ai / 1e12                      # TFLOP/s
    assert math.isclose(implied, achieved_tflops, rel_tol=1e-6), \
        f"{name}: {implied} != {achieved_tflops}"
    return eff_bw / 1e9                               # GB/s


vadd_bw = check_memory_bound("vector_add", vadd_ai, vadd_tflops,
                             3 * VADD_N * 4, VADD_MS)
_R, _D = SM_ROOFLINE_SHAPE
sm_bw = check_memory_bound("softmax", sm_ai, sm_tflops,
                           2 * _R * _D * 2, _sm_by[SM_ROOFLINE_SHAPE]["fused_triton"])

# The notebook printed ~182 GB/s for vector add; our recomputation must match.
assert abs(vadd_bw - VADD_BW_REPORTED) < 1.0, (vadd_bw, VADD_BW_REPORTED)

# All matmul points must land right of the FP16 ridge (compute-bound region).
for nm, ai in [("mm1024", mm_small_ai), ("cublas1024", cublas_ai),
               ("mm2048", mm_large_ai)]:
    assert ai > ridge_fp16, f"{nm} AI {ai} should be > FP16 ridge {ridge_fp16}"
# The elementwise/softmax points must land left of the FP32 ridge.
assert vadd_ai < ridge_fp32 and sm_ai < ridge_fp32

# ----------------------------------------------------------------------------
# 4. Softmax benchmark speedups (Figure: honest benchmark bars, two shapes)
# ----------------------------------------------------------------------------
softmax_bench_shapes = []
for (M, N) in SOFTMAX_SHAPES:
    d = _sm_by[(M, N)]
    naive_ms, fused_ms, torch_ms = d["naive"], d["fused_triton"], d["F.softmax"]
    softmax_bench_shapes.append({
        "label": f"{M} x {N}", "M": M, "N": N,
        "naive_ms": naive_ms, "fused_ms": fused_ms, "torch_ms": torch_ms,
        "speedup_vs_naive": round(naive_ms / fused_ms, 2),
        "speedup_vs_torch": round(torch_ms / fused_ms, 2),
    })

# Sanity: fusion beats the naive multi-pass at both shapes; the library is a
# near-tie at the square shape and slower at the tall shape.
assert softmax_bench_shapes[0]["speedup_vs_naive"] > 2.5
assert 0.9 <= softmax_bench_shapes[0]["speedup_vs_torch"] <= 1.1   # near tie
assert softmax_bench_shapes[1]["speedup_vs_torch"] > 1.2           # clear win

# ----------------------------------------------------------------------------
# 5. Autotuning first-call vs steady state
# ----------------------------------------------------------------------------
autotune_ratio = AUTOTUNE_FIRST_MS / AUTOTUNE_STEADY_MS

# ----------------------------------------------------------------------------
# 6. Online-softmax numeric example (for the state-diagram figure)
# ----------------------------------------------------------------------------
# One query attends over two key/value blocks. We walk the exact recurrence the
# kernel runs (running max m, running denom l, running weighted output acc) and
# assert the result equals the plain softmax-weighted output. The intermediate
# values printed here are what the figure annotates.
def online_softmax_example():
    # Two blocks of scores (pre-softmax logits) and matching 1-D "values".
    block_scores = [[1.0, 3.0], [2.0, 5.0]]
    block_values = [[10.0, 20.0], [30.0, 40.0]]

    m = -math.inf
    l = 0.0
    acc = 0.0
    trace = []
    for scores, values in zip(block_scores, block_values):
        m_block = max(scores)
        m_new = max(m, m_block)
        correction = math.exp(m - m_new) if m != -math.inf else 0.0
        # rescale prior state to the new max, then fold in this block
        l = l * correction
        acc = acc * correction
        p = [math.exp(s - m_new) for s in scores]
        l += sum(p)
        acc += sum(pi * vi for pi, vi in zip(p, values))
        m = m_new
        trace.append({
            "scores": scores, "values": values,
            "m_block": m_block, "m": m,
            "correction": round(correction, 6),
            "l": round(l, 6), "acc": round(acc, 6),
            "out": round(acc / l, 6),
        })

    online_out = acc / l

    # Reference: softmax over all scores, weighted sum of all values.
    all_scores = [s for blk in block_scores for s in blk]
    all_values = [v for blk in block_values for v in blk]
    mx = max(all_scores)
    ex = [math.exp(s - mx) for s in all_scores]
    denom = sum(ex)
    ref_out = sum(e * v for e, v in zip(ex, all_values)) / denom

    assert math.isclose(online_out, ref_out, rel_tol=1e-12), (online_out, ref_out)
    return trace, online_out, ref_out


trace, online_out, ref_out = online_softmax_example()

# ----------------------------------------------------------------------------
# 7. Emit
# ----------------------------------------------------------------------------
data = {
    "a100": {"fp32_tflops": A100_FP32_TFLOPS, "fp16_tc_tflops": A100_FP16_TC_TFLOPS,
             "bw_gbps": A100_BW_GBPS, "ridge_fp32": round(ridge_fp32, 2),
             "ridge_fp16": round(ridge_fp16, 2)},
    "roofline": {
        "ceilings": {"fp32": FP32_PEAK / 1e12, "fp16": FP16_PEAK / 1e12,
                     "bw_gbps": A100_BW_GBPS},
        "points": [
            {"name": "vector add", "ai": vadd_ai, "tflops": vadd_tflops,
             "bound": "memory", "note": "1 add / elem, FP32"},
            {"name": "fused softmax", "ai": sm_ai, "tflops": sm_tflops,
             "bound": "memory",
             "note": f"{SM_ROOFLINE_SHAPE[0]}x{SM_ROOFLINE_SHAPE[1]} FP16"},
            {"name": "matmul (hand, 1024)", "ai": mm_small_ai,
             "tflops": mm_small_tflops, "bound": "compute", "note": "FP16"},
            {"name": "cuBLAS (1024)", "ai": cublas_ai, "tflops": cublas_tflops,
             "bound": "compute", "note": "FP16 reference"},
            {"name": "matmul (autotuned, 2048)", "ai": mm_large_ai,
             "tflops": mm_large_tflops, "bound": "compute", "note": "FP16"},
        ],
    },
    "softmax_bench": {
        "dtype": SOFTMAX_DTYPE,
        "shapes": softmax_bench_shapes,
    },
    "autotune": {
        "first_ms": AUTOTUNE_FIRST_MS, "steady_ms": AUTOTUNE_STEADY_MS,
        "ratio": round(autotune_ratio, 0), "size": MM_LARGE,
    },
    "matmul_tiling": {"BM": 64, "BN": 64, "BK": 32, "note": "notebook defaults"},
    "online_softmax": {"trace": trace, "out": round(online_out, 6)},
}


def _dump(path):
    path.write_text(json.dumps(data, indent=2))
    print(f"  wrote {path}")


if __name__ == "__main__":
    figures_dir = (HERE.parent / "chapters" / "chapter06" / "figures")

    print("NVIDIA A100 80GB PCIe roofline ridge points:")
    print(f"  FP32 ridge : {ridge_fp32:6.1f} FLOP/byte")
    print(f"  FP16 ridge : {ridge_fp16:6.1f} FLOP/byte")
    print("\nRoofline points (arithmetic intensity, achieved throughput):")
    for p in data["roofline"]["points"]:
        print(f"  {p['name']:26s}  AI={p['ai']:8.3f} FLOP/B   "
              f"{p['tflops']:8.3f} TFLOP/s  [{p['bound']}]")
    print(f"\n  vector-add effective BW : {vadd_bw:6.1f} GB/s "
          f"(notebook reported {VADD_BW_REPORTED})")
    print(f"  softmax  effective BW   : {sm_bw:6.1f} GB/s "
          f"({sm_bw / A100_BW_GBPS * 100:.0f}% of peak, "
          f"{SM_ROOFLINE_SHAPE[0]}x{SM_ROOFLINE_SHAPE[1]})")
    print("\nSoftmax benchmark (FP16), per shape:")
    for s in softmax_bench_shapes:
        print(f"  {s['label']:14s}  naive {s['naive_ms']:.4f}  "
              f"fused {s['fused_ms']:.4f}  F.softmax {s['torch_ms']:.4f}  "
              f"| {s['speedup_vs_naive']:.2f}x vs naive, "
              f"{s['speedup_vs_torch']:.2f}x vs library")
    print(f"\nMatmul (1024 FP16): Triton {MM_TRITON_MS:.4f} ms "
          f"({mm_small_tflops:.1f} TFLOP/s), cuBLAS {MM_CUBLAS_MS:.4f} ms "
          f"({cublas_tflops:.1f} TFLOP/s) -> {MM_TRITON_MS/MM_CUBLAS_MS:.2f}x, "
          f"{cublas_tflops and mm_small_tflops/cublas_tflops*100:.0f}% of cuBLAS")
    print(f"Autotune: first {AUTOTUNE_FIRST_MS} ms, steady {AUTOTUNE_STEADY_MS} ms "
          f"-> {autotune_ratio:,.0f}x")
    print("\nOnline-softmax recurrence trace:")
    for i, t in enumerate(trace):
        print(f"  block {i}: m={t['m']:.1f}  correction={t['correction']:.4f}  "
              f"l={t['l']:.4f}  acc={t['acc']:.4f}  out={t['out']:.4f}")
    print(f"  online out = {online_out:.6f}   reference softmax out = {ref_out:.6f}")
    print("  -> online recurrence matches reference to machine precision.")

    _dump(HERE / "figure_data.json")
    if figures_dir.exists():
        _dump(figures_dir / "figure_data.json")
    print("\nAll figure numbers validated.")
