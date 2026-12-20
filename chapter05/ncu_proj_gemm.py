"""Chapter 5: Nsight Compute target for Llama-3.1-8B's MLP projection GEMMs at decode batch sizes.

One decode step applies Y = X W^T with X = [batch, K] (one new token per sequence) to each projection. This script
runs F.linear in BF16 for gate_proj (K = 4,096, N = 14,336) and down_proj (K = 14,336, N = 4,096) at each batch size,
with cudaProfilerStart/Stop around one call after warm-up, so `ncu --profile-from-start off` captures exactly those
kernels (the GEMM and any split-K reduction). torch.matmul and the compiled decode both dispatch these GEMMs to cuBLAS;
decode_batch_step.py --profile records the kernel names in the model for comparison.

    ncu --profile-from-start off --set full -o gate_proj_M32 python ncu_proj_gemm.py --proj gate_proj --batches 32
    ncu --import gate_proj_M32.ncu-rep --page raw --csv > gate_proj_M32.csv
    python ncu_proj_gemm.py summarize --csv gate_proj_M*.csv down_proj_M*.csv --out proj_summary.json
"""
import argparse
import json
import sys

SHAPES = {"gate_proj": (4096, 14336), "down_proj": (14336, 4096)}


def run(batches, projs):
    import torch
    import torch.nn.functional as F
    order = []
    for name in projs:
        k, n = SHAPES[name]
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
        for b in batches:
            x = torch.randn(b, k, device="cuda", dtype=torch.bfloat16)
            for _ in range(5):
                F.linear(x, w)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            torch.cuda.nvtx.range_push(f"{name}_M{b}"); F.linear(x, w); torch.cuda.nvtx.range_pop()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            order.append({"proj": name, "M": b, "K": k, "N": n})
    print(json.dumps(order))


def summarize(csv_paths, out):
    """One ncu --page raw --csv export per (projection, batch), named <proj>_M<batch>.csv: every kernel in the file
    belongs to that one F.linear call (the GEMM and, for split-K, its reduction)."""
    import csv, os, re
    scale = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "B": 1, "KB": 1e3, "MB": 1e6, "GB": 1e9,
             "nsecond": 1e-9, "usecond": 1e-6, "msecond": 1e-3, "ns": 1e-9, "us": 1e-6, "ms": 1e-3}
    res = []
    for path in csv_paths:
        p, b = re.match(r"(\w+?)_M(\d+)\.csv", os.path.basename(path)).groups(); b = int(b)
        rows = [r for r in csv.reader(open(path)) if r]
        i0 = next(i for i, r in enumerate(rows) if "Kernel Name" in r)
        head, units = rows[i0], dict(zip(rows[i0], rows[i0 + 1]))
        data = [r for r in rows[i0 + 2:] if len(r) == len(head)]
        col = {h: i for i, h in enumerate(head)}

        def num(r, m):
            if m not in col or r[col[m]] in ("", "n/a"):
                return None
            return float(r[col[m]].replace(",", "")) * scale.get(units.get(m, ""), 1)
        k, n = SHAPES[p]
        t = sum(num(r, "gpu__time_duration.sum") for r in data)
        dram = sum((num(r, "dram__bytes_read.sum") or 0) + (num(r, "dram__bytes_write.sum") or 0) for r in data)
        main = max(data, key=lambda r: num(r, "gpu__time_duration.sum"))
        flop = 2 * b * k * n
        clk = num(main, "smsp__cycles_elapsed.avg.per_second")
        res.append({"proj": p, "M": b, "K": k, "N": n, "kernels": [r[col["Kernel Name"]][:120] for r in data],
                    "time_us": round(t * 1e6, 2), "dram_bytes": int(dram),
                    "ai_useful_flop_per_dram_byte": round(flop / dram, 1) if dram else None,
                    "ai_analytic": round(flop / (2 * (b * k + k * n + b * n)), 1),
                    "achieved_tflops": round(flop / t / 1e12, 1), "achieved_dram_gbs": round(dram / t / 1e9),
                    "dram_pct": num(main, "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"),
                    "sm_pct": num(main, "sm__throughput.avg.pct_of_peak_sustained_elapsed"),
                    "tensor_pipe_pct": num(main, "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"),
                    "sm_clock_ghz": (round(clk, 3) if clk < 100 else round(clk / 1e9, 3)) if clk else None})  # unit GHz or 1/s
    res.sort(key=lambda r: (r["proj"], r["M"]))
    json.dump({"rows": res}, open(out, "w"), indent=1)
    for r in res:
        print(json.dumps({k: r[k] for k in ("proj", "M", "time_us", "ai_useful_flop_per_dram_byte", "dram_pct", "sm_pct", "tensor_pipe_pct")}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="run"); ap.add_argument("--batches", default="1,32,128,512")
    ap.add_argument("--proj", default="gate_proj,down_proj"); ap.add_argument("--csv", nargs="*"); ap.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "run":
        run([int(x) for x in a.batches.split(",")], a.proj.split(","))
    else:
        summarize(a.csv, a.out)
    sys.exit(0)
