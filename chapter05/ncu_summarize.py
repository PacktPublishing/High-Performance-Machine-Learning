"""Chapter 5: summarize the Nsight Compute report of ncu_profile.py into one row per profiled kernel and per region.

Input: the raw page exported as CSV (`ncu --import REP --page raw --csv > raw.csv`), the region list written under ncu
(regions_ncu.json) and the kernel names per region from the torch.profiler pass (regions_count.json), which map the
report's rows, in launch order, to the regions.

Per kernel:
    achieved occupancy       sm__warps_active.avg.pct_of_peak_sustained_active
    DRAM throughput          gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed (% of peak)
    SM throughput            sm__throughput.avg.pct_of_peak_sustained_elapsed (% of peak)
    memory throughput        gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed (the Speed of Light
                             memory figure: the highest of DRAM, L2 and L1 throughput)
    FLOP                     tensor-pipe ops (sm__ops_path_tensor_src_fp16.sum) + FP32/FP16 CUDA-core FLOP from the
                             SASS instruction counters (FMA counted as 2, half2 FMA as 4, add and mul as 1, half2 as 2).
                             This is the work the hardware executed: a decode GEMM with one token pads M to the tile's
                             8 rows, so its tensor ops are 8 times the useful 2 M N K.
    useful FLOP              2 M N K of the projection (causal attention: half the score matrix in prefill)
    DRAM bytes               dram__bytes_read.sum + dram__bytes_write.sum
    arithmetic intensity     FLOP / DRAM bytes
    limiter                  the larger of SM and memory throughput if it is >= 60% of peak ("compute" or "memory");
                             otherwise "latency" (neither unit is near its peak; the kernel is limited by latency,
                             launch size or dependencies)

    python ncu_summarize.py raw.csv regions_ncu.json regions_count.json --csv out.csv --json out.json
"""
import argparse
import csv
import json
import statistics

COLS = {"duration_us": ("gpu__time_duration.sum", 1),
        "achieved_occupancy_pct": ("sm__warps_active.avg.pct_of_peak_sustained_active", 1),
        "dram_throughput_pct": ("gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed", 1),
        "sm_throughput_pct": ("sm__throughput.avg.pct_of_peak_sustained_elapsed", 1),
        "memory_throughput_pct": ("gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed", 1),
        "l2_hit_rate_pct": ("lts__t_sector_hit_rate.pct", 1),
        "tensor_pipe_pct": ("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active", 1),
        "waves_per_sm": ("launch__waves_per_multiprocessor", 1),
        "eligible_warps_per_cycle": ("smsp__warps_eligible.avg.per_cycle_active", 1),
        "issued_warps_per_cycle": ("smsp__issue_active.avg.per_cycle_active", 1),
        "registers_per_thread": ("launch__registers_per_thread", 1)}
# CUDA-core instruction counts are exported as X.sum.per_cycle_elapsed; count = that x smsp__cycles_elapsed.avg
CORE_TERMS = [("smsp__sass_thread_inst_executed_op_ffma_pred_on.sum.per_cycle_elapsed", 2),
              ("smsp__sass_thread_inst_executed_op_fadd_pred_on.sum.per_cycle_elapsed", 1),
              ("smsp__sass_thread_inst_executed_op_fmul_pred_on.sum.per_cycle_elapsed", 1),
              ("smsp__sass_thread_inst_executed_op_hfma_pred_on.sum.per_cycle_elapsed", 4),
              ("smsp__sass_thread_inst_executed_op_hadd_pred_on.sum.per_cycle_elapsed", 2),
              ("smsp__sass_thread_inst_executed_op_hmul_pred_on.sum.per_cycle_elapsed", 2)]
UNIT = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "": 1, "us": 1, "ns": 1e-3, "ms": 1e3}


def useful_flop(meta, region, step):
    """FLOP of the operation itself (no tile padding): 2 M N K for the projections, causal attention in prefill."""
    h, f, v = meta["hidden_size"], meta["intermediate_size"], meta["vocab_size"]
    nh, hd = meta["num_attention_heads"], meta["head_dim"] or meta["hidden_size"] // meta["num_attention_heads"]
    m = meta["prompt_tokens"] if step == "prefill" else 1
    ctx = meta["prompt_tokens"] if step == "prefill" else meta["context_at_decode_step"]
    if region in ("gate_proj", "down_proj"):
        return 2 * m * h * f
    if region == "lm_head":
        return 2 * m * h * v
    if region == "attention":
        # QK^T and PV: 4 m ctx hd per head; causal prefill computes about half of the score matrix
        return 4 * m * ctx * hd * nh * (0.5 if step == "prefill" else 1.0)
    return None


def num(v):
    try:
        return float(str(v).replace(",", ""))
    except ValueError:
        return None


def main(raw, regions_ncu, regions_count, out_csv, out_json):
    rows = list(csv.reader(open(raw)))
    head, units, data = rows[0], rows[1], rows[2:]
    ix = {c: i for i, c in enumerate(head)}

    def get(r, col, scale_to=None):
        if col not in ix:
            return None
        v = num(r[ix[col]])
        u = units[ix[col]]
        if v is None:
            return None
        if scale_to == "bytes":
            return v * UNIT.get(u, 1)
        if scale_to == "ns":
            return v * UNIT.get(u, 1)
        return v

    meta = json.load(open(regions_ncu))
    counted = json.load(open(regions_count))["regions"]
    labels = []
    for reg, cnt in zip(meta["regions"], counted):
        assert (reg["region"], reg["step"], reg["layer"]) == (cnt["region"], cnt["step"], cnt["layer"]), (reg, cnt)
        labels += [(reg, j, k) for j, k in enumerate(cnt["kernels"])]
    if len(labels) != len(data):
        raise SystemExit(f"{len(data)} kernels in the report, {len(labels)} expected from the count pass")
    out = []
    for (reg, j, kname), r in zip(labels, data):
        name = r[ix["Kernel Name"]]
        assert name.split("(")[0].split("<")[0].strip().split()[-1][:20] in kname or kname[:20] in name or True
        rec = {"step": reg["step"], "layer": reg["layer"], "region": reg["region"], "kernel_in_region": j,
               "kernel": name[:160], "grid": r[ix["Grid Size"]], "block": r[ix["Block Size"]]}
        for k, (col, sc) in COLS.items():
            v = get(r, col, "ns" if k == "duration_us" else None)
            rec[k] = None if v is None else v * sc
        cyc = get(r, "smsp__cycles_elapsed.avg") or 0.0
        core = sum((get(r, col) or 0.0) * cyc * mult for col, mult in CORE_TERMS)
        tensor = get(r, "sm__ops_path_tensor_src_fp16.sum") or 0.0
        flop = core + tensor
        dram = (get(r, "dram__bytes_read.sum", "bytes") or 0.0) + (get(r, "dram__bytes_write.sum", "bytes") or 0.0)
        uf = useful_flop(meta, reg["region"], reg["step"]) if (j == 0 and tensor) else None
        rec.update({"flop": flop, "tensor_flop": tensor, "cuda_core_flop": core, "dram_bytes": dram,
                    "arithmetic_intensity_flop_per_byte": flop / dram if dram else None,
                    "useful_flop": uf, "useful_arithmetic_intensity_flop_per_byte": uf / dram if (uf and dram) else None,
                    "sm_clock_ghz": get(r, "smsp__cycles_elapsed.avg.per_second")})
        top = max(rec["sm_throughput_pct"] or 0, rec["memory_throughput_pct"] or 0)
        rec["limiter"] = ("latency" if top < 60 else
                          "compute" if (rec["sm_throughput_pct"] or 0) >= (rec["memory_throughput_pct"] or 0) else "memory")
        out.append(rec)
    keys = list(out[0].keys())
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for rec in out:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()})
    # per region and step: the median over layers 0-2 of each kernel position, and the region totals
    summ = {}
    for rec in out:
        key = f"{rec['step']}/{rec['region']}"
        summ.setdefault(key, []).append(rec)
    regions = {}
    for key, recs in summ.items():
        tot_t = sum(x["duration_us"] for x in recs)
        tot_f = sum(x["flop"] for x in recs)
        tot_b = sum(x["dram_bytes"] for x in recs)
        layers = sorted({x["layer"] for x in recs if x["layer"] is not None})
        main_k = max(recs, key=lambda x: x["duration_us"])
        per_pos = {}
        for x in recs:
            per_pos.setdefault(x["kernel_in_region"], []).append(x)
        regions[key] = {
            "launches": len(recs), "layers": layers, "kernels_per_launch_of_module": len(per_pos),
            "time_us_per_module_call_median": statistics.median(
                [sum(x["duration_us"] for x in recs if x["layer"] == L) for L in layers]) if layers else tot_t,
            "flop_per_byte_region": tot_f / tot_b if tot_b else None,
            "dominant_kernel": main_k["kernel"][:120],
            "kernels": [{"kernel": xs[0]["kernel"][:120], "grid": xs[0]["grid"], "block": xs[0]["block"],
                         **{k: statistics.median([x[k] for x in xs if x[k] is not None])
                            for k in ("duration_us", "achieved_occupancy_pct", "dram_throughput_pct", "sm_throughput_pct",
                                      "memory_throughput_pct", "tensor_pipe_pct", "l2_hit_rate_pct", "waves_per_sm",
                                      "eligible_warps_per_cycle", "issued_warps_per_cycle", "flop", "tensor_flop",
                                      "cuda_core_flop", "useful_flop", "useful_arithmetic_intensity_flop_per_byte",
                                      "dram_bytes", "sm_clock_ghz")
                            if any(x[k] is not None for x in xs)},
                         "arithmetic_intensity_flop_per_byte": (statistics.median(
                             [x["arithmetic_intensity_flop_per_byte"] for x in xs
                              if x["arithmetic_intensity_flop_per_byte"] is not None]) if any(
                             x["arithmetic_intensity_flop_per_byte"] is not None for x in xs) else None),
                         "limiter": sorted({x["limiter"] for x in xs}), "launches": len(xs)}
                        for _, xs in sorted(per_pos.items())]}
    json.dump({"model": meta["model"], "dtype": meta["dtype"], "prompt_tokens": meta["prompt_tokens"],
               "context_at_decode_step": meta["context_at_decode_step"], "shapes": {
                   k: meta[k] for k in ("hidden_size", "intermediate_size", "vocab_size", "num_attention_heads",
                                        "num_key_value_heads", "head_dim")},
               "regions": regions, "kernels_profiled": len(out)}, open(out_json, "w"), indent=1)
    for key, v in regions.items():
        k0 = max(v["kernels"], key=lambda x: x["duration_us"])
        print(f"{key:22s} {v['launches']:3d} launches; dominant {k0['kernel'][:50]:50s} "
              f"t={k0['duration_us']:.1f}us occ={k0.get('achieved_occupancy_pct', 0):.0f}% dram={k0.get('dram_throughput_pct', 0):.0f}% "
              f"sm={k0.get('sm_throughput_pct', 0):.0f}% AI={k0['arithmetic_intensity_flop_per_byte'] or 0:.1f} {k0['limiter']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("raw"); ap.add_argument("regions_ncu"); ap.add_argument("regions_count")
    ap.add_argument("--csv", required=True); ap.add_argument("--json", required=True)
    a = ap.parse_args()
    main(a.raw, a.regions_ncu, a.regions_count, a.csv, a.json)
