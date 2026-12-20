"""Chapter 8: speculative decoding with a draft model, against the chapter's expected-tokens formula.

Target Llama-3.1-8B-Instruct (BF16), draft Llama-3.2-1B-Instruct (BF16, same tokenizer), vLLM with
--speculative-config '{"method": "draft_model", "model": ..., "num_speculative_tokens": gamma}', the Chapter 8 512-token
RAG prompts, at most 128 output tokens with the end-of-sequence token honoured, temperature 0, prefix caching off,
--max-model-len 2048 (the Chapter 8 load-study settings). One fresh server per configuration (no speculation, gamma =
1, 2, 4, 8), each with a 60 s warm-up at 1 request/s on prompts the measurements do not use, then:

    batch 1     --batch1-num requests sent one after another (one request in the server at a time)
    load        Poisson arrivals at --rate requests/s for --load-s seconds (loadgen.py)

From vLLM's counters over each measurement (differences of /metrics before and after):
    per-token acceptance     accepted draft tokens / drafted tokens
    tokens per target pass   1 + accepted / drafts            (each verification pass also emits one target token)
    alpha_k                  accepted at position k / accepted at position k-1 (position 0: / drafts): the
                             probability that proposal k is accepted given that proposals 0..k-1 were
and the chapter's E = (1 - a^(g+1)) / (1 - a) evaluated with a = per-token acceptance and with a = alpha_0.

    python draft_speculation.py --prompts prompts_single.jsonl --out draft_speculation.json --raw raw/
"""
import argparse
import json
import os
import statistics
import time

from vllm_probe import Server, gpu_state, metric, per_pos

TARGET = ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659")
DRAFT = ("meta-llama/Llama-3.2-1B-Instruct", "9213176726f574b556790deb65791e0c5aa438b6")
BASE_ARGS = ["--revision", TARGET[1], "--dtype", "bfloat16", "--max-model-len", "2048", "--no-enable-prefix-caching"]


def expected_tokens(a, g):
    return g + 1 if a >= 1 else (1 - a ** (g + 1)) / (1 - a)


def spec_delta(m0, m1):
    d = lambda n: metric(m1, n) - metric(m0, n)  # noqa: E731
    drafts, drafted, acc = d("vllm:spec_decode_num_drafts_total"), d("vllm:spec_decode_num_draft_tokens_total"), \
        d("vllm:spec_decode_num_accepted_tokens_total")
    p0, p1 = per_pos(m0), per_pos(m1)
    pos = [b - (p0[i] if i < len(p0) else 0) for i, b in enumerate(p1)]
    if not drafts:
        return {"drafts": 0}
    alpha, prev = [], drafts
    for x in pos:
        alpha.append(round(x / prev, 4) if prev else None); prev = x
    g = len(pos)
    a_tok = acc / drafted
    return {"drafts": drafts, "drafted_tokens": drafted, "accepted_tokens": acc, "accepted_per_position": pos,
            "per_token_acceptance": round(a_tok, 4), "tokens_per_pass": round(1 + acc / drafts, 3),
            "alpha_conditional": alpha,
            "formula_tokens_per_pass_with_per_token_rate": round(expected_tokens(a_tok, g), 3),
            "formula_tokens_per_pass_with_alpha0": round(expected_tokens(alpha[0], g), 3) if alpha and alpha[0] else None}


def summarize_batch1(rs):
    ok = [r for r in rs if "error" not in r and r.get("completed")]
    tp = [r["tpot_ms"]["p50"] for r in ok if r["tpot_ms"]["p50"] is not None]
    return {"requests": len(rs), "completed": len(ok), "tpot_ms_median": statistics.median(tp) if tp else None,
            "tpot_ms_min_max": [min(tp), max(tp)] if tp else None,
            "ttft_ms_median": statistics.median(r["ttft_ms"]["p50"] for r in ok) if ok else None,
            "e2e_ms_median": statistics.median(r["e2e_ms"]["p50"] for r in ok) if ok else None,
            "out_tokens_mean": statistics.fmean(r["out_tokens_mean"] for r in ok) if ok else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True); ap.add_argument("--out", required=True); ap.add_argument("--raw", required=True)
    ap.add_argument("--gammas", default="0,1,2,4,8", help="0 = no speculation")
    ap.add_argument("--batch1-num", type=int, default=30); ap.add_argument("--rate", type=float, default=16)
    ap.add_argument("--load-s", type=float, default=60); ap.add_argument("--deadline", type=float, default=0)
    ap.add_argument("--extra-vllm-args", default="", help="space-separated flags added to every server, e.g. --max-num-seqs 512 "
                    "(vLLM 0.33.0 at gamma 8: the kernel warm-up runs 8192 // (gamma + 2) requests and its draft step, "
                    "(gamma + 3) tokens each, exceeds the 8,192-token compile range unless max-num-seqs is lower)")
    a = ap.parse_args()
    os.makedirs(a.raw, exist_ok=True)
    res = {"target": {"model": TARGET[0], "revision": TARGET[1]}, "draft": {"model": DRAFT[0], "revision": DRAFT[1]},
           "settings": {"max_tokens": 128, "honor_eos": True, "temperature": 0, "prompts": os.path.basename(a.prompts),
                        "batch1_requests": a.batch1_num, "load_rate_req_s": a.rate, "load_s": a.load_s, "vllm_args": BASE_ARGS + a.extra_vllm_args.split()},
           "configs": {}}
    for g in map(int, a.gammas.split(",")):
        name = "no_spec" if g == 0 else f"draft_g{g}"
        if a.deadline and time.time() > a.deadline:
            res["configs"][name] = {"skipped": "deadline"}; continue
        args = list(BASE_ARGS) + a.extra_vllm_args.split()
        if g:
            args += ["--speculative-config", json.dumps({"method": "draft_model", "model": DRAFT[0], "revision": DRAFT[1],
                                                         "num_speculative_tokens": g})]
        c = {"gamma": g, "gpu_start": gpu_state()}
        try:
            with Server(TARGET[0], args, os.path.join(a.raw, f"server_{name}.log")) as s:
                c["startup_s"], c["startup"] = s.startup_s, s.startup_lines()
                c["warmup"] = {k: v for k, v in s.load(a.prompts, 1, 60, offset=900, seed=900, honor_eos=True).items()
                               if k in ("completed", "slo_attainment", "tpot_ms")}
                m0 = s.metrics()
                b1 = [s.load(a.prompts, 1, 1, offset=200 + i, seed=i, honor_eos=True) for i in range(a.batch1_num)]
                m1 = s.metrics()
                c["batch1"] = {**summarize_batch1(b1), "spec": spec_delta(m0, m1)}
                json.dump(b1, open(os.path.join(a.raw, f"batch1_{name}.json"), "w"), indent=1)
                m0 = s.metrics()
                ld = s.load(a.prompts, a.rate, int(a.rate * a.load_s), offset=300, seed=0, honor_eos=True)
                m1 = s.metrics()
                c["load"] = {**{k: ld.get(k) for k in ("rate", "completed", "failed", "duration_s", "request_throughput",
                                                       "output_token_throughput", "out_tokens_mean", "slo_attainment",
                                                       "ttft_ms", "tpot_ms", "e2e_ms", "sent_rate", "send_lag_ms", "error")},
                             "mean_in_flight_little": (ld["request_throughput"] * ld["e2e_ms"]["mean"] / 1e3)
                             if "error" not in ld else None, "spec": spec_delta(m0, m1)}
        except Exception as e:  # noqa: BLE001
            c["error"] = f"{type(e).__name__}: {e}"[-4000:]
        c["gpu_end"] = gpu_state()
        res["configs"][name] = c
        json.dump(res, open(a.out, "w"), indent=1)
        b, l = c.get("batch1", {}), c.get("load", {})
        print(name, "batch1 TPOT", b.get("tpot_ms_median"), "tok/pass", b.get("spec", {}).get("tokens_per_pass"),
              "| load TPOT p50", (l.get("tpot_ms") or {}).get("p50"), "tok/pass", l.get("spec", {}).get("tokens_per_pass"),
              c.get("error", "")[:300], flush=True)
    base = res["configs"].get("no_spec", {})
    for name, c in res["configs"].items():
        try:
            c["batch1_tpot_speedup"] = round(base["batch1"]["tpot_ms_median"] / c["batch1"]["tpot_ms_median"], 3)
            c["load_tpot_p50_speedup"] = round(base["load"]["tpot_ms"]["p50"] / c["load"]["tpot_ms"]["p50"], 3)
        except Exception:  # noqa: BLE001
            pass
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
