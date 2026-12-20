"""Chapter 10 forgetting table (Table 10.13) with three training seeds and the full GSM8K test set.

For each configuration and seed, paired differences from the base model (percentage points, paired standard error) on:
    HotpotQA exact match (1,000), GSM8K 8-shot CoT on all 1,319 questions, scored per filter (strict-match and
    flexible-extract separately; the seed-0 tables pool the two filters' rows), IFEval prompt-level strict (541),
    ARC-Challenge 0-shot (500); abstention F1 and KL divergence from the base model (collect_results.kl_top20) as values.
Per configuration: mean and standard deviation over seeds of the per-seed differences, and the mean per-seed paired SE.
The forgetting average here is the mean of the GSM8K (flexible), IFEval and ARC-C differences (MMLU was measured for
seed 0 only and is reported separately).

    python forgetting_3seeds.py --seed0-results RESULTS --new-seeds NEW_SEED_RESULTS --out forgetting_3seeds.json

--seed0-results is the results folder of the seed-0 runs (results/); --new-seeds holds one folder per run of the
additional seeds and is searched first. The older option names --published and --group3 are accepted.
"""
import argparse, glob, json, math, os, statistics as st, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CONFIGS = {  # name -> (model, [run per seed], new-seed folders searched before the seed-0 results)
    "Llama-3.1-8B|LoRA r=16": ("llama-3.1-8b", [f"llama-3.1-8b-lora-r16-s{s}-H100" for s in range(3)]),
    "Llama-3.1-8B|LoRA r=16 + 10% general": ("llama-3.1-8b", [f"llama-3.1-8b-lora-r16-mix-s{s}-H100" for s in range(3)]),
    "Llama-3.1-8B|QLoRA r=16": ("llama-3.1-8b", [f"llama-3.1-8b-qlora-r16-s{s}-H100" for s in range(3)]),
    "Llama-3.1-8B|Full FT (2 GPUs)": ("llama-3.1-8b", [f"llama-3.1-8b-full-s{s}-H100x2-g3" for s in range(3)]),
    "Gemma-2B|LoRA r=16": ("gemma-2b", [f"gemma-2b-lora-r16-s{s}-H100" for s in range(3)]),
    "Gemma-2B|QLoRA r=16": ("gemma-2b", [f"gemma-2b-qlora-r16-s{s}-H100" for s in range(3)]),
    "Gemma-2B|Full FT": ("gemma-2b", [f"gemma-2b-full-r16-s{s}-H100" for s in range(3)]),
}
LM_KEY = {"ifeval": "prompt_level_strict_acc", "arc_challenge": "acc", "mmlu": "acc"}


def jl(p):
    return json.load(open(p)) if p and os.path.exists(p) else None


def paired(a, b):
    d = [float(x) - float(y) for x, y in zip(a, b)]
    n = len(d); m = sum(d) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / max(n - 1, 1))
    return [100 * m, 100 * sd / math.sqrt(n)]


def find(roots, rel_glob):
    for r in roots:
        fs = sorted(glob.glob(os.path.join(r, rel_glob), recursive=True))
        if fs:
            return fs
    return []


def variants(tag):
    base = tag[:-len("-merged")] if tag.endswith("-merged") else tag
    return [tag, base, base + "-merged"]


def lm_items(roots, tag, task, gsm_filter=None):
    fs = []
    for t in variants(tag):
        fs = find(roots, f"lmeval/{t}/{task}/**/samples_*.jsonl")
        if fs:
            break
    if not fs:
        return None, None
    stamp = sorted(f.rsplit("_", 1)[-1] for f in fs)[-1]
    rows = [dict(json.loads(l), _f=os.path.basename(f).rsplit("_", 1)[0]) for f in fs if f.endswith(stamp) for l in open(f)]
    if task == "gsm8k_cot":
        rows = [r for r in rows if r.get("filter") == gsm_filter]
        key = "exact_match"
    else:
        key = LM_KEY[task]
    rows.sort(key=lambda r: (r["_f"], r["doc_id"]))
    return [float(r[key]) for r in rows], fs[0]


def eval_file(roots, tag, task):
    for t in variants(tag):
        fs = find(roots, f"eval/{t}-{task}.json")
        if fs:
            return jl(fs[0])
    return None


def kl_top20(r, b):
    if not (r and b):
        return None
    tot, n = 0.0, 0
    for pr, pb in zip(r["prompt_logprobs"], b["prompt_logprobs"]):
        for dr, db in zip(pr, pb):
            if not db or not dr:
                continue
            floor = min(dr.values())
            for tok, lb in db.items():
                tot += math.exp(lb) * (lb - dr.get(tok, floor))
            n += 1
    return tot / max(n, 1)


def main(published, group3, out):
    g3 = sorted(glob.glob(os.path.join(group3, "*")))
    roots_new, roots_pub = g3, [published]
    res = {"configs": {}, "bases": {}, "sources": {}}
    base = {}
    for model in ("llama-3.1-8b", "gemma-2b"):
        tag = f"{model}-base"
        b = {}
        for flt in ("strict-match", "flexible-extract"):
            b[f"gsm8k_{flt}"], src = lm_items(roots_new, tag, "gsm8k_cot", flt)
        for t in ("ifeval", "arc_challenge", "mmlu"):
            b[t], _ = lm_items(roots_pub, tag, t)
        b["hotpot"] = (eval_file(roots_pub, tag, "hotpot") or {}).get("em")
        b["abstain_f1"] = (eval_file(roots_pub, tag, "abstain") or {}).get("f1")
        b["kl_file"] = eval_file(roots_pub, tag, "kl")
        base[model] = b
        res["bases"][model] = {"gsm8k_strict": 100 * st.mean(b["gsm8k_strict-match"]), "gsm8k_flexible": 100 * st.mean(b["gsm8k_flexible-extract"]),
                               "gsm8k_items": len(b["gsm8k_flexible-extract"]), "ifeval": 100 * st.mean(b["ifeval"]), "arc_c": 100 * st.mean(b["arc_challenge"]),
                               "hotpot_em": 100 * st.mean(b["hotpot"]), "abstain_f1": b["abstain_f1"]}
    for name, (model, runs) in CONFIGS.items():
        b, seeds = base[model], []
        for s, tag in enumerate(runs):
            roots = roots_new + roots_pub
            row = {"seed": s, "run": tag}
            for flt, k in (("strict-match", "gsm8k_strict"), ("flexible-extract", "gsm8k_flexible")):
                v, src = lm_items(roots_new, tag, "gsm8k_cot", flt)
                if v and len(v) == len(b[f"gsm8k_{flt}"]):
                    row[k] = paired(v, b[f"gsm8k_{flt}"]); row[k + "_abs"] = 100 * st.mean(v); row["gsm8k_items"] = len(v)
            for t, k in (("ifeval", "ifeval"), ("arc_challenge", "arc_c"), ("mmlu", "mmlu")):
                v, src = lm_items(roots, tag, t)
                if v and b[t] and len(v) == len(b[t]):
                    row[k] = paired(v, b[t]); row[k + "_abs"] = 100 * st.mean(v)
            h = eval_file(roots, tag, "hotpot")
            if h and b["hotpot"]:
                row["hotpot_em"] = paired(h["em"], b["hotpot"])
            a = eval_file(roots, tag, "abstain")
            if a and b["abstain_f1"] is not None:
                row["abstain_f1_diff"] = a["f1"] - b["abstain_f1"]
            k = eval_file(roots, tag, "kl")
            row["kl"] = kl_top20(k, b["kl_file"])
            parts = [row[x] for x in ("gsm8k_flexible", "ifeval", "arc_c") if x in row]
            if len(parts) == 3:
                row["forget_avg_3"] = [sum(p[0] for p in parts) / 3, math.sqrt(sum(p[1] ** 2 for p in parts)) / 3]
            seeds.append(row)
        agg = {}
        for k in ("hotpot_em", "gsm8k_strict", "gsm8k_flexible", "ifeval", "arc_c", "forget_avg_3", "mmlu"):
            xs = [r[k] for r in seeds if k in r]
            if xs:
                agg[k] = {"mean": st.mean(x[0] for x in xs), "sd_over_seeds": st.stdev([x[0] for x in xs]) if len(xs) > 1 else None,
                          "mean_paired_se": st.mean(x[1] for x in xs), "seeds": len(xs), "per_seed": [round(x[0], 2) for x in xs]}
        for k in ("abstain_f1_diff", "kl"):
            xs = [r[k] for r in seeds if r.get(k) is not None]
            if xs:
                agg[k] = {"mean": st.mean(xs), "sd_over_seeds": st.stdev(xs) if len(xs) > 1 else None, "seeds": len(xs), "per_seed": [round(x, 3) for x in xs]}
        res["configs"][name] = {"model": model, "seeds": seeds, "summary": agg}
    json.dump(res, open(out, "w"), indent=1)
    for name, c in res["configs"].items():
        s = c["summary"]
        print(name, {k: (round(v["mean"], 2), v["sd_over_seeds"] and round(v["sd_over_seeds"], 2), v["seeds"]) for k, v in s.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed0-results", "--published", dest="published", required=True)
    ap.add_argument("--new-seeds", "--group3", dest="group3", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    main(a.published, a.group3, a.out)
