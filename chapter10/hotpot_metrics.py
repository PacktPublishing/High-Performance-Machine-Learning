"""Chapter 10: exact match, token F1 and answer containment for the HotpotQA rows of the quality table, from the saved
predictions (results/eval/<run>-hotpot.json, 1,000 items in eval.jsonl order). No generation.

    exact match    eval_quality.em: normalized prediction == normalized gold (lowercase, no punctuation, no articles)
    token F1       eval_quality.f1: SQuAD bag-of-tokens F1 on the normalized strings
    containment    the normalized gold answer occurs in the normalized prediction as a whole-word sequence

Differences from the base model are paired over the same items, in percentage points with standard errors, as
collect_results.py computes them for exact match.

    python hotpot_metrics.py --eval-dir results/eval --data DATA/eval.jsonl --out results/hotpot_answer_metrics_2026-11-29.json
"""
import argparse, json, math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_quality import em, f1, norm, paired  # noqa: E402

ROWS = [("Llama-3.1-8B", "base", "llama-3.1-8b-base"),
        ("Llama-3.1-8B", "LoRA r=16", "llama-3.1-8b-lora-r16-s0-H100"),
        ("Llama-3.1-8B", "LoRA r=16 + 10% general", "llama-3.1-8b-lora-r16-mix-s0-H100"),
        ("Llama-3.1-8B", "QLoRA r=16", "llama-3.1-8b-qlora-r16-s0-H100"),
        ("Llama-3.1-8B", "Full FT (2 H100, merged; the 65.6% run of the text)", "llama-3.1-8b-full-s0-H100x2-p2eval-merged"),
        ("Gemma-2B", "base", "gemma-2b-base"),
        ("Gemma-2B", "LoRA r=16", "gemma-2b-lora-r16-s0-H100"),
        ("Gemma-2B", "QLoRA r=16", "gemma-2b-qlora-r16-s0-H100"),
        ("Gemma-2B", "Full FT", "gemma-2b-full-r16-s0-H100")]


def contains(pred, gold):
    g = norm(gold)
    return float(bool(g) and f" {g} " in f" {norm(pred)} ")


def score(run, eval_dir, gold, extra_runs=()):
    d = json.load(open(os.path.join(eval_dir, f"{run}-hotpot.json")))
    preds = d["preds"]
    g = gold[:len(preds)]
    e = [em(p, x) for p, x in zip(preds, g)]
    assert e == [float(x) for x in d["em"]], f"{run}: recomputed exact match differs from the saved per-item values"
    return {"em": e, "f1": [f1(p, x) for p, x in zip(preds, g)], "contain": [contains(p, x) for p, x in zip(preds, g)],
            "pred_words_mean": sum(len(norm(p).split()) for p in preds) / len(preds)}


def main(eval_dir, data, out, rows=ROWS):
    gold = [json.loads(l)["answer"] for l in open(data)]
    res, cache = {"rows": [], "n_items": None, "metrics": {
        "exact_match": "eval_quality.em", "token_f1": "eval_quality.f1",
        "containment": "normalized gold is a whole-word substring of the normalized prediction"}}, {}
    for model, variant, run in rows:
        try:
            cache[run] = score(run, eval_dir, gold)
        except FileNotFoundError:
            res["rows"].append({"model": model, "variant": variant, "run": run, "missing": True}); continue
        s = cache[run]; base = cache.get(f"{'llama-3.1-8b' if model.startswith('Llama') else 'gemma-2b'}-base")
        row = {"model": model, "variant": variant, "run": run, "items": len(s["em"]),
               **{k: round(100 * sum(s[k]) / len(s[k]), 2) for k in ("em", "f1", "contain")},
               "pred_words_mean": round(s["pred_words_mean"], 2)}
        if base and variant != "base":
            row["vs_base_pp"] = {k: [round(x, 2) for x in paired(s[k], base[k])] for k in ("em", "f1", "contain")}
        res["rows"].append(row); res["n_items"] = len(s["em"])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    for r in res["rows"]:
        print(r.get("model"), r.get("variant"), {k: r.get(k) for k in ("em", "f1", "contain", "pred_words_mean")}, r.get("vs_base_pp"))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    main(a.eval_dir, a.data, a.out)
