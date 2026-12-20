"""Chapter 12: where two replays of the same question first differ (batch-invariance study).

Reads <exp>_<label>.jsonl files written by replay_fixed_retrieval.py --record-from (rows with "model_calls") and, for
each pair of runs and each question whose answers differ, finds the first model call whose output differs and the first
differing token of that output (the model's tokenizer). Call kinds:

    first_call     the first model call of the task differs
    tool_call      a later call that, in either run, requests a tool (tool name or arguments differ)
    final_answer   a later call that ends the task in both runs (answer tool or plain text)

Also reports, per run, the share of search calls answered from the record by position or by the last result (the
model wrote a query that is not in the record) and the share of tasks with at least one such call.

    python replay_divergence.py --dir results/batch_invariance_replay_2026-11-29 --exp E7 \
        --pairs default_a:default_b,bi_a:bi_b,biseq_a:biseq_b --model Qwen/Qwen3-VL-8B-Instruct-FP8
"""
import argparse
import collections
import json
import math
import os


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def text(call):
    """One string per model call: the content, then each tool call as name(arguments)."""
    return (call.get("content") or "") + "".join(f"\n<{n}>{a}" for n, a in call.get("tool_calls", []))


def kind(i, ca, cb):
    if i == 0:
        return "first_call"
    ends = lambda c: not c.get("tool_calls") or any(n == "answer" for n, _ in c["tool_calls"])  # noqa: E731
    return "final_answer" if (ca and ends(ca)) and (cb and ends(cb)) else "tool_call"


def first_token_diff(tok, sa, sb):
    ta, tb = tok.encode(sa, add_special_tokens=False), tok.encode(sb, add_special_tokens=False)
    j = next((k for k in range(min(len(ta), len(tb))) if ta[k] != tb[k]), min(len(ta), len(tb)))
    show = lambda t: tok.decode(t[j:j + 1]) if j < len(t) else "<end>"  # noqa: E731
    return {"token_index": j, "a": show(ta), "b": show(tb), "context": tok.decode(ta[max(0, j - 8):j]),
            "tokens_a": len(ta), "tokens_b": len(tb)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--exp", default="E7")
    ap.add_argument("--pairs", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--revision"); ap.add_argument("--out")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    load = lambda lb: {r["query_id"]: r for r in map(json.loads, open(os.path.join(a.dir, f"{a.exp}_{lb}.jsonl")))}  # noqa: E731
    res = {"pairs": {}, "reused_search": {}}
    runs = {}
    for pr in a.pairs.split(","):
        x, y = pr.split(":")
        for lb in (x, y):
            if lb not in runs:
                runs[lb] = load(lb)
                rows = list(runs[lb].values())
                src = collections.Counter(s["source"] for r in rows for s in r["searches"])
                n = sum(src.values())
                res["reused_search"][lb] = {"searches": n, "sources": dict(src),
                                            "not_exact_pct": round(100 * (n - src["exact"]) / n, 1) if n else None,
                                            "tasks_with_not_exact_pct": round(100 * sum(
                                                any(s["source"] != "exact" for s in r["searches"]) for r in rows) / len(rows), 1)}
        A, B = runs[x], runs[y]
        common = sorted(q for q in set(A) & set(B) if A[q].get("ok") and B[q].get("ok"))
        same = [q for q in common if (A[q]["answer"] or "").strip() == (B[q]["answer"] or "").strip()]
        kinds, details = collections.Counter(), []
        for q in common:
            if q in same:
                continue
            ca, cb = A[q]["model_calls"], B[q]["model_calls"]
            i = next((k for k in range(min(len(ca), len(cb))) if text(ca[k]) != text(cb[k])), min(len(ca), len(cb)))
            a_, b_ = (ca[i] if i < len(ca) else None), (cb[i] if i < len(cb) else None)
            k = kind(i, a_, b_)
            kinds[k] += 1
            details.append({"query_id": q, "call_index": i, "kind": k, "calls_a": len(ca), "calls_b": len(cb),
                            "searches_same": [s["query"] for s in A[q]["searches"]] == [s["query"] for s in B[q]["searches"]],
                            **first_token_diff(tok, text(a_) if a_ else "", text(b_) if b_ else "")})
        n = len(common)
        res["pairs"][f"{x}_vs_{y}"] = {"questions": n, "identical": len(same), "pct": round(100 * len(same) / n, 1),
                                       "wilson95_pct": wilson(len(same), n), "first_divergence": dict(kinds),
                                       "first_token_index_median": sorted(d["token_index"] for d in details)[len(details) // 2]
                                       if details else None, "differing": details}
        print(pr, json.dumps({k: v for k, v in res["pairs"][f"{x}_vs_{y}"].items() if k != "differing"}), flush=True)
    json.dump(res, open(a.out or os.path.join(a.dir, f"{a.exp}_divergence.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
