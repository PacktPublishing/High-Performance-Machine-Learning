"""Accuracy on unique questions (review follow-up, 2026-11-28): every one of the 842 questions exactly once, at low load.

The load runs of loadgen_agent.py draw tasks at random with replacement, so their pooled accuracy repeats questions
and mixes load levels. This runner sends each question once, `--concurrency` tasks at a time with no rate limit, through
the same agent (or single_pass for mode single_pass) and writes one row per question in query order, in the same row
format as loadgen_agent.py, so evaluate.py scores it unchanged.

    VLM_URL=... RETRIEVAL_URL=... python unique_eval.py --exp E0s --concurrency 4 --out results/unique_question_accuracy/E0s_unique.jsonl
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

from agent import Agent, Tracer, single_pass
from retrieval_client import RemoteRetrieval, load_pages
from serve_vlm import resolve

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="first N questions only (smoke test)")
    a = ap.parse_args()
    cfg = resolve(a.exp, "configs/experiments.yaml")
    qs = [json.loads(l) for l in open("data/queries.jsonl")][:a.limit]
    retrieval, pages = RemoteRetrieval(), load_pages("data")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    tracer = Tracer(a.out[:-len(".jsonl")] + "_trace.jsonl")
    url = os.environ["VLM_URL"] + "/v1"

    def one(q):
        ag = Agent(cfg, retrieval, pages, tracer, url)
        t = time.time()
        try:
            r = single_pass(ag, q["query"]) if cfg.get("mode") == "single_pass" else ag.run(q["query"])
            r.update(query_id=q["query_id"], ok=True)
        except Exception as e:                          # a failed task counts as wrong
            r = {"query_id": q["query_id"], "ok": False, "error": str(e)[:500], "task_time_s": time.time() - t}
        return r

    t0 = time.time()
    with ThreadPoolExecutor(a.concurrency) as ex:
        rows = list(ex.map(one, qs))                    # map keeps the query order
    with open(a.out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    ok = sum(r["ok"] for r in rows)
    print(json.dumps({"exp": a.exp, "questions": len(rows), "ok": ok, "failed": len(rows) - ok,
                      "wall_s": round(time.time() - t0, 1), "concurrency": a.concurrency}), flush=True)
