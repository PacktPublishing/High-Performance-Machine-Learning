"""Chapter 12: does the retrieval service make the agent's answers nondeterministic? Replay with fixed retrieval.

For a fixed set of questions, a record run calls the retrieval service and stores every search call of every task
(tool, query, k, result). Replay runs then answer the same questions with the same agent (agent.py, temperature 0,
the experiment's configuration) but take every search result from the record instead of the service:

    exact     the replay's call has the same tool, query and k as a recorded call of the same question
    ordinal   otherwise, the recorded result of the same tool at the same position in the task (n-th search_pages)
    last      otherwise, the last recorded result of that tool for the question
    empty     the question recorded no call of that tool: an empty list

Runs (each question once per run, in one fixed shuffled order):
    record      Poisson arrivals at --rate (0.5 tasks/s, the chapter's low load), retrieval service, calls stored
    unfixed     the same, a second time, service called (the session's own run-to-run baseline)
    replay_a/b  Poisson arrivals at --rate, retrieval from the record
    seq_a/b     one task at a time (no batching across tasks), retrieval from the record
    service     every recorded search call sent to the service again, results compared (service determinism)

Agreement = share of questions whose answer strings are identical in two runs (the chapter's measure for repeated runs),
with Wilson 95% intervals. Run from chapter12/ with VLM_URL and RETRIEVAL_URL set:

    python replay_fixed_retrieval.py --exp E7 --questions 100 --out results/fixed_retrieval_replay_2026-11-29

With --record-from, the replays reuse an earlier run's record and questions (no record run, no service calls) and log
every model call (content and tool calls) per task, for the batch-invariance study:

    python replay_fixed_retrieval.py --exp E7 --record-from results/fixed_retrieval_replay_2026-11-29 \
        --plan bi_a:0.5,bi_b:0.5,biseq_a:0,biseq_b:0 --session batch_invariant --out results/batch_invariance_replay_2026-11-29
"""
import argparse
import collections
import json
import math
import os
import random
import threading
import time

from agent import Agent
from retrieval_client import RemoteRetrieval, load_pages
from serve_vlm import resolve


class NoTrace:
    def span(self, *a, **k):
        return None


class Recording:
    """Per-task wrapper around the service that stores each search call."""

    def __init__(self, svc, log):
        self.svc, self.log = svc, log

    def _do(self, tool, q, k):
        r = getattr(self.svc, tool)(q, k)
        self.log.append({"tool": tool, "query": q, "k": k, "result": r})
        return r

    def search_text(self, q, k=5):
        return self._do("search_text", q, k)

    def search_pages(self, q, k=5):
        return self._do("search_pages", q, k)

    def search_hybrid(self, q, k=5):
        return self._do("search_hybrid", q, k)


class Fixed:
    """Per-task retrieval from the record of the same question; no service calls."""

    def __init__(self, rec, stats, log):
        self.rec, self.stats, self.log, self.n = rec, stats, log, collections.Counter()

    def _do(self, tool, q, k):
        i = self.n[tool]; self.n[tool] += 1
        same = [c for c in self.rec if c["tool"] == tool]
        hit = next((c for c in same if c["query"] == q and c["k"] == k), None)
        kind = "exact" if hit else "ordinal" if i < len(same) else "last" if same else "empty"
        r = hit["result"] if hit else same[i]["result"] if i < len(same) else same[-1]["result"] if same else []
        self.stats[kind] += 1
        self.log.append({"tool": tool, "query": q, "k": k, "source": kind})
        return r

    def search_text(self, q, k=5):
        return self._do("search_text", q, k)

    def search_pages(self, q, k=5):
        return self._do("search_pages", q, k)

    def search_hybrid(self, q, k=5):
        return self._do("search_hybrid", q, k)


class CallLog:
    """OpenAI client wrapper for Agent(client=...): stores the output of every model call of a task."""

    def __init__(self, base_url, log):
        from openai import OpenAI
        inner, self.log = OpenAI(base_url=base_url, api_key="none", timeout=300), log

        class _Completions:
            def create(_, **kw):
                r = inner.chat.completions.create(**kw)
                m = r.choices[0].message
                log.append({"content": m.content, "finish_reason": r.choices[0].finish_reason,
                            "completion_tokens": r.usage.completion_tokens,
                            "tool_calls": [[c.function.name, c.function.arguments] for c in (m.tool_calls or [])]})
                return r

        self.chat = type("Chat", (), {"completions": _Completions()})()


def wilson(k, n, z=1.959964):
    if not n:
        return None
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def run(label, cfg, qs, pages, url, retrieval_for, rate, seed, transcripts=False):
    """Each question once, in qs order; Poisson arrivals at `rate` (rate 0 = one task at a time)."""
    rows, lock, threads = [], threading.Lock(), []
    rng = random.Random(seed)

    def one(q, t_arr):
        log, calls = [], []
        ag = Agent(cfg, retrieval_for(q, log), pages, NoTrace(), url, client=CallLog(url, calls) if transcripts else None)
        t = time.time()
        try:
            r = ag.run(q["query"])
            r.update(ok=True)
        except Exception as e:  # noqa: BLE001
            r = {"ok": False, "error": str(e)[:300]}
        r.update(query_id=q["query_id"], arrive=t_arr, start=t, run=label, searches=log)
        if transcripts:
            r["model_calls"] = calls
        with lock:
            rows.append(r)

    t0, t = time.time(), 0.0
    for q in qs:
        if rate > 0:
            t += rng.expovariate(rate)
            time.sleep(max(0.0, t0 + t - time.time()))
            th = threading.Thread(target=one, args=(q, t)); th.start(); threads.append(th)
        else:
            one(q, time.time() - t0)
    for th in threads:
        th.join()
    return rows


def answers(rows):
    return {r["query_id"]: (r.get("answer") or "").strip() for r in rows if r.get("ok")}


def agree(a, b):
    common = sorted(set(a) & set(b))
    k = sum(a[q] == b[q] for q in common)
    return {"questions": len(common), "identical": k, "pct": round(100 * k / len(common), 1) if common else None,
            "wilson95_pct": [round(100 * x, 1) for x in wilson(k, len(common))] if common else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="E7"); ap.add_argument("--questions", type=int, default=100)
    ap.add_argument("--rate", type=float, default=0.5); ap.add_argument("--warmup-tasks", type=int, default=20)
    ap.add_argument("--published", default="results", help="folder with the published <exp>_H100_single_0.5_<rep>.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--record-from", help="folder of an earlier run (<exp>_record_retrieval.json, <exp>_replay_summary.json): "
                    "replay its questions from its record; no record run, no service calls")
    ap.add_argument("--plan", default="replay_a:0.5,replay_b:0.5",
                    help="with --record-from: label:rate,... (rate 0 = one task at a time)")
    ap.add_argument("--session", default="s1", help="with --record-from: name of this server session (summary file name)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = resolve(a.exp, "configs/experiments.yaml")
    allq = {q["query_id"]: q for q in map(json.loads, open("data/queries.jsonl"))}
    if a.record_from:
        return main_from_record(a, cfg, allq)
    # questions answered in at least two of the published low-load repeats, so the published runs give a baseline
    pub = []
    for rep in range(3):
        p = os.path.join(a.published, f"{a.exp}_H100_single_0.5_{rep}.jsonl")
        d = {}
        for r in map(json.loads, open(p)):
            if r.get("ok") and r["query_id"] not in d:
                d[r["query_id"]] = (r.get("answer") or "").strip()
        pub.append(d)
    seen = collections.Counter(q for d in pub for q in d)
    pool = sorted(q for q, n in seen.items() if n >= 2 and q in allq)
    rng = random.Random(0)
    chosen = rng.sample(pool, a.questions)
    qs = [allq[q] for q in chosen]
    warm = [allq[q] for q in rng.sample(sorted(set(allq) - set(chosen)), a.warmup_tasks)]
    pages, svc, url = load_pages("data"), RemoteRetrieval(), os.environ["VLM_URL"] + "/v1"
    record = {}

    def rec_for(q, log):
        record.setdefault(q["query_id"], log)
        return Recording(svc, log)

    stats = collections.Counter()
    fixed_for = lambda q, log: Fixed(record.get(q["query_id"], []), stats, log)  # noqa: E731
    live_for = lambda q, log: Recording(svc, log)                                  # noqa: E731
    res = {"exp": a.exp, "rate_tasks_per_s": a.rate, "questions": a.questions, "question_ids": chosen,
           "selection": "random.Random(0).sample of the questions answered in >= 2 of the published 0.5 tasks/s repeats",
           "runs": {}, "retrieval_sources": {}}
    t = time.time()
    run("warmup", cfg, warm, pages, url, live_for, a.rate, 99)
    res["warmup_s"] = round(time.time() - t, 1)
    plan = [("record", rec_for, a.rate, 1), ("replay_a", fixed_for, a.rate, 1), ("replay_b", fixed_for, a.rate, 1),
            ("seq_a", fixed_for, 0, 1), ("seq_b", fixed_for, 0, 1), ("unfixed", live_for, a.rate, 1)]
    out_rows = {}
    for label, rf, rate, seed in plan:
        stats.clear(); t = time.time()
        rows = run(label, cfg, qs, pages, url, rf, rate, seed)
        out_rows[label] = rows
        with open(os.path.join(a.out, f"{a.exp}_{label}.jsonl"), "w") as f:
            f.writelines(json.dumps({k: v for k, v in r.items() if k != "searches" or label != "record"}) + "\n"
                         for r in rows)
        ok = [r for r in rows if r.get("ok")]
        res["runs"][label] = {"tasks": len(rows), "ok": len(ok), "wall_s": round(time.time() - t, 1),
                              "task_p50_s": sorted(r["task_time_s"] for r in ok)[len(ok) // 2] if ok else None,
                              "searches": sum(len(r["searches"]) for r in rows)}
        if label != "record" and rf is fixed_for:
            res["retrieval_sources"][label] = dict(stats)
        print(label, json.dumps(res["runs"][label]), dict(stats) if rf is fixed_for else "", flush=True)
        json.dump(res, open(os.path.join(a.out, f"{a.exp}_replay_summary.json"), "w"), indent=1)
    json.dump(record, open(os.path.join(a.out, f"{a.exp}_record_retrieval.json"), "w"))
    # service determinism: send every recorded call again
    same = diff = 0
    for qid, calls in record.items():
        for c in calls:
            r = getattr(svc, c["tool"])(c["query"], c["k"])
            if json.dumps(r, sort_keys=True) == json.dumps(c["result"], sort_keys=True):
                same += 1
            else:
                ids = lambda x: [h.get("page_id", h.get("id")) if isinstance(h, dict) else h for h in x]  # noqa: E731
                diff += 1
                c.setdefault("_ids_differ", ids(r) != ids(c["result"]))
    res["service_requery"] = {"calls": same + diff, "identical_results": same, "different_results": diff,
                              "different_ranking": sum(c.get("_ids_differ", False) for cs in record.values() for c in cs)}
    A = {k: answers(v) for k, v in out_rows.items()}
    pair = lambda x, y: agree(A[x], A[y])  # noqa: E731
    res["agreement"] = {
        "replay_a_vs_replay_b": pair("replay_a", "replay_b"),
        "seq_a_vs_seq_b": pair("seq_a", "seq_b"),
        "replay_a_vs_seq_a": pair("replay_a", "seq_a"),
        "record_vs_unfixed": pair("record", "unfixed"),
        "record_vs_replay_a": pair("record", "replay_a"),
        "record_vs_replay_b": pair("record", "replay_b"),
        "published_repeats_pairwise": [agree(pub[i], pub[j]) for i, j in ((0, 1), (0, 2), (1, 2))],
        "published_repeats_pairwise_these_questions": [agree({q: pub[i][q] for q in chosen if q in pub[i]},
                                                             {q: pub[j][q] for q in chosen if q in pub[j]})
                                                       for i, j in ((0, 1), (0, 2), (1, 2))],
        "record_vs_published": [agree(A["record"], p) for p in pub],
        "replay_a_vs_published": [agree(A["replay_a"], p) for p in pub]}
    json.dump(res, open(os.path.join(a.out, f"{a.exp}_replay_summary.json"), "w"), indent=1)
    print(json.dumps(res["agreement"], indent=1), json.dumps(res["service_requery"]), flush=True)


def main_from_record(a, cfg, allq):
    """Replays of an earlier record (same questions, same recorded search results) with every model call logged.
    Used for the batch-invariance study: one call per server session (default mode, VLLM_BATCH_INVARIANT=1)."""
    record = json.load(open(os.path.join(a.record_from, f"{a.exp}_record_retrieval.json")))
    prev = json.load(open(os.path.join(a.record_from, f"{a.exp}_replay_summary.json")))
    chosen = prev["question_ids"]
    qs = [allq[q] for q in chosen]
    warm = [allq[q] for q in random.Random(1).sample(sorted(set(allq) - set(chosen)), a.warmup_tasks)]
    pages, url = load_pages("data"), os.environ["VLM_URL"] + "/v1"
    stats = collections.Counter()
    fixed_for = lambda q, log: Fixed(record.get(q["query_id"], []), stats, log)  # noqa: E731
    res = {"exp": a.exp, "session": a.session, "questions": len(chosen), "question_ids": chosen,
           "record_from": os.path.basename(os.path.normpath(a.record_from)), "plan": a.plan,
           "server_env_batch_invariant": os.environ.get("G4_BATCH_INVARIANT"), "runs": {}, "retrieval_sources": {}}
    t = time.time()
    run("warmup", cfg, warm, pages, url, fixed_for, 0.5, 99)                    # warm-up questions: empty results
    res["warmup_s"] = round(time.time() - t, 1)
    labels = []
    for item in a.plan.split(","):
        label, rate = item.split(":"); rate = float(rate); labels.append(label)
        stats.clear(); t = time.time()
        rows = run(label, cfg, qs, pages, url, fixed_for, rate, 1, transcripts=True)
        with open(os.path.join(a.out, f"{a.exp}_{label}.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        ok = [r for r in rows if r.get("ok")]
        res["runs"][label] = {"rate_tasks_per_s": rate, "tasks": len(rows), "ok": len(ok), "wall_s": round(time.time() - t, 1),
                              "task_p50_s": sorted(r["task_time_s"] for r in ok)[len(ok) // 2] if ok else None,
                              "searches": sum(len(r["searches"]) for r in rows)}
        res["retrieval_sources"][label] = dict(stats)
        res["agreement"] = {}
        print(label, json.dumps(res["runs"][label]), dict(stats), flush=True)
        json.dump(res, open(os.path.join(a.out, f"{a.exp}_summary_{a.session}.json"), "w"), indent=1)
    A = {lb: answers(map(json.loads, open(os.path.join(a.out, f"{a.exp}_{lb}.jsonl")))) for lb in labels}
    res["agreement"] = {f"{x}_vs_{y}": agree(A[x], A[y]) for i, x in enumerate(labels) for y in labels[i + 1:]}
    json.dump(res, open(os.path.join(a.out, f"{a.exp}_summary_{a.session}.json"), "w"), indent=1)
    print(json.dumps(res["agreement"], indent=1), flush=True)


if __name__ == "__main__":
    main()
