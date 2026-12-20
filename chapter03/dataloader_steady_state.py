"""Chapter 3, Table 3.7 at steady state: does the 8-worker loss come from starting the workers?

Same workload as case_study/experiments_extra.py exp_dataloader (Table 3.7): BGE-M3 in FP16 encodes 1,024 WikiText-2
chunks of 500 tokens (padded to 512) in batches of 32, fed by a DataLoader that tokenizes raw text in __getitem__, with
the same six (num_workers, pin_memory, prefetch_factor) settings. Three timings per setting:

    full        as Table 3.7: from iter(dl) to the last batch (includes starting the worker processes)
    steady      the same pass, timed from the end of the first batch to the last batch (31 batches)
    persistent  persistent_workers=True, three epochs over the same DataLoader; each epoch timed from iter(dl)

Each setting runs --repeats times in one process (settings interleaved per repeat); medians are reported.

    python dataloader_steady_state.py --repeats 5 --out dataloader_steady_state.json     (run with case_study/ on sys.path)
"""
import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "case_study"))
import experiment_config as cfg  # noqa: E402

SETTINGS = [(0, False, None), (2, True, 2), (4, False, 2), (4, True, 2), (8, True, 2), (8, True, 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from sentence_transformers import SentenceTransformer
    from torch.utils.data import DataLoader, Dataset
    from experiments_extra import _chunks

    m = SentenceTransformer(cfg.MODELS["embedder"], device="cuda", model_kwargs={"torch_dtype": torch.float16})
    tok = m.tokenizer
    texts = _chunks(tok, 1024)
    enc = m[0].auto_model

    class Texts(Dataset):
        def __len__(self):
            return len(texts)

        def __getitem__(self, i):
            t = tok(texts[i], padding="max_length", truncation=True, max_length=cfg.EMBED_CHUNK_TOKENS,
                    return_tensors="pt")
            return {k: v[0] for k, v in t.items()}

    def epoch(dl, pin):
        """One pass; returns (seconds from iter(dl), seconds after the first batch, data-wait seconds)."""
        wait, t_first = 0.0, None
        t0 = time.perf_counter()
        it = iter(dl)
        while True:
            tw = time.perf_counter()
            try:
                b = next(it)
            except StopIteration:
                break
            wait += time.perf_counter() - tw
            b = {k: v.cuda(non_blocking=pin) for k, v in b.items()}
            enc(**b); torch.cuda.synchronize()
            if t_first is None:
                t_first = time.perf_counter()
        t1 = time.perf_counter()
        return t1 - t0, t1 - t_first, wait

    def loader(workers, pin, prefetch, persistent):
        kw = dict(batch_size=32, num_workers=workers, pin_memory=pin)
        if workers:
            kw.update(prefetch_factor=prefetch, persistent_workers=persistent)
        return DataLoader(Texts(), **kw)

    n, nb = len(texts), len(texts) // 32
    raw = {str(s): {"full": [], "steady": [], "wait_pct": [], "persistent_epochs": []} for s in SETTINGS}
    with torch.inference_mode():
        epoch(loader(0, False, None, False), False)                          # warm-up: CUDA, cuBLAS, allocator
        for r in range(a.repeats):
            for s in SETTINGS:
                w, pin, pf = s
                full, steady, wait = epoch(loader(w, pin, pf, False), pin)
                R = raw[str(s)]
                R["full"].append(n / full); R["steady"].append((n - 32) / steady); R["wait_pct"].append(100 * wait / full)
                dl = loader(w, pin, pf, w > 0)
                R["persistent_epochs"].append([n / epoch(dl, pin)[0] for _ in range(3)])
                del dl
            print("repeat", r, flush=True)
    med = lambda v: round(statistics.median(v), 1)  # noqa: E731
    rows = []
    for s in SETTINGS:
        R = raw[str(s)]
        rows.append({"num_workers": s[0], "pin_memory": s[1], "prefetch_factor": s[2],
                     "chunks_per_s_full": med(R["full"]), "chunks_per_s_full_range": [round(min(R["full"]), 1), round(max(R["full"]), 1)],
                     "chunks_per_s_steady": med(R["steady"]),
                     "chunks_per_s_steady_range": [round(min(R["steady"]), 1), round(max(R["steady"]), 1)],
                     "data_wait_pct_full": med(R["wait_pct"]),
                     "persistent_epoch_chunks_per_s": [med([e[i] for e in R["persistent_epochs"]]) for i in range(3)],
                     "raw": R})
        print(json.dumps({k: v for k, v in rows[-1].items() if k != "raw"}), flush=True)
    res = {"chunks": n, "batches": nb, "batch": 32, "repeats": a.repeats, "cpu_affinity": len(os.sched_getaffinity(0)),
           "torch_threads": torch.get_num_threads(), "rows": rows,
           "note": "steady = chunks after the first batch / time after the first batch; persistent epochs 1-3 from iter(dl)"}
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
