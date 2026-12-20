"""Chapter 1 and 3: how the retrieval index scales from the lab's 2,000 passages to 100K and 1M passages.

Corpus: the first 2,000 passages are the Chapter 1 lab corpus (WikiText-2 train paragraphs of 200 to 800 characters).
Larger sizes continue with WikiText-103 train text: paragraphs of 200 to 800 characters as they are, longer paragraphs
split at sentence ends into pieces of 200 to 500 characters (so that
WikiText-103 reaches 1M passages; 200 to 800 gives 895,818), headings and exact duplicates dropped, in dataset order.
Every vector is a real BGE-M3 embedding (FP16 weights, 512-token limit, normalized), the case study's embedder. Queries:
the first sentence of 1,000 further passages that are not in the index, encoded the same way.

    python index_scaling.py encode --n 1000000 --queries 1000 --out DIR       # GPU: corpus + embeddings
    python index_scaling.py bench --emb DIR --backend cpu --out cpu.json      # faiss-cpu: Flat, IVF, HNSW
    python index_scaling.py bench --emb DIR --backend gpu --out gpu.json      # faiss-gpu: Flat, IVF

Index types: IndexFlatIP (exact), IndexIVFFlat with nlist = 4 sqrt(N) (trained on min(N, 64 nlist) vectors, seed 0)
at nprobe 1, 8, 32, and IndexHNSWFlat with M = 32, efConstruction 40, efSearch 64 (CPU only). Metric: inner product.
Per index: build time (train + add), query latency p50 at batch 1 (200 queries, one search call each) and at batch 64
(15 calls of 64 queries), recall@10 against the flat index of the same backend, and memory (serialized size on CPU;
device memory increase on GPU).
"""
import argparse
import hashlib
import json
import math
import os
import re
import statistics
import time

import numpy as np

SIZES = (2000, 100_000, 1_000_000)
PIECE_MAX = 500


def build_corpus(n_total):
    from datasets import load_dataset
    wt2 = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    lab = [t.strip() for t in wt2["text"] if 200 < len(t) < 800][:2000]
    out, seen = list(lab), set(lab)
    wt103 = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    for t in wt103["text"]:
        t = t.strip()
        if not t or t.startswith("="):
            continue
        pieces = [t] if len(t) < 800 else _split(t)
        for p in pieces:
            if 200 < len(p) < 800 and p not in seen:
                seen.add(p); out.append(p)
        if len(out) >= n_total:
            break
    return out[:n_total]


def _split(t):
    sents, pieces, cur = re.split(r"(?<=[.!?]) ", t), [], ""
    for s in sents:
        if cur and len(cur) + 1 + len(s) >= PIECE_MAX:
            pieces.append(cur); cur = s
        else:
            cur = f"{cur} {s}" if cur else s
    if cur:
        pieces.append(cur)
    return pieces


def encode(a):
    import torch
    from sentence_transformers import SentenceTransformer
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    texts = build_corpus(a.n + a.queries)
    corpus, held = texts[:a.n], texts[a.n:]
    queries = [re.split(r"(?<=[.!?]) ", p)[0] for p in held]
    t_corpus = time.time() - t0
    m = SentenceTransformer("BAAI/bge-m3", device="cuda", model_kwargs={"torch_dtype": torch.float16})
    m.max_seq_length = 512
    m.encode(corpus[:256], batch_size=128)                                 # warm-up
    torch.cuda.synchronize(); t0 = time.time()
    emb = m.encode(corpus, batch_size=128, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    torch.cuda.synchronize(); t_enc = time.time() - t0
    q = m.encode(queries, batch_size=128, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    np.save(os.path.join(a.out, "corpus_fp16.npy"), emb.astype(np.float16))
    np.save(os.path.join(a.out, "queries_fp16.npy"), q.astype(np.float16))
    ntok = [len(x) for x in m.tokenizer(corpus[:20000], truncation=True, max_length=512)["input_ids"]]
    meta = {"passages": len(corpus), "queries": len(queries), "dim": int(emb.shape[1]),
            "corpus_sha256_16": hashlib.sha256("\n".join(corpus).encode()).hexdigest()[:16],
            "lab_prefix": 2000, "corpus_build_s": round(t_corpus, 1), "encode_s": round(t_enc, 1),
            "encode_passages_per_s": round(len(corpus) / t_enc, 1),
            "mean_tokens_first_20000": round(statistics.mean(ntok), 1), "chars_mean": round(statistics.mean(map(len, corpus)), 1),
            "embedder": "BAAI/bge-m3", "dtype": "float16", "max_seq_length": 512, "batch_size": 128,
            "query_rule": "first sentence of each held-out passage"}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(json.dumps(meta), flush=True)


def _lat(index, q, search):
    for i in range(5):
        search(index, q[i:i + 1], 10)
    b1 = []
    for i in range(200):
        t = time.perf_counter(); search(index, q[i:i + 1], 10); b1.append(time.perf_counter() - t)
    b64 = []
    for j in range(15):
        x = q[j * 64:(j + 1) * 64]
        t = time.perf_counter(); search(index, x, 10); b64.append(time.perf_counter() - t)
    p = lambda v: round(1000 * statistics.median(v), 4)  # noqa: E731
    return {"p50_ms_batch1": p(b1), "p50_ms_batch64_call": p(b64), "p50_ms_batch64_per_query": round(p(b64) / 64, 4)}


def _recall(ids, truth):
    return round(float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(ids, truth)])), 4)


def bench(a):
    import faiss
    gpu = a.backend == "gpu"
    xb_all = np.load(os.path.join(a.emb, "corpus_fp16.npy"))
    xq = np.load(os.path.join(a.emb, "queries_fp16.npy")).astype(np.float32)
    d = xb_all.shape[1]
    res_gpu = faiss.StandardGpuResources() if gpu else None
    if gpu:                                   # allocate FAISS scratch memory before any index is measured
        w = faiss.GpuIndexFlatIP(res_gpu, d); w.add(xq); w.search(xq[:64], 10); del w
    rows = {"backend": a.backend, "faiss": faiss.__version__, "omp_threads": faiss.omp_get_max_threads(),
            "queries": len(xq), "dim": d, "sizes": {}}

    def mem_gpu():
        import torch
        free, total = torch.cuda.mem_get_info()
        return total - free

    def search(index, x, k):
        return index.search(x, k)

    for n in [s for s in SIZES if s <= len(xb_all)]:
        xb = np.ascontiguousarray(xb_all[:n].astype(np.float32))
        out = {}
        # flat
        m0 = mem_gpu() if gpu else 0
        t = time.perf_counter()
        flat = faiss.GpuIndexFlatIP(res_gpu, d) if gpu else faiss.IndexFlatIP(d)
        flat.add(xb); bt = time.perf_counter() - t
        _, truth = flat.search(xq, 10)
        out["flat"] = {"build_s": round(bt, 3), **_lat(flat, xq, search), "recall_at_10": 1.0,
                       "memory_mb": round(((mem_gpu() - m0) if gpu else len(faiss.serialize_index(flat))) / 1e6, 1)}
        print(n, "flat", out["flat"], flush=True)
        # IVF
        nlist = int(round(4 * math.sqrt(n)))
        rng = np.random.default_rng(0)
        tr = xb if n <= 64 * nlist else xb[rng.choice(n, 64 * nlist, replace=False)]
        m0 = mem_gpu() if gpu else 0
        t = time.perf_counter()
        if gpu:
            ivf = faiss.GpuIndexIVFFlat(res_gpu, d, nlist, faiss.METRIC_INNER_PRODUCT)
        else:
            ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, nlist, faiss.METRIC_INNER_PRODUCT)
        ivf.train(tr); t_train = time.perf_counter() - t
        ivf.add(xb); bt = time.perf_counter() - t
        mem = (mem_gpu() - m0) if gpu else len(faiss.serialize_index(ivf))
        for nprobe in (1, 8, 32):
            ivf.nprobe = nprobe
            _, ids = ivf.search(xq, 10)
            out[f"ivf_nprobe{nprobe}"] = {"nlist": nlist, "train_vectors": len(tr), "train_s": round(t_train, 3),
                                          "build_s": round(bt, 3), **_lat(ivf, xq, search),
                                          "recall_at_10": _recall(ids, truth), "memory_mb": round(mem / 1e6, 1)}
            print(n, f"ivf nprobe {nprobe}", out[f"ivf_nprobe{nprobe}"], flush=True)
        del ivf
        if not gpu:
            t = time.perf_counter()
            h = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
            h.hnsw.efConstruction = 40
            h.add(xb); bt = time.perf_counter() - t
            h.hnsw.efSearch = 64
            _, ids = h.search(xq, 10)
            out["hnsw_M32_ef64"] = {"build_s": round(bt, 3), "efConstruction": 40, **_lat(h, xq, search),
                                     "recall_at_10": _recall(ids, truth),
                                     "memory_mb": round(len(faiss.serialize_index(h)) / 1e6, 1)}
            print(n, "hnsw", out["hnsw_M32_ef64"], flush=True)
            del h
        del flat
        rows["sizes"][str(n)] = out
        json.dump(rows, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("encode"); e.add_argument("--n", type=int, default=1_000_000)
    e.add_argument("--queries", type=int, default=1000); e.add_argument("--out", required=True)
    b = sp.add_parser("bench"); b.add_argument("--emb", required=True)
    b.add_argument("--backend", choices=("cpu", "gpu"), default="cpu"); b.add_argument("--out", required=True)
    a = ap.parse_args()
    encode(a) if a.cmd == "encode" else bench(a)


if __name__ == "__main__":
    main()
