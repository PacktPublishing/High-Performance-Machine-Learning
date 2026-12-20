"""Chapter 1: exact top-10 inner-product search on the GPU with PyTorch (matmul + topk), at the sizes of index_scaling.py.

Stand-in for FAISS GpuIndexFlatIP where the installed faiss-gpu wheel has no kernels for the GPU. Database on the GPU
in FP32 and in FP16; recall@10 of FP16 against FP32; latency p50 at batch 1 (200 queries) and batch 64 (15 calls), with
torch.cuda.synchronize() around each call; results copied to the host as in a FAISS search.

    python gpu_bruteforce_search.py --emb DIR --out gpu_bruteforce.json
"""
import argparse, json, os, statistics, time
import numpy as np
import torch

ap = argparse.ArgumentParser(); ap.add_argument("--emb", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
xb_all = np.load(os.path.join(a.emb, "corpus_fp16.npy")); xq = np.load(os.path.join(a.emb, "queries_fp16.npy"))
res = {"method": "torch matmul + topk(k=10), database resident on the GPU", "torch": torch.__version__,
       "gpu": torch.cuda.get_device_name(), "sizes": {}}
for n in (2000, 100_000, 1_000_000):
    out = {}
    truth = None
    for dt in (torch.float32, torch.float16):
        torch.cuda.empty_cache(); m0 = torch.cuda.memory_allocated()
        t = time.perf_counter(); xb = torch.from_numpy(xb_all[:n]).cuda().to(dt); torch.cuda.synchronize(); bt = time.perf_counter() - t
        q = torch.from_numpy(xq).cuda().to(dt)
        def search(x):
            s = x @ xb.T; v, i = s.topk(10, dim=1); return v.cpu(), i.cpu()
        for i in range(5): search(q[i:i + 1])
        b1 = []
        for i in range(200):
            torch.cuda.synchronize(); t = time.perf_counter(); search(q[i:i + 1]); b1.append(time.perf_counter() - t)
        b64 = []
        for j in range(15):
            torch.cuda.synchronize(); t = time.perf_counter(); search(q[j * 64:(j + 1) * 64]); b64.append(time.perf_counter() - t)
        ids = torch.cat([search(q[j:j + 100])[1] for j in range(0, len(q), 100)]).numpy()
        if truth is None: truth = ids
        rec = float(np.mean([len(set(x) & set(y)) / 10 for x, y in zip(ids, truth)]))
        p = lambda v: round(1000 * statistics.median(v), 4)
        out[str(dt).split(".")[1]] = {"upload_s": round(bt, 3), "p50_ms_batch1": p(b1), "p50_ms_batch64_call": p(b64),
                                      "p50_ms_batch64_per_query": round(p(b64) / 64, 4), "recall_at_10_vs_fp32": round(rec, 4),
                                      "database_mb": round((torch.cuda.memory_allocated() - m0) / 1e6, 1)}
        print(n, out, flush=True); del xb, q
    res["sizes"][str(n)] = out
json.dump(res, open(a.out, "w"), indent=1)
