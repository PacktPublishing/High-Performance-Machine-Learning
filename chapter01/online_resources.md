# Chapter 1 online resources

The Imperative of Performance in Modern AI

This document collects material that supports the print chapter. The knowledge check answers and the list of
principles are linked from the [chapter README](README.md#online-resources).

## Retrieval index scaling

The case study searches a FAISS flat index over 2,000 passages, which takes under 1 ms per query. This measurement
grows the corpus to 1 million BGE-M3 vectors (1,024 dimensions, FP32 in every index): the 2,000 lab passages, then
WikiText-103 training paragraphs of 200 to 800 characters (1,000,000 passages, mean 445 characters). The queries are the
first sentences of 1,000 held-out passages. Recall@10 is measured against the exact (flat) search.

Platform: one GPU cluster node, 29 November 2026, Intel Xeon Platinum 8468 (32 allocated cores, 32 OpenMP threads)
and one NVIDIA H100 80GB HBM3; faiss-cpu 1.16.0, PyTorch 2.14.1+cu130, sentence-transformers 6.2.0, BAAI/bge-m3 in FP16.
Data: [`results/index_scaling_2026-11-29.json`](results/index_scaling_2026-11-29.json); scripts
[`scripts/index_scaling.py`](scripts/index_scaling.py) and [`scripts/gpu_bruteforce_search.py`](scripts/gpu_bruteforce_search.py).

Median latency of one query (ms) and recall@10 on the CPU. IVF uses nlist = 4 √N; HNSW uses M = 32, efConstruction 40, efSearch 64.

| Vectors | Flat | IVF, nprobe 1 | IVF, nprobe 8 | IVF, nprobe 32 | HNSW | Flat index size (MB) | HNSW build (s) |
|---|---|---|---|---|---|---|---|
| 2,000 | 0.300 ms, 1.000 | 0.0192 ms, 0.268 | 0.0304 ms, 0.739 | 0.0803 ms, 0.949 | 0.177 ms, 0.997 | 8 | 0.2 |
| 100,000 | 3.52 ms, 1.000 | 0.148 ms, 0.364 | 0.329 ms, 0.747 | 0.736 ms, 0.911 | 0.395 ms, 0.950 | 410 | 1.9 |
| 1,000,000 | 32.5 ms, 1.000 | 0.655 ms, 0.339 | 1.13 ms, 0.719 | 2.55 ms, 0.881 | 0.593 ms, 0.919 | 4,096 | 34.1 |

Exact search on the H100 with PyTorch (one matrix multiplication and top-k per call, database resident on the GPU),
median latency of one query:

| Vectors | FP32 (ms) | FP16 (ms) | FP16 recall@10 against FP32 |
|---|---|---|---|
| 2,000 | 0.0642 | 0.0759 | 0.997 |
| 100,000 | 0.250 | 0.171 | 0.996 |
| 1,000,000 | 1.50 | 0.839 | 0.994 |

At 1 million vectors, the exact CPU search took 32.5 ms per query and the HNSW index 0.59 ms at a recall@10 of 0.92;
the exact search on the H100 took 1.50 ms in FP32. The FAISS GPU package tested (faiss-gpu-cu12 1.14.1.post1 from PyPI)
aborted on the H100 with CUDA error 209 (no kernel image for the device), so the table has no FAISS GPU values. The
batched (64-query) CPU flat-search timings in the results file are not reported here: at 1 million vectors they ran far
below the host's matrix-multiplication rate, and the cause was not investigated.
