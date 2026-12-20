# Chapter 1: The Imperative of Performance in Modern AI

## What this lab shows

The lab builds the naïve RAG baseline that the rest of the book optimizes (an embedder, a FAISS index and a small
instruct model) and measures it before changing anything. It detects the hardware tier of the machine, draws a
measured latency-throughput curve and splits the latency of one query into its stages. The code demonstrates
Principle #1 (measure before you optimize) and Principle #2 (define targets first).

## Requirements

- Hardware: any of the tiers of Table 1.2 (consumer CPU, consumer GPU with 16 GB, datacenter GPU with 40 GB or
  80 GB and more). A Colab T4 runs the whole notebook; a CPU runs it with slower decoding.
- Software: Python 3.11, PyTorch 2.14.1 (CUDA 13.0), transformers 5.20.2, sentence-transformers 6.2.0. Colab ships
  its own PyTorch build, and the notebook does not reinstall torch; its first cell installs the other libraries.

## How to run

1. Open [`chapter01_lab.ipynb`](chapter01_lab.ipynb) in Google Colab, set *Runtime > Change runtime type > T4 GPU*
   and run the cells top to bottom.
2. Optional, the retrieval index scaling study of the online resources (encoding needs a GPU):

   ```bash
   cd chapter01/scripts
   python index_scaling.py encode --n 1000000 --queries 1000 --out DIR       # corpus and BGE-M3 embeddings
   python index_scaling.py bench --emb DIR --backend cpu --out cpu.json      # faiss-cpu: Flat, IVF, HNSW
   python gpu_bruteforce_search.py --emb DIR --out gpu_bruteforce.json       # exact search with PyTorch on the GPU
   ```

3. Optional, the MiniLM embedding timings: `python chapter01/scripts/minilm_timings.py --device cpu --runs 3 --out cpu.json`
   (or `--device cuda`). Run 0 downloads the model and dataset and is not counted.

## What to predict first

- Decode dominates the latency of one query: the generator reads all of its weights for every output token, so the
  decode stage grows with the number of output tokens and the other stages do not.
- Retrieval over 2,000 passages with a flat index takes well under the time of one decode token.
- Throughput rises with the batch size until the hardware saturates, and latency per request rises after that point.

## Reference results

Naïve RAG pipeline (Gemma-2B-IT FP16, BGE-M3, FAISS flat index over 2,000 WikiText-2 passages), Chapter 2 lab
harness, 100 requests, median of five independent runs on Modal, PyTorch 2.14.1+cu130, transformers 5.20.2,
23 October 2026 (Table 1.3; data in
[`case_study/reference_results/x5_2026-10-23/master_tables.md`](../case_study/reference_results/x5_2026-10-23/master_tables.md)):

| GPU | p50 latency (ms) | Decode share of the sum of stage medians |
|---|---|---|
| NVIDIA A100 80GB (SXM) | 379 | 89% |
| NVIDIA H100 80GB HBM3 | 189 | 88% |
| NVIDIA T4 16GB | 673 | 76% |

Run time of the notebook with the tested stack, measured on Modal on 23 November 2026, one run each, excluding model
downloads: 73 s on a T4 and 252 s on a 2-vCPU cloud CPU
([`results/lab_corpus_check_2026-11-23.json`](results/lab_corpus_check_2026-11-23.json)). On a CPU the host
processor sets the speed.

## Files

| File | Contents |
|---|---|
| [`chapter01_lab.ipynb`](chapter01_lab.ipynb) | The lab: hardware tier, latency-throughput curve (its shaded operating zones are a reading aid of the notebook; Figure 1.4 has none), naïve RAG baseline, latency waterfall, accuracy-performance gap, knowledge check answers (Section 6) |
| `scripts/index_scaling.py` | FAISS flat, IVF and HNSW indexes from 2,000 to 1 million BGE-M3 vectors: latency and recall@10 |
| `scripts/gpu_bruteforce_search.py` | Exact search on the GPU with one matrix multiplication and top-k, FP32 and FP16 |
| `scripts/minilm_timings.py` | Load, encode and search timings of all-MiniLM-L6-v2 on a CPU or GPU |
| `results/lab_corpus_check_2026-11-23.json` | Notebook run on the 2,000 WikiText-2 passages, T4 and CPU, with versions |
| `results/minilm_timings_2026-11-23.json` | MiniLM timings by platform, median of three runs |
| `results/index_scaling_2026-11-29.json` | Index scaling measurements (H100 node, 29 November 2026), with `index_scaling_2026-11-29_pip_freeze.txt` |

## Online resources

- [`online_resources.md`](online_resources.md): retrieval index scaling from 2,000 to 1 million vectors.
- [`knowledge_check_solutions.md`](knowledge_check_solutions.md): knowledge check answers (also in Section 6 of the notebook).
- [`docs/principles.md`](../docs/principles.md): the book's 51 Performance Engineering Principles.
