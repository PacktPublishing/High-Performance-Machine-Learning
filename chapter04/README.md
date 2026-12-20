# Chapter 4: Optimizing with torch.compile and Kernel Fusion

## What this lab shows

The notebook makes the chapter's claims measurable on GPT-2: it finds and removes graph breaks, compares the kernel
tables of eager and compiled runs, registers a custom operator so that it compiles without a break, and separates the
cold compile time from the warm run time. The code demonstrates Principle #8 (compile the whole forward, then remove
the breaks), Principle #9 (fusion cuts memory traffic) and Principle #10 (match the compile mode to the workload).

## Requirements

- Hardware: an NVIDIA GPU (a Colab T4 works).
- Software: Python 3.11, PyTorch 2.14.1 (CUDA 13.0), transformers 5.20.2, sentence-transformers 6.2.0. Colab ships
  its own PyTorch build, and the notebook does not reinstall torch.
- The static-cache script (`scripts/reduce_overhead_static_cache.py`) also needs the case study's setup in
  `case_study/` and a Hugging Face token that can read `google/gemma-2b-it`.

## How to run

1. Open [`chapter04_companion.ipynb`](chapter04_companion.ipynb) in Google Colab, set *Runtime > Change runtime type
   > T4 GPU* and run the cells top to bottom. Section 5 holds the five exercises.
2. Optional, the compile modes of Gemma-2B-IT decode with a static KV cache, each variant in its own process:

   ```bash
   python chapter04/scripts/reduce_overhead_static_cache.py --out result.json
   python chapter04/scripts/reduce_overhead_static_cache.py --out result.json --variants eager_dynamic,autocompile,ro_decode_only
   ```

## What to predict first

- `torch.compile` helps in proportion to the memory traffic that fusion removes, so it gains more on memory-bound
  code than on code dominated by large matrix multiplications.
- At batch size 1, decode is launch-bound on fast GPUs; capturing the decode step in CUDA graphs removes most of the
  per-kernel launch cost, and the gain is smaller on a GPU whose kernels run longer than their launch.
- The first call pays the compile time; a warm cache or regional compilation reduces it, and the steady-state time
  does not depend on how the compile was started.

## Reference results

Gemma-2B-IT FP16, `generate()`, batch 1, 512-token prompt, 20 new tokens, ms per output token, median of five
independent runs (range where runs differ by more than 10%), Modal, PyTorch 2.14.1+cu130, transformers 5.20.2,
23 October 2026 ([`case_study/reference_results/x5_2026-10-23/master_tables.md`](../case_study/reference_results/x5_2026-10-23/master_tables.md)):

| Variant | A100 80GB | H100 80GB | T4 |
|---|---|---|---|
| Eager, dynamic cache | 16.22 | 11.02 (9.77–16.31) | 26.38 |
| Eager, static cache (automatic compilation off) | 18.71 | 12.16 (11.19–18.17) | 27.34 |
| Static cache, transformers' automatic compilation | 6.06 | 3.49 | 29.83 (23.38–39.30) |
| `torch.compile(model)` then `.generate()` | 16.58 | 11.16 (10.00–15.90) | 26.37 |
| Compiled forward, static cache, CUDA graphs (`reduce-overhead`) | crashed | crashed | crashed |
| Compiled forward, static cache, no CUDA graphs (`default`) | 6.34 | 4.36 (3.90–6.09) | 24.24 (23.15–39.79) |

Compiling with `mode="default"`, same runs: Gemma-2B prefill of 512 tokens 1.42x faster on the A100, 1.90x on the
H100 and 1.05x on the T4; BGE-M3 encoder at batch 32 1.06x, 1.09x and 1.00x. GPT-2 (124M, FP32, 512 tokens), first
call with a cold cache: 16.02 s, 11.12 s and 19.87 s; with a warm cache 4.60 s, 3.31 s and 6.42 s.

Hand-compiled forward with `mode="reduce-overhead"` and a static cache, PyTorch 2.14.1/transformers 5.20.2 and
PyTorch 2.15.0/transformers 5.24.0, Modal T4, Modal A100 80GB and an H100 80GB on a GPU cluster node,
23 November 2026
([`results/reduce_overhead_static_cache_2026-11-23.json`](results/reduce_overhead_static_cache_2026-11-23.json)):
30 of 30 runs ended with a segmentation fault. Calling the compiled forward only for the one-token decode steps, with
the prefill in eager mode, ran on every GPU:

| GPU | Compiled decode steps only (ms per token) | transformers' automatic compilation, same run (ms per token) |
|---|---|---|
| A100 80GB | 6.1 | 5.9 |
| H100 80GB | 3.57 to 3.68 | 3.49 to 3.55 |
| T4 | 23.7 | 23.5 to 23.8 |

## Files

| File | Contents |
|---|---|
| [`chapter04_companion.ipynb`](chapter04_companion.ipynb) | Graph breaks, profiler comparison, custom operator, warm-up timing, five exercises |
| `scripts/reduce_overhead_static_cache.py` | Eight compile variants of Gemma-2B-IT decode with a static cache, each in its own child process |
| `results/reduce_overhead_static_cache_2026-11-23.json` | Results of that script on the T4, A100 80GB and H100, PyTorch 2.14.1 and 2.15.0 |
| `results/reduce_overhead_trace_<gpu>_<stack>_<variant>_2026-11-23.txt` | Crash traces of the CUDA-graph variants (`orig`: PyTorch 2.14.1; `new`: PyTorch 2.15.0) |
| [`../case_study/results/prompt_builder_and_compiled_request_2026-11-28.json`](../case_study/results/prompt_builder_and_compiled_request_2026-11-28.json) | The compiled decode (`default` mode, static cache) inside the full RAG request on the A100 80GB, H100 and T4 (Modal, 28 November 2026; script [`../case_study/modal_prompt_builder_compiled_request.py`](../case_study/modal_prompt_builder_compiled_request.py)) |

## Online resources

- [`online_resources.md`](online_resources.md): Exercises 4.1 to 4.5, and the release notes on CUDA graphs with a
  hand-compiled forward and on CUDA graph capture under `torch.inference_mode`.
- [`knowledge_check_solutions.md`](knowledge_check_solutions.md): knowledge check answers.
- [`docs/principles.md`](../docs/principles.md): the book's 51 Performance Engineering Principles.
