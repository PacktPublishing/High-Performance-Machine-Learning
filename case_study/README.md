# Case study: principles and swappable experiments

## What this lab shows

This folder measures the book's RAG case study (Gemma-2B-IT in FP16, BGE-M3, FAISS) on several GPUs in one command and
checks the book's principles against the measurements on each GPU. It keeps two kinds of content apart: the claims
the book teaches (`principles.py`, each with the chapters that teach it, its sources and a check against
measurements) and the swappable settings (`experiment_config.py`: GPUs, models, precision, workload sizes, package
versions, datasheet peaks). The measurements cover Chapters 1 to 5 and the all-reduce of Chapter 7. To measure a new
GPU or model, edit `experiment_config.py` and run again; `results/principles_report.md` shows whether each principle
still holds.

## Requirements

- A Modal account; the runner requests A100-80GB, H100 (pinned as `H100!`, because Modal may place a plain `H100`
  request on an H200) and T4 containers, and two 8-GPU containers for the optional all-reduce job.
- A Modal secret named `huggingface` whose token can read `google/gemma-2b-it`.
- Stack of the reference results: PyTorch 2.14.1+cu130 (CUDA 13.0), transformers 5.20.2, sentence-transformers 6.2.0,
  NVIDIA driver 610.57.04 (`PIP_PACKAGES` in `experiment_config.py`).

One-time setup:

```bash
python3 -m venv ~/.venvs/hpml && source ~/.venvs/hpml/bin/activate
pip install --upgrade pip modal
modal setup                                   # log in to Modal in the browser
# Accept the Gemma license at huggingface.co/google/gemma-2b-it, create a read token, then:
modal secret create huggingface HF_TOKEN=<your_read_token>
```

## How to run

From the repository root:

```bash
modal run case_study/modal_case_study.py                   # A100-80GB, H100 and T4 in parallel
modal run case_study/modal_case_study.py --gpus T4         # a subset, comma-separated
modal run case_study/modal_case_study.py --repeats 5       # 5 independent containers per GPU
modal run case_study/modal_case_study.py --repeats 5 --allreduce   # plus the Chapter 7 8-GPU all-reduce job
```

Model weights are cached in the Modal volume `hpml-hf-cache`, so later runs skip the downloads.

What runs on each GPU:

1. **The Chapter 2 lab, executed top to bottom** (`chapter02/chapter02_lab.ipynb`: Gemma-2B-IT in
   FP16, BGE-M3 embedder, FAISS): latency distribution, stage table, profiler table and Roofline
   placement.
2. **Extra experiments**:
   - Chapter 3: BGE-M3 throughput on 512-token chunks (FP32 vs FP16, batch 1–64), model shape,
     operator profile, and which attention kernel runs.
   - Chapter 4: eager decode (dynamic cache; static cache with transformers' automatic compilation
     off), the static cache with automatic compilation on, compiling the module and calling
     `.generate()`, and compiling `model.forward` with a static KV cache with CUDA graphs
     (`mode="reduce-overhead"`) and without (`mode="default"`). Each variant runs in its own child
     process, so a native crash in one compile mode does not lose the others.
   - Chapter 5: prefill and per-token decode against batch size, with achieved compute and bandwidth.
   - `experiments_extra.py` (see its docstring for the chapter map): first-call warm-up (Ch 2);
     Python loop vs vectorized sum, autograd overhead, DataLoader sweep (Ch 3); compiled encoder and
     prefill, GPT-2 `explain` output, cold/warm/regional compile start, eager vs compiled profiles
     (Ch 4); measured GEMM and copy-bandwidth roofs and kernel-launch overhead (Ch 5).
3. **Traces, first repeat only** (`results/traces/<gpu>/`):
   - `pytorch_profiler/*.json.gz` and `extra/gpt2_profile/*.json.gz`: Chrome traces. Open them at
     https://ui.perfetto.dev (drag the file in; .json.gz works as is). Each has a matching
     `key_averages()` table as `.txt`.
   - `chapter02_lab/*.json.gz`: the two traces the Chapter 2 lab writes itself.
   - `nsys/rag_decode.nsys-rep`: Nsight Systems report of prefill + 5 NVTX-labelled decode steps. Open
     it in the Nsight Systems GUI (free, macOS/Windows/Linux). The CSVs beside it are the kernel,
     CUDA API and NVTX summaries from `nsys stats`.
4. **Chapter 7, optional** (`--allreduce`): NCCL all-reduce bus bandwidth on one 8×A100 and one
   8×H100 container, written to `results/allreduce_<gpu>.json`.

Optional, the interleaved comparison of the two prompt builders of the Chapter 2 lab and the compiled decode of
Chapter 4 inside the full request (A100 80GB, H100 and T4):

```bash
modal run case_study/modal_prompt_builder_compiled_request.py
modal run case_study/modal_prompt_builder_compiled_request.py --gpus T4 --a100-containers 0
```

## What to predict first

- At batch 1, every decode GEMM is a matrix-vector product of about 1 FLOP per byte, so memory bandwidth bounds decode
  and the weight-read floor (weight bytes divided by bandwidth) is the lower limit of the time per token.
- Prefill is compute-bound and decode is memory-bound, so 16-bit Tensor Core math speeds up prefill and does little
  for decode.
- Numbers limited by host-side overhead (batch-1 decode in eager mode, batch-1 encoding) vary between hosts much more
  than numbers limited by GPU compute or bandwidth.

## Reference results

`reference_results/` holds three runs of `modal run case_study/modal_case_study.py` on 23 October 2026 on Modal
A100-SXM4-80GB, H100 80GB HBM3 and T4, with the same code paths and stack (see
[`reference_results/README.md`](reference_results/README.md)):

| Folder | Runs | Use |
|---|---|---|
| `x5_2026-10-23/` | Five independent containers per GPU (`--repeats 5`): medians, ranges and per-repeat files, with traces | Medians quoted in Chapter 1, Table 1.3, and in the chapter READMEs |
| `run2_2026-10-23/` | One run, split Chapter 4 decode variants, 10 timing iterations | Reference run of the chapters and of the drift check |
| `run1_2026-10-23/` | One run | Run-to-run variation; its Chapter 4 "eager static cache" row was compiled by transformers' automatic compilation |

Naïve pipeline latency, median of five runs (x5): p50 379 ms on the A100, 189 ms on the H100 and 673 ms on the T4;
decode takes 89%, 88% and 76% of the sum of the stage medians. Every principle in `principles_report.md` held on all
three GPUs. Two single runs of the same stack differed as follows:

| Measurement | GPU | run1 | run2 |
|---|---|---|---|
| Decode step, batch 1 (ms), overhead-bound | A100 | 8.98 | 17.46 |
| Embedder FP16 batch 1 (chunks/s), overhead-bound | A100 | 135.9 | 66.9 |
| Prefill, batch 1 (TFLOP/s), compute-bound | A100 | 126.4 | 119.4 |
| Decode step, batch 1 (ms), near the bandwidth floor | T4 | 24.38 | 24.63 |

The prompt-builder comparison and the compiled request of 28 November 2026 are in
[`results/prompt_builder_and_compiled_request_2026-11-28.json`](results/prompt_builder_and_compiled_request_2026-11-28.json).

## Files

| File | Contents |
|---|---|
| `principles.py` | The claims the book teaches, each with chapters, sources and a check against measurements |
| `experiment_config.py` | GPUs, models, precision, workload sizes, package versions, datasheet peaks |
| `modal_case_study.py` | The runner: measures everything in the config, then evaluates every principle |
| `experiments.py`, `experiments_extra.py` | The experiments for Chapters 2 to 5 (see the docstring of `experiments_extra.py` for the chapter map) |
| `aggregate.py`, `make_tables.py`, `merge_results.py` | Medians and ranges across repeats, the master tables, and merging of results folders |
| `modal_prompt_builder_compiled_request.py` | Interleaved prompt-builder runs and the compiled request |
| `results/` | Output of a new run (empty in the repository except for the result file of 28 November 2026) |
| `reference_results/` | The runs of 23 October 2026 that the chapters quote |

Output of a run (`case_study/results/`):

- `<gpu>.json`: every measurement for one GPU, with the GPU, host CPU, driver and package versions.
- `chapter02_lab_executed_<gpu>.ipynb`: the executed Chapter 2 lab with all outputs.
- `principles_report.md` / `.json`: each principle per GPU (holds, FAILS, n/a) with its evidence.
- `master_tables.md` / `.json`: every case-study table the chapters quote, built by
  `python case_study/make_tables.py` from the `<gpu>.json` files.

With `--repeats N`, each repeat runs in its own container (and usually on a different host).
Every repeat is saved in `results/repeats/`; `<gpu>.json` becomes the median across repeats,
`<gpu>_spread.json` holds the min and max of every number, `master_tables.md` shows (min–max)
wherever repeats differ by more than 10%, and `principles_report.md` adds how many repeats each
principle held in. Overhead-bound numbers (batch-1 decode and encoding) vary most between hosts.

Modal may place a plain "H100" request on an H200, so `experiment_config.MODAL_GPU` asks for
"H100!" (pinned). Every repeat is also checked against `EXPECTED_DEVICE`: the experiments and the
Chapter 2 lab run in separate containers, and any part that ran on another GPU is left out of the
medians. To combine runs, for example a run of one GPU with an earlier run of the others, use
`python case_study/merge_results.py OUT_DIR RESULTS_DIR [RESULTS_DIR ...]`.

Each experiment keeps going if another fails and records the error in the JSON, so it can be
run again on its own.

## Online resources

- [`docs/principles.md`](../docs/principles.md): the book's 51 Performance Engineering Principles.
- [`CHANGES_SINCE_PUBLICATION.md`](../CHANGES_SINCE_PUBLICATION.md): behaviour that changed after an edition went to
  print, found by the drift check ([`tools/drift_check/`](../tools/drift_check/README.md)).
- Each chapter folder has `online_resources.md` or a README section with the chapter's online material, and
  `knowledge_check_solutions.md` with its knowledge check answers.
