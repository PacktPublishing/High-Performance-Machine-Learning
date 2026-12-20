# Chapter 3: PyTorch Internals and Execution Performance

## What this lab shows

Seven programming exercises, one per major section of the chapter, each built around a measurement: the cost of the
Python interpreter, kernel launch overhead, autograd at inference, DataLoader settings, a slow training step, correct
benchmarking, and an optimized embedding stage. The code demonstrates Principle #6 (disable autograd at inference)
and Principle #7 (the 10% rule for custom optimization).

## Requirements

- Hardware: a CPU runs Exercises 3.1, 3.2, 3.4 and 3.5. Exercises 3.3, 3.6 and 3.7 need an NVIDIA GPU (a Colab T4
  works).
- Software: Python 3.11, PyTorch 2.14.1 (CUDA 13.0), transformers 5.20.2, sentence-transformers 6.2.0. `torch` and
  `numpy` are preinstalled on Colab, and the notebooks do not reinstall torch.

## How to run

1. Open [`chapter03_exercises.ipynb`](chapter03_exercises.ipynb) in Google Colab, set *Runtime > Change runtime type
   > T4 GPU* and fill in the `TODO` cells, top to bottom.
2. Compare with [`chapter03_solutions.ipynb`](chapter03_solutions.ipynb), which runs as is.
3. Optional, the DataLoader sweep at steady state (GPU, run from the repository root so that `case_study/` is found):

   ```bash
   python chapter03/dataloader_steady_state.py --repeats 5 --out dataloader_steady_state.json
   ```

## What to predict first

- A Python loop over a million elements costs orders of magnitude more than one vectorized call, because every
  iteration pays the interpreter's dispatch cost.
- At small batch, time per operation is set by launch and dispatch overhead and stays flat as the batch grows, until
  the GPU work exceeds the overhead.
- Autograd at inference costs memory for the saved activations more than it costs time.
- DataLoader workers help until the GPU, and no longer the input pipeline, sets the step time; starting more workers
  adds a fixed cost to every pass that creates them.

## Reference results

Absolute numbers vary with the hardware; compare the ratios.


Measured on Modal, median of five independent runs (range where runs differ by more than 10%), PyTorch 2.14.1+cu130,
transformers 5.20.2, 23 October 2026
([`case_study/reference_results/x5_2026-10-23/master_tables.md`](../case_study/reference_results/x5_2026-10-23/master_tables.md)):

| Quantity | A100 80GB | H100 80GB | T4 |
|---|---|---|---|
| Sum of 10 million floats, Python `for` loop (ms) | 185.70 | 146.11 (128.29–165.43) | 203.28 (188.23–243.07) |
| Sum of 10 million floats, `torch.sum` on the GPU (ms) | 0.07 | 0.05 | 0.34 |
| Gemma-2B prefill, 512 tokens, grad enabled (ms) | 22.09 | 13.24 (12.65–20.79) | 139.49 (119.79–151.73) |
| Gemma-2B prefill, 512 tokens, `inference_mode` (ms) | 17.62 | 10.37 (9.80–16.06) | 139.39 (119.80–155.61) |
| Extra memory, grad enabled / `inference_mode` (GB) | 1.95 / 0.26 | 1.98 / 0.26 | 1.95 / 0.26 |
| BGE-M3 FP16, batch 32, DataLoader 0 workers (chunks/s) | 228.1 | 339.2 | 47.2 |
| BGE-M3 FP16, batch 32, 4 workers, pinned memory (chunks/s) | 356.9 | 825.8 | 46.8 |
| BGE-M3 FP16, batch 32, 8 workers, pinned memory (chunks/s) | 316.6 | 698.4 | 44.7 |

DataLoader sweep at steady state (Table 3.7 workload), one NVIDIA H100 80GB HBM3 on a GPU cluster node, process
pinned to 17 cores, PyTorch 2.14.1+cu130, five repeats interleaved in one process, medians, 29 November 2026
([`results/dataloader_steady_state_h100_2026-11-29.json`](results/dataloader_steady_state_h100_2026-11-29.json)).
"Full pass" is timed from `iter(dl)` to the last batch as in Table 3.7; "steady state" from the end of the first batch.

| Workers, pinned memory, prefetch | Full pass (chunks/s) | Steady state (chunks/s) |
|---|---|---|
| 0, no, – | 485.6 | 485.6 |
| 2, yes, 2 | 920.3 | 1,047.0 |
| 4, no, 2 | 869.5 | 1,057.1 |
| 4, yes, 2 | 885.3 | 1,081.8 |
| 8, yes, 2 | 777.6 | 1,079.4 |
| 8, yes, 4 | 778.1 | 1,072.2 |

After the first batch, 8 workers fed 1,079 chunks/s against 1,082 for 4; the lower full-pass rate with 8 workers
comes from starting the workers. The two tables use different hosts (Modal, 23 October 2026, and a GPU cluster node,
29 November 2026), so their absolute rates differ.

Exercise measurements on a Colab T4 (PyTorch 2.14.1+cu130, 25 November 2026, one session) are in
[`results/ch3_measurements_2026-11-25.json`](results/ch3_measurements_2026-11-25.json): for example, a pure-Python
1,000 x 1,000 FP64 matrix multiplication took 75.9 s against 0.037 s in NumPy, a ratio of 2,033.

## Files

| File | Contents |
|---|---|
| [`chapter03_exercises.ipynb`](chapter03_exercises.ipynb) | Exercises 3.1 to 3.7 with `TODO` cells; headings use the exercise titles of the book |
| [`chapter03_solutions.ipynb`](chapter03_solutions.ipynb) | Complete, runnable solutions |
| `dataloader_steady_state.py` | DataLoader sweep timed as a full pass, at steady state and with persistent workers |
| `results/dataloader_steady_state_h100_2026-11-29.json` | Results of that script, with `dataloader_steady_state_h100_2026-11-29_pip_freeze.txt` |
| `results/ch3_measurements_2026-11-25.json` | Exercise measurements on a Colab T4 |

## Online resources

- [`knowledge_check_solutions.md`](knowledge_check_solutions.md): knowledge check answers.
- Exercises 3.1 to 3.7 of the chapter: [`chapter03_exercises.ipynb`](chapter03_exercises.ipynb) and
  [`chapter03_solutions.ipynb`](chapter03_solutions.ipynb).
- [`docs/principles.md`](../docs/principles.md): the book's 51 Performance Engineering Principles.
