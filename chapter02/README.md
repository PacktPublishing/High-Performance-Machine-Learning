# Chapter 2: A Methodology for Performance Engineering

## What this lab shows

The lab runs the full performance-engineering method on the RAG case study: a latency distribution, a stage-level
breakdown, a per-kernel profile, an NVTX-annotated trace, a Roofline placement of decode with measured arithmetic
intensity, and a regression test that locks in a measured baseline. The code demonstrates Principle #3 (profile end
to end before drilling down), Principle #4 (match the optimization to the bottleneck) and Principle #5 (lock in gains
with regression tests).

## Requirements

- Hardware: an NVIDIA GPU (a Colab T4 works). The notebook runs on a CPU, but the timings and the Roofline
  placement are meaningful only on a GPU.
- Software: Python 3.11, PyTorch 2.14.1 (CUDA 13.0), transformers 5.20.2, sentence-transformers 6.2.0. Colab ships
  its own PyTorch build, and the notebook does not reinstall torch.

## How to run

1. Open [`chapter02_lab.ipynb`](chapter02_lab.ipynb) in Google Colab, set *Runtime > Change runtime type > T4 GPU*
   and run the cells top to bottom.
2. Open the Chrome trace that the notebook writes at <https://ui.perfetto.dev>.
3. Optional, the prompt-builder comparison and the compiled request on Modal (needs the Modal secret `huggingface`):

   ```bash
   modal run case_study/modal_prompt_builder_compiled_request.py                  # A100 80GB, H100, T4
   modal run case_study/modal_prompt_builder_compiled_request.py --gpus T4 --a100-containers 0
   ```

## What to predict first

- Decode at batch 1 is memory-bandwidth-bound: its arithmetic intensity is about 1 FLOP per byte, far below the
  ridge point of any of the three GPUs, so time per token is set by the bytes read per token.
- The decode stage takes most of the request time, so the per-kernel profile is dominated by the kernels of the
  decode steps.
- The regression test can detect a 10% slowdown only when the baseline runs vary by less than half of that margin.

## Reference results

Chapter 2 lab, Gemma-2B-IT FP16, 100 requests, median of five independent runs (range in parentheses where runs
differ by more than 10%), Modal, PyTorch 2.14.1+cu130, transformers 5.20.2, 23 October 2026
([`case_study/reference_results/x5_2026-10-23/master_tables.md`](../case_study/reference_results/x5_2026-10-23/master_tables.md)):

| Quantity | A100 80GB | H100 80GB | T4 |
|---|---|---|---|
| Latency p50 (ms) | 379.3 (192.0–395.3) | 188.7 (178.7–212.6) | 672.7 (586.5–676.4) |
| Latency p95 (ms) | 394.0 (196.5–406.0) | 222.8 (183.6–255.4) | 748.4 (590.2–762.5) |
| Latency p99 (ms) | 401.9 (198.2–411.9) | 229.8 (188.6–275.7) | 755.8 (591.0–783.6) |
| Decode stage, median (ms) | 336.4 (161.5–350.9) | 167.4 (157.5–188.3) | 509.8 (457.7–511.2) |
| Decode share of the stage medians | 89% | 88% | 76% |
| Decode ms per token (lab loop) | 22.5 (11.5–23.9) | 12.2 (10.4–12.4) | 31.8 (28.4–32.0) |
| Achieved bandwidth in decode (% of peak) | 11 (10–21) | 12 (12–14) | 49 (49–55) |
| Ridge point (FLOP/byte) | 153 | 295 | 203 |

Regression test on Colab Pro, Tesla T4, PyTorch 2.14.1+cu130, 25 November 2026, one run
([`results/ch2_regression_test_colab_2026-11-25.txt`](results/ch2_regression_test_colab_2026-11-25.txt)): the three
baseline runs differed by 16.6% (decode p50 520.8, 615.8 and 573.5 ms), more than half of the 10% margin, so the test
reported NOISY and gave no verdict, as designed. The runs of 23 and 24 November 2026 on Modal T4s are in
`results/regression_test_check_2026-11-23.json` and `results/regression_test_verify_2026-11-24.json`.

## Files

| File | Contents |
|---|---|
| [`chapter02_lab.ipynb`](chapter02_lab.ipynb) | The lab, with the six exercises of Section 8 |
| `results/ch2_regression_test_colab_2026-11-25.txt` | Regression test output on a Colab T4 |
| `results/regression_test_check_2026-11-23.json` | Notebook run top to bottom and regression test cells on a Modal T4 |
| `results/regression_test_verify_2026-11-24.json` | Regression test cells on Modal T4s of two driver versions |
| [`../case_study/modal_prompt_builder_compiled_request.py`](../case_study/modal_prompt_builder_compiled_request.py) | Interleaved runs of the two prompt builders, and the compiled decode inside the full request |
| [`../case_study/results/prompt_builder_and_compiled_request_2026-11-28.json`](../case_study/results/prompt_builder_and_compiled_request_2026-11-28.json) | Results of that script on the A100 80GB, H100 and T4 (Modal, 28 November 2026) |

## Online resources

- [`knowledge_check_solutions.md`](knowledge_check_solutions.md): knowledge check answers.
- Exercises: the six hands-on exercises are in Section 8 of [`chapter02_lab.ipynb`](chapter02_lab.ipynb).
- [`docs/principles.md`](../docs/principles.md): the book's 51 Performance Engineering Principles.
