# Chapter 5: GPU Architecture and Hardware-Aware Decisions

## What this lab shows

The notebook measures the quantities that the chapter reasons with on a real GPU: a copy bound by memory against a
large matrix multiplication bound by arithmetic, coalesced against strided access, the arithmetic intensity of the
three RAG stages from their real shapes, FP16 for prefill against decode, and a Roofline plot of the RAG stages. The
code demonstrates Principle #11 (saturate before you optimize), Principle #12 (measure bandwidth against the sustained
copy rate), Principle #13 (classify first, optimize second) and Principle #14 (Tensor Cores are conditional).

## Requirements

- Hardware: an NVIDIA GPU is required (a Colab T4 works). The Roofline plot uses the datasheet peaks of a T4, A100
  80GB or H100; enter the values for another GPU.
- Software: Python 3.11, PyTorch 2.14.1 (CUDA 13.0), transformers 5.20.2, sentence-transformers 6.2.0. The
  Nsight scripts need Nsight Compute (the reference run used 2025.4.1) and a Hugging Face token that can read the
  model.

## How to run

1. Open [`chapter05_companion.ipynb`](chapter05_companion.ipynb) in Google Colab, set *Runtime > Change runtime type
   > T4 GPU* and run the cells top to bottom. The notebook closes with five exercises.
2. Optional, measured roofs and the decode batch sweep (A100 or H100):

   ```bash
   cd chapter05
   python empirical_roofline.py --out roofline.json
   python decode_batch_step.py --model meta-llama/Llama-3.1-8B-Instruct --dtype bfloat16 --batch 32 --out b32.json
   ```

3. Optional, Nsight Compute counters (Table 5.9) of Gemma-2B-IT prefill and decode:

   ```bash
   ncu --profile-from-start off --set full -o rep python ncu_profile.py --regions regions.json
   python ncu_profile.py --count --regions regions_count.json
   python ncu_summarize.py raw.csv regions_ncu.json regions_count.json --csv out.csv --json out.json
   ncu --profile-from-start off --set full -o gate_proj_M32 python ncu_proj_gemm.py --proj gate_proj --batches 32
   ```

   The Nsight Systems and Nsight Compute commands of Code 5.4 run a script called `rag_decode.py`; the online
   resources show how to build it. Nsight reports record the process environment: keep tokens out of it and do not
   share the report files.

## What to predict first

- A device-to-device copy reaches a sustained bandwidth below the datasheet value; that sustained value is the
  memory roof to compare kernels with.
- The arithmetic intensity of a linear layer with M rows of activations is about 2MKN / [2(MK + KN + MN)] FLOP per
  byte in 16 bits, about M for small M, so batch-1 decode sits far left of the ridge point and prefill to its right.
- Decode time per step stays close to flat as the batch grows while the projections are below the ridge point, and
  rises once they cross it.
- FP16 Tensor Cores speed up the compute-bound prefill and do little for the memory-bound decode.

## Reference results

Measured roofs, median of five independent runs on Modal, PyTorch 2.14.1+cu130, 23 October 2026 (8192³ GEMM, 1 GiB
device-to-device copy; [`case_study/reference_results/x5_2026-10-23/master_tables.md`](../case_study/reference_results/x5_2026-10-23/master_tables.md)):

| Quantity | A100 80GB | H100 80GB | T4 |
|---|---|---|---|
| GEMM FP16 (TFLOP/s) | 283.3 | 747.8 | 20.1 (19.4–24.8) |
| Datasheet FP16 Tensor Core peak (TFLOP/s) | 312 | 989 | 65 |
| Copy bandwidth (GB/s) | 1,697 | 2,981 | 234 |
| Datasheet bandwidth (GB/s) | 2,039 | 3,350 | 320 |
| Gemma-2B decode, batch 1 (ms per step) | 16.46 (15.71–19.89) | 10.69 (9.88–15.73) | 25.99 (24.45–28.17) |
| Gemma-2B decode, batch 64 (ms per step) | 17.31 | 11.93 (9.72–16.13) | 60.92 (53.01–95.88) |
| Weight-read floor (ms per token) | 2.46 | 1.50 | 15.66 |

Empirical roofline on one NVIDIA H100 80GB HBM3 of a GPU cluster node, BF16 `torch.matmul` and FP32 copies, five
repeats in one process, PyTorch 2.14.1+cu130, 29 November 2026
([`results/empirical_roofline_h100_2026-11-29.json`](results/empirical_roofline_h100_2026-11-29.json)): copy 3,027
GB/s, BF16 GEMM 803 TFLOP/s, measured ridge 265 FLOP/byte against 295 from the datasheet.

Llama-3.1-8B-Instruct BF16 decode on the same kind of node, compiled forward (`mode="default"`), static KV cache,
512-token context, median of seven `generate()` calls per batch size, 29 November 2026
([`results/ridge_crossing_h100_2026-11-29/ridge_crossing_h100.json`](results/ridge_crossing_h100_2026-11-29/ridge_crossing_h100.json)):

| Batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|---|
| ms per step | 9.01 | 9.21 | 9.44 | 10.38 | 12.51 | 16.09 | 23.44 | 38.30 | 68.09 |
| tokens/s | 111 | 217 | 424 | 771 | 1,279 | 1,989 | 2,730 | 3,342 | 3,760 |

Batch 512 ran out of memory. Nsight Compute counters behind Table 5.9 (Gemma-2B-IT FP16, 512-token prompt, batch 1,
H100 80GB, Nsight Compute 2025.4.1, 29 November 2026) are in [`results/ncu_h100_2026-11-29.csv`](results/ncu_h100_2026-11-29.csv)
and [`results/ncu_h100_2026-11-29.json`](results/ncu_h100_2026-11-29.json).

## Files

| File | Contents |
|---|---|
| [`chapter05_companion.ipynb`](chapter05_companion.ipynb) | Bandwidth against compute, coalescing, arithmetic intensity, mixed precision, Roofline plot, five exercises |
| `empirical_roofline.py` | Measured memory and compute roofs (copy sweep, skinny and square GEMM sweeps) |
| `decode_batch_step.py` | Decode time per step against batch size, with kernel counts |
| `ncu_profile.py`, `ncu_summarize.py` | Nsight Compute target for the Gemma-2B-IT regions, and the summary of its report |
| `ncu_proj_gemm.py` | Nsight Compute counters of the projection GEMMs at M = batch |
| `results/empirical_roofline_h100_2026-11-29.json` | Empirical roofline on the H100, with pip freeze |
| `results/ridge_crossing_h100_2026-11-29/` | Decode batch sweep and projection GEMM counters, with pip freeze |
| `results/ncu_h100_2026-11-29.csv`, `.json` | Nsight Compute counters per kernel, and their summary by region, with pip freeze |

## Online resources

- [`online_resources.md`](online_resources.md): T4 hardware specifications, building the Code 5.4 profiling target,
  and the list of the eight hands-on exercises.
- [`knowledge_check_solutions.md`](knowledge_check_solutions.md): knowledge check answers.
- [`docs/principles.md`](../docs/principles.md): the book's 51 Performance Engineering Principles.
