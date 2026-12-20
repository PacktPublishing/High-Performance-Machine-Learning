# Chapter 9: Model Compression: Quantization and Sparsity

## What this lab shows

The teaching scripts show how scales, zero points and their granularity set the quantization error, how SmoothQuant
moves activation outliers into the weights, how GPTQ rounds against the layer output, and how magnitude and Wanda
pruning differ in unstructured and 2:4 patterns. The case study quantizes and prunes the RAG generators (Gemma-2B-IT
and Llama-3.1-8B-Instruct), serves every variant with vLLM 0.32.0 on an A100 80GB (SXM4), an H100 and a T4, and
measures what each one changes in memory, speed, capacity and quality. The code demonstrates Principles #31 to #36:
compress the tensor that limits the workload, give each scale values of a similar range, measure output drift on your
own data, use the lowest precision that meets the quality target and runs natively, quantize the KV cache when its
bytes limit concurrency, and prune in a pattern the hardware executes faster.

## Requirements

- Hardware: the teaching scripts run on a CPU, except `sparse_gemm.py` (A100 or H100). The case study runs on Modal
  A100-SXM4-80GB, H100 80GB HBM3 and T4 GPUs; the scripts reject a PCIe A100 and retry.
- Software: vLLM 0.32.0 for serving and evaluation, llm-compressor 0.14 for building checkpoints, in separate images
  (they pin different torch, transformers and compressed-tensors versions; checkpoints move between them through the
  `hpml-ch09-ckpt` volume). `quant_basics.py` needs PyTorch.
- The Modal secret `huggingface` (a token that can read `google/gemma-2b-it` and `meta-llama/Llama-3.1-8B-Instruct`)
  and the Chapter 8 prompt volume (`modal run chapter08/modal_serving.py --studies single` builds it once).

## How to run

Teaching scripts:

```bash
python chapter09/decode_bytes.py
python chapter09/quant_basics.py           # needs PyTorch (CPU is fine)
python chapter09/smoothquant_demo.py
python chapter09/gptq_demo.py
python chapter09/prune24.py
python chapter09/sparse_gemm.py            # needs an A100 or H100
```

Case study on Modal, in order:

```bash
modal run chapter09/quantize.py                          # 1. build the compressed checkpoints (A100, about 2-3 h)
modal run chapter09/sparse_gemm.py                       # 2. 2:4 GEMM benchmark and the CPU listings
modal run chapter09/modal_quant.py --what quality        # 3. KL, SQuAD answers and lm-eval against the baseline, on the H100
modal run chapter09/modal_quant.py --what perf           # 4. memory, latency and capacity on all three GPUs
modal run chapter09/modal_quant.py --what prefill,long   # 5. prefill-heavy and long-context studies
modal run chapter09/modal_quant.py --what squad          # adds SQuAD scores to quality results that lack them
python chapter09/summarize_results.py                    # tables for the chapter
```

Single-GPU measurements outside Modal (see each script's docstring for the arguments):

```bash
python chapter09/gemma24_checkpoints.py build --variant sparse24_wanda --prompts prompts_single.jsonl --out DIR
python chapter09/llama24_checkpoints.py build --variant sparse24_sparsegpt --recipe fixed --prompts prompts_single.jsonl --out DIR
python chapter09/awq_calib_slice.py build --prompts prompts_single.jsonl --start 0 --n 128 --out ckpt_a
VLLM_LOGGING_LEVEL=DEBUG python chapter09/kv_scale_check.py --ckpt DIR --out kv.json
python chapter09/weight_bytes.py meta-llama/Llama-3.1-8B-Instruct /path/to/llama-w4a16_awq_rag --bw 3.35e12 --out bytes.json
```

What each variant is, and which GPU runs it, is listed at the top of `modal_quant.py`. Notes on the case study:

- vLLM 0.32 and llm-compressor 0.14 pin different torch, transformers and compressed-tensors versions, so they
  run in separate images; checkpoints move between them through the `hpml-ch09-ckpt` volume.
- vLLM 0.32 no longer serves 2:4 sparse checkpoints (removed in 0.19). Pruned models are saved as dense weights
  and evaluated for quality only; `sparse_gemm.py` measures the kernel speedup separately.
- FP8 weight-and-activation compute needs compute capability 8.9 or newer. On the A100 and T4, FP8 checkpoints
  run weight-only (FP8 weights, 16-bit math). `--kv-cache-dtype fp8` works on the H100 (FlashAttention-3) and
  the A100 (FlashInfer), and fails on the T4.
- Llama-3.1-8B does not fit on the 16 GB T4 in 16 bits; there it runs only quantized.
- Red Hat's W4A16 Llama checkpoint uses dynamic act-order (desc_act=True), which vLLM 0.32 rejects, so the W4A16
  speed runs use the chapter's own GPTQ checkpoint (`w4a16_gptq_rag`, static act-order).
- Gemma with an FP8 KV cache is not run on the H100: FlashAttention-3 accepts an FP8 KV cache only for BF16 models,
  and Gemma runs in FP16 throughout. On the T4 it fails at startup, which the perf study records.
- The two Llama FP8-KV variants, `fp8_dynamic_kv_scale1` and `fp8_dynamic_kv_cal`, come from the same FP8_DYNAMIC
  recipe and differ only in the KV scales (1.0 versus calibrated), so their comparison isolates the scales.
- Quality also scores each answer against the SQuAD reference answers of its question (answer contained in the
  first line, and token F1), paired with the 16-bit model on the same 200 held-out prompts, with flips.
- Every A100 result comes from the SXM4 card; the scripts reject a PCIe A100 and retry.

## What to predict first

- The weight-read part of batch-1 decode time falls in proportion to the weight bytes (half for 8 bits, a quarter
  for 4 bits) when the kernel converts the weights inside the multiply; the rest of the step time does not shrink.
- Weight-and-activation formats (FP8 W8A8, INT8 W8A8) speed up compute-bound prefill and large batches only where the
  Tensor Cores execute them natively (FP8 needs compute capability 8.9 or newer).
- An FP8 KV cache doubles the tokens the cache holds, which raises capacity only when KV memory limits the batch.
- 2:4 pruning without recovery training costs far more quality than 8-bit or 4-bit quantization.

## Reference results

Llama-3.1-8B-Instruct on one H100 80GB HBM3, vLLM 0.32.0, Modal, October 2026 (perf study;
[`results/summary.txt`](results/summary.txt)). Capacity is the highest rate of the sweep at which all three repeats
had at least 90% of requests within the Chapter 8 objectives.

| Variant | Weights (GiB) | KV cache (tokens) | TPOT p50, batch 1 (ms) | Capacity (req/s) |
|---|---|---|---|---|
| BF16 | 15.00 | 451,040 | 6.44 | 48 |
| FP8 W8A8 (`fp8_dynamic`) | 8.52 | 504,272 | 4.23 | 64 |
| INT8 W8A8 (`w8a8_int8`) | 8.52 | 504,320 | 4.39 | 64 |
| FP8 KV cache (`kv_fp8`) | 15.00 | 902,128 | 6.53 | 48 |
| INT4 W4A16 GPTQ (`w4a16_gptq_rag`) | 5.36 | 529,904 | 3.98 | 48 |

Quality of Llama-3.1-8B-Instruct variants against the BF16 model, 200 held-out RAG prompts for KL and top-1
agreement, H100, vLLM 0.32.0, Modal, October 2026 ([`results/quality_llama.json`](results/quality_llama.json)):

| Variant | KL mean | Top-1 agreement | GSM8K CoT | IFEval | WikiText perplexity |
|---|---|---|---|---|---|
| BF16 | 0.0000 | 1.000 | 0.850 | 0.745 | 9.01 |
| FP8 W8A8 (`fp8_dynamic`) | 0.0062 | 0.976 | 0.846 | 0.758 | 9.07 |
| INT8 W8A8 (`w8a8_int8`) | 0.0102 | 0.967 | 0.847 | 0.751 | 9.12 |
| INT4 W4A16 GPTQ (`w4a16_gptq_rag`) | 0.0287 | 0.947 | 0.826 | 0.706 | 9.55 |
| INT4 W4A16 AWQ (`w4a16_awq_rag`) | 0.0405 | 0.936 | 0.826 | 0.706 | 9.55 |
| 2:4 SparseGPT, no recovery training | 0.4083 | 0.803 | 0.099 | 0.251 | 25.29 |

Capacity of the 16-bit and FP8 W8A8 models on the H100, measured in three setups:

| Setup | Gemma-2B-IT FP16 | Gemma-2B-IT FP8 W8A8 | Llama-3.1-8B BF16 | Llama-3.1-8B FP8 W8A8 |
|---|---|---|---|---|
| Chapter 8 sweep, Modal, vLLM 0.32.0, October 2026 | 96 | – | 48 | – |
| Chapter 9 perf sweep, Modal, vLLM 0.32.0, 26 October 2026 | 128 | 128 | 48 | 64 |
| Both formats alternated in one session, three repeats, finer grid, GPU cluster node, vLLM 0.32.0, 29 November 2026 | at least 136 | at least 136 | 48 (52 failed one of three repeats) | 60 to 68 (64 failed one repeat, 68 passed all three) |

The last row is in [`results/capacity_interleaved_h100_2026-11-29/`](results/capacity_interleaved_h100_2026-11-29/).
Gemma-2B met the objectives for every request at every rate from 96 to 136 req/s in both formats, so that grid does
not separate the formats.

Further measurements on one H100 80GB HBM3 of a GPU cluster node, 29 November 2026:

- [`results/kv_scale_check_h100_2026-11-29/`](results/kv_scale_check_h100_2026-11-29/) (vLLM 0.32.0,
  `kv_scale_check.py`): vLLM loaded the calibrated FP8 KV scales of `fp8_dynamic_kv` in all 32 layers with the
  checkpoint's values.
- [`results/awq_calibration_slices_h100_2026-11-29/`](results/awq_calibration_slices_h100_2026-11-29/) (vLLM 0.32.0,
  `awq_calib_slice.py`): Llama-3.1-8B W4A16 AWQ from two different 128-prompt RAG slices gave KL 0.0406 and 0.0406
  and WikiText word perplexity 9.56 and 9.55, against 0.0405 and 9.549 for the 512-prompt build. Only RAG calibration
  data were used, so the dependence on the calibration domain is not measured.
- [`results/bytes_vs_tpot_h100_2026-11-29.json`](results/bytes_vs_tpot_h100_2026-11-29.json) (vLLM 0.33.0,
  `weight_bytes.py`): the weight reads were 69%, 56% and 33% of the batch-1 TPOT of Llama-3.1-8B in BF16, FP8 and
  INT4 AWQ (Machete kernel), and AWQ decoded at 4.23 ms per token against 4.30 ms for FP8.

## Files

| File | Contents |
|---|---|
| `quant_basics.py` | Scale and zero point; per-tensor, per-channel, per-group and per-token granularity; INT8, INT4 and FP8 error on a layer with outlier channels |
| `smoothquant_demo.py` | Moving activation outliers into the weights before W8A8 quantization |
| `gptq_demo.py` | GPTQ against round-to-nearest on one layer |
| `prune24.py` | Magnitude against Wanda pruning, unstructured against 2:4, on the same layer |
| `decode_bytes.py` | Bytes read per decode step and the batch-1 latency floor for each format and GPU |
| `sparse_gemm.py` | Dense against 2:4 sparse GEMM timing for Llama-3.1-8B's layer shapes |
| `quantize.py` | Builds the compressed checkpoints with llm-compressor on Modal |
| `modal_quant.py` | Quality, performance, prefill and long-context studies on Modal; the variants and their GPUs are listed at the top |
| `summarize_results.py` | Tables for the chapter |
| `gemma24_checkpoints.py`, `gemma24_eval.py` | Gemma-2B 2:4 builds, mask and embedding checks, perplexity and quality on one GPU |
| `llama24_checkpoints.py`, `llama24_eval.py` | Llama-3.1-8B 2:4 SparseGPT build with the output layer dense, mask checks and quality |
| `awq_calib_slice.py`, `kv_scale_check.py`, `weight_bytes.py` | AWQ calibration slices, FP8 KV scale loading, weight bytes against TPOT |
| `results/<gpu>_<model>.json`, `results/quality_<model>.json`, `results/reference_<model>.json`, `results/summary.txt` | Case-study results |
| `results/sparse_gemm_<gpu>.json`, `results/listings.json`, `results/build_info.json`, `results/T4_gemma.errors.json` | 2:4 GEMM timings, teaching-script listings, checkpoint build records, T4 startup errors |
| `results/gemma_24_checkpoints_2026-11-25.json`, `results/llama_24_checkpoints_2026-11-25.json` | 2:4 checkpoints with the output layer dense |
| `results/capacity_interleaved_h100_2026-11-29/`, `results/kv_scale_check_h100_2026-11-29/`, `results/awq_calibration_slices_h100_2026-11-29/` | H100 node measurements, with pip freezes |
| `results/bytes_vs_tpot_h100_2026-11-29.json` | Weight bytes against TPOT, with pip freeze |

## Online resources

- [`online_resources.md`](online_resources.md): GPTQ act-order and vLLM 0.32, FP8 KV cache backends in vLLM 0.32, 2:4
  sparsity support (October 2026), and 2:4 pruning and the output layer.
- [`knowledge_check_solutions.md`](knowledge_check_solutions.md): knowledge check answers.
- [`docs/principles.md`](../docs/principles.md): the book's 51 Performance Engineering Principles.
