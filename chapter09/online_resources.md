# Chapter 9 online resources

Model Compression: Quantization and Sparsity

This document collects material that the print chapter refers to. Reference numbers in brackets are those of the
chapter's reference list. The items that cite case-study results describe vLLM 0.32.0 and llm-compressor 0.14 on the
A100 80GB (SXM4), H100 and T4 of Chapter 8, and the 2:4 checkpoints and the comparison of pruning criteria measured on
one H100 80GB on 25 November 2026. The knowledge check answers are in
[`knowledge_check_solutions.md`](knowledge_check_solutions.md).

## GPTQ act-order and vLLM 0.32

The original GPTQ act-order (desc_act=True) reorders the group scales and slows the kernels. vLLM 0.32 rejects
checkpoints that use it and accepts the static act-order variant that llm-compressor produces. For this reason the
case study builds its own W4A16 checkpoints with llm-compressor in place of Red Hat's published W4A16 checkpoint.

## FP8 KV cache backends in vLLM 0.32

In vLLM 0.32 the cache format is chosen with --kv-cache-dtype, and what it does depends on the GPU [40]:

- H100: fp8 runs on the FlashAttention-3 backend, which also quantizes the query and computes attention in FP8.
  The cache is halved and the attention arithmetic runs at the FP8 rate.
- A100: FlashAttention-2 does not accept an FP8 cache, so vLLM uses the FlashInfer backend, which stores K and V in
  FP8 and converts them to 16 bits inside the kernel. The cache is halved; the attention arithmetic stays in 16 bits.
- T4: no attention backend in vLLM 0.32 accepts an FP8 cache on compute capability 7.5, and the server fails at
  startup with an error that suggests --kv-cache-dtype float16 (recorded in
  [`results/T4_gemma.errors.json`](results/T4_gemma.errors.json)).

## 2:4 sparsity support history (as of the case-study runs, October 2026)

- vLLM removed its 2:4 kernels in 2026: Sparse-Marlin after version 0.15 and CUTLASS after 0.18 [51]. vLLM 0.32
  refuses checkpoints with a sparsity configuration [52].
- torchao removed its sparsity module in August 2026 and kept FP8 2:4 tensors in its quantization workflows
  [53][54].
- PyTorch keeps torch.sparse.to_sparse_semi_structured, which runs a pruned 16-bit or INT8 weight with cuSPARSELt
  or CUTLASS (`sparse_gemm.py` in this folder uses it). In PyTorch 2.14.1 the CUTLASS backend supports only compute
  capability 8.x.
- TensorRT-LLM's TensorRT engine backend offered 2:4 weight sparsity through the `--weight_sparsity` option of
  `trtllm-build` ([TensorRT-LLM 0.21.0 documentation](https://nvidia.github.io/TensorRT-LLM/0.21.0/commands/trtllm-build.html)).
  That backend has since been removed, and PyTorch is the only execution backend
  ([TensorRT-LLM migration guide](https://nvidia.github.io/TensorRT-LLM/latest/legacy/tensorrt-backend-removal.html)).
- On the B300, the sparse FP4 rate is 1.33 times the dense rate [55].

## 2:4 pruning and the output layer

Gemma-2B shares its output projection (`lm_head`) with its input embedding. llm-compressor 0.14.0.1, called with
`targets=["Linear"]` and `ignore=["lm_head"]`, also pruned `lm_head` to 2:4, so half of the values of every token
embedding were zero. The case study lists the seven decoder projections as the targets, which keeps the embedding and
the output layer dense, as the Wanda and SparseGPT papers prune. WikiText word perplexity of Gemma-2B-IT 2:4 builds
(dense FP16 model: 28.5):

| Criterion | Output layer and embedding pruned (FP16 evaluation, Modal, October 2026) | Output layer and embedding pruned (BF16 evaluation, H100, 25 November 2026) | Decoder projections only (H100, 25 November 2026) |
|---|---|---|---|
| Magnitude | 1,275 | – | 1,276 |
| SparseGPT | 6.6 × 10⁵ | 1.6 × 10⁶ | 45.0 |
| Wanda | 1.7 × 10¹¹ | 8.9 × 10¹⁰ | 91.5 |

BF16 and FP16 evaluation of the same checkpoints gave the same perplexity (dense 28.61 and 28.54, magnitude 1,286 and
1,278), and the largest activation (2,024 to 2,352) stayed far below the FP16 maximum of 65,504. Script:
[`gemma24_checkpoints.py`](gemma24_checkpoints.py); results:
[`results/gemma_24_checkpoints_2026-11-25.json`](results/gemma_24_checkpoints_2026-11-25.json).

Llama-3.1-8B-Instruct SparseGPT 2:4 with the output layer pruned lost 74.8 GSM8K points against the BF16 model; with
the output layer dense it lost 73.8 points. The 2:4 row of Table 9.11 is the checkpoint with the output layer dense,
measured on 25 November 2026 on one H100 80GB with vLLM 0.32.0, with the same prompts, tasks and BF16 baseline. Between
the two checkpoints every task changed by less than two of the paired standard errors in Table 9.11. Script:
[`llama24_checkpoints.py`](llama24_checkpoints.py); results:
[`results/llama_24_checkpoints_2026-11-25.json`](results/llama_24_checkpoints_2026-11-25.json).
