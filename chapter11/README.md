# Chapter 11: Navigating the Accelerator and Compiler Landscape

## What this lab shows

The case study runs the RAG generators, Gemma-2B-IT and Llama-3.1-8B-Instruct, on NVIDIA A100 and H100 GPUs and on
Google Cloud TPU v5e and v6e. For each configuration it measures prefill time, time per output token at batch size 1
and numerical agreement with an FP32 CPU reference, with PyTorch eager, `torch.compile`, vLLM 0.33.0 (BF16 and FP8
weights), TorchTPU and JAX. Separate experiments measure batch invariance in vLLM, ONNX Runtime against PyTorch, and
how DTensor and JAX place the collectives of a sharded matrix multiplication. The code demonstrates Principles #42 to
#46: compare accelerators on the roof that bounds the workload, treat the software stack as part of the hardware,
treat determinism as a requirement with a measured cost, keep a portable reference path, and establish numerical
parity before measuring speed.

## Requirements

- Hardware: NVIDIA A100 80GB and H100 80GB (Colab, Modal or a GPU cluster node); Colab TPU v5e-1 and v6e-1 runtimes;
  two GPUs for the DTensor half of Code 11.2; an L4 for the ONNX export on Modal. The MI300X rows in `amd/` are
  optional and not part of the measured case study.
- Software: vLLM 0.33.0, PyTorch 2.14, transformers 5.x, ONNX Runtime 1.32 (CUDA execution provider); JAX and
  TorchTPU on Colab TPU runtimes.
- Gated models (Gemma, Llama) need a Hugging Face token: on Modal a secret named `huggingface`, on Colab a Colab
  secret.

## How to run

```bash
cd chapter11
python jax_basics.py                                   # Code 11.1 on CPU, GPU or TPU
torchrun --nproc_per_node=2 sharding_compare.py torch  # Code 11.2, PyTorch DTensor half (2 GPUs)
python colab/gpu_reference_v3.py torch                 # GPU rows: eager and torch.compile, parity logits
python colab/gpu_reference_v3.py vllm                  # GPU rows: vLLM (install vllm==0.33.0 first; own process)
python colab/determinism_colab.py default              # batch invariance, VLLM_BATCH_INVARIANT=0
python colab/determinism_colab.py invariant            # batch invariance, VLLM_BATCH_INVARIANT=1
modal run h100/modal_h100_all.py                       # all H100 rows and the determinism experiment
modal run h100/modal_onnx_dtensor.py                   # ONNX Runtime IO binding and DTensor on 2 H100s
modal run onnx/export_and_run.py                       # Code 11.4: torch.export to ONNX, ONNX Runtime
python tpu/jax_gemma.py speed                          # JAX rows on a TPU (see tpu/run_jax.sh)
python parity/parity_200.py bf16 --model google/gemma-2b-it --tag gemma2b --out out/
```

On Colab, the notebooks in `colab/` and `tpu/` run the GPU rows, the TPU rows and a GPU check.

## What to predict first

- Batch-1 decode time is bounded below by the bytes of the weights divided by the memory bandwidth of the device
  that holds them; the stack that comes closest to that bound wins at batch 1.
- Eager PyTorch at batch 1 is limited by CPU-side overhead, so its time per token varies with the host more than with
  the accelerator.
- FP8 weights cut the weight bytes in half and change the outputs slightly: top-1 agreement with the BF16 model stays
  high but below 100%.
- Without batch-invariant kernels, the same temperature-0 request can return different completions under different
  load.

## Reference results

H100 80GB SXM on a GPU cluster node (2 x Intel Xeon Platinum 8468, 16 cores), vLLM 0.33.0, torch 2.14.0+cu130,
transformers 5.20.2, BF16 unless noted, median of three repeats in one session, 23 November 2026
([`results/cluster_h100_2026-11-23/`](results/cluster_h100_2026-11-23/)), the H100 rows of Tables 11.8 to 11.10:

| Model | Stack | Prefill, 512 tokens (ms) | Time per output token, batch 1 (ms) |
|---|---|---|---|
| Gemma-2B-IT | PyTorch eager | 12.39 | 11.55 |
| Gemma-2B-IT | `torch.compile` | 6.55 | 4.27 |
| Gemma-2B-IT | vLLM BF16 | – | 2.50 |
| Gemma-2B-IT | vLLM FP8 weights | – | 1.91 |
| Llama-3.1-8B-Instruct | PyTorch eager | 21.29 | 19.13 |
| Llama-3.1-8B-Instruct | `torch.compile` | 14.27 | 9.05 |
| Llama-3.1-8B-Instruct | vLLM BF16 | – | 6.48 |
| Llama-3.1-8B-Instruct | vLLM FP8 weights | – | 4.22 |

FP8 against BF16 top-1 agreement over 256 prompts, same kind of node, 29 November 2026: Gemma-2B 98.60%,
Llama-3.1-8B 98.87% ([`results/parity_200_h100_2026-11-29.json`](results/parity_200_h100_2026-11-29.json)).
Batch-1 compiled decode on an H200 against an H100, 29 November 2026: Llama-3.1-8B 1.21 times faster against 1.43 from
the bandwidth ratio, Gemma-2B 1.01 ([`results/h100_vs_h200_decode_2026-11-29.json`](results/h100_vs_h200_decode_2026-11-29.json)).

The GPU and TPU rows are medians of three repeats within one session, and decode times stayed within 4% of the median
on the GPUs. Between sessions and setups, the eager and `torch.compile` rows varied much more, because at batch size 1
they are limited by CPU-side overhead. With the same script, Gemma-2B eager on the H100 took 11.3 and 18.7 ms per
output token in two Modal sessions on different hosts, and 11.5 ms on a GPU cluster node with a known CPU; Chapter 8
reports 16.2 ms on the A100 for the FP16 model with 20 output tokens, against 25.2 ms in Table 11.8. The vLLM rows
agreed with Chapter 8 within 2% for Gemma-2B and 5% for Llama-3.1-8B. Expect the eager and compiled rows to differ
from the book by up to a factor of two and the vLLM rows by a few percent; compare the ordering of the stacks
and the ratio of each value to the bandwidth bound.

Result files (each records the GPU or TPU, the driver and the package versions):

| File | Platform and content |
|---|---|
| `results/colab_a100_r3_2026-11-15.json` | A100 80GB (Colab): both models, eager, `torch.compile`, vLLM; median of 3 |
| `results/colab_a100_run1_2026-11-15.json` | A100 80GB (Colab): one run of the same configurations |
| `results/colab_a100_determinism_2026-11-15.json` | A100: batch invariance, default and invariant mode |
| `results/modal_h100_2026-11-15*.json` | H100 80GB SXM (Modal): both models, all stacks, FP8, determinism |
| `results/modal_onnx_dtensor_2026-11-16_0109.json` | H100: ONNX Runtime timings with outputs on the host and on the GPU; DTensor collectives |
| `results/cluster_h100_2026-11-23/` | H100 80GB SXM, GPU cluster node (2 x Intel Xeon Platinum 8468, 16 cores): both models, eager, `torch.compile`, vLLM BF16 and FP8, median of 3, with logs. Source of the H100 rows in Tables 11.8 to 11.10 |
| `results/colab_tpu_v6e1_*.json`, `results/colab_tpu_v5e1_*.json` | TPU v6e and v5e (Colab): TorchTPU rows and repeats |
| `results/colab_tpu_v5e1_jax_2026-11-16.json` | TPU v5e: JAX rows and the precision comparison |
| `results/parity_200_h100_2026-11-29.json` | H100 80GB SXM, GPU cluster node, 29 November 2026: FP8 against BF16 top-1 agreement over 256 prompts (Gemma-2B 98.60%, Llama-3.1-8B 98.87%), reported with Table 11.10 |
| `results/table11_4_repeats_h100_2026-11-29.json` | H100 80GB SXM, GPU cluster node, 29 November 2026: three sessions per mode of the determinism experiment (Table 11.4 H100 rows) |
| `results/h100_vs_h200_decode_2026-11-29.json` | H100 80GB and H200, GPU cluster node, 29 November 2026: batch-1 compiled decode (Chapter 4 loop) of both models; Llama-3.1-8B 1.21 times faster on the H200 against 1.43 from the bandwidth ratio, Gemma-2B 1.01 |
| `results/cluster_jax_shard_2026-11-19.json` | JAX sharding check on 8 CPU devices: output sharding and the collectives in the compiled program |

## Files

| Script | What it does |
|---|---|
| `common.py` | Shared settings: prompts, prompt length, number of new tokens, environment record |
| `jax_basics.py` | Code 11.1: a two-layer MLP in JAX with `grad`, `vmap` and `jit` (CPU, GPU or TPU) |
| `sharding_compare.py` | Code 11.2: the same row-sharded weight in PyTorch DTensor (`torchrun`, 2 GPUs) and in JAX |
| `colab/gpu_reference_v3.py`, `colab/gpu_reference.py`, `colab/run_g4.sh` | GPU rows (eager, `torch.compile`, vLLM BF16 and FP8), median of repeats, top-1 agreement |
| `colab/determinism_colab.py` | Batch-invariance experiment: default and `VLLM_BATCH_INVARIANT=1` at 1, 16 and 64 concurrent requests |
| `colab/*.ipynb` | Colab notebooks for the GPU rows, the TPU rows and a GPU check |
| `h100/modal_h100_all.py` | All H100 rows and the determinism experiment on Modal in one command (`gpu="H100!"` pins the H100) |
| `h100/modal_onnx_dtensor.py` | ONNX Runtime with and without IO binding, and the DTensor check on 2 H100s |
| `h100/modal_jax_shard_check.py` | The JAX half of Code 11.2 on 8 simulated CPU devices |
| `h100/modal_reference.py` | Single-GPU H100 reference: PyTorch eager and `torch.compile` (`--which torch`), vLLM 0.33.0 (`--which vllm`) |
| `tpu/torchtpu_gemma.py` | Code 11.3: TPU rows with TorchTPU (`torch.compile(backend="tpu")`) |
| `tpu/jax_gemma.py`, `tpu/run_jax.sh` | JAX rows on a TPU with KerasHub |
| `onnx/export_and_run.py` | Code 11.4: `torch.export` to ONNX and ONNX Runtime with the CUDA execution provider |
| `parity/cpu_reference.py` | FP32 CPU reference: greedy tokens and teacher-forced logits |
| `parity/parity_200.py` | FP8 against BF16 top-1 agreement in vLLM over 256 prompts |
| `parity/compare_logits.py` | Code 11.5: KL divergence and top-1 agreement of a platform's logits with the reference |
| `determinism/run_determinism.py` | Stand-alone version of the batch-invariance experiment |
| `amd/bench_vllm.py`, `amd/mi300x_vllm.sh` | Optional MI300X rows with vLLM on ROCm (not part of the measured case study) |

## Online resources

- [`online_resources.md`](online_resources.md): knowledge check answers, hands-on exercises, selected accelerators,
  execution models, disaggregation by layer type, sources of nondeterminism, exchange formats and compilers,
  debugging tools by platform, number formats by hardware generation, Apple M5 and MLX, the Rubin weight-read bound,
  SRAM-based services, TensorFlow and TorchTPU status, the JAX and KerasHub workaround on Colab TPUs, the sample size
  of the JAX precision comparison, and the full reference list of the chapter, numbered as in the text.
- [`knowledge_check_solutions.md`](knowledge_check_solutions.md): knowledge check answers.
- [`docs/principles.md`](../docs/principles.md): the book's 51 Performance Engineering Principles.
