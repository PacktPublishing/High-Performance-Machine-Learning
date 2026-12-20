# Chapter 6: Practical High-Performance Kernels with Triton

## What this lab shows

The notebook contains the chapter's Triton kernels (vector add, fused softmax, fused LayerNorm and RMSNorm, a fused
QuickGELU-plus-dropout kernel, a tiled matmul and an autotuned matmul), checks each one against a PyTorch reference
and times it with CUDA events. The code demonstrates Principle #15 (fuse to cut memory traffic), Principle #16 (use
the vendor library for plain matrix multiplication), Principle #17 (profile first, then fuse the bottleneck) and
Principle #18 (a kernel is not done until it matches a reference).

## Requirements

- Hardware: an NVIDIA GPU of compute capability 8.0 or newer (A100, H100). Triton lists compute capability 8.0 and
  newer as supported; the T4 (7.5) is below that line, and the notebook is tested only on 8.0 and newer. There is no
  CPU path except the interpreter used in the debugging section.
- Software: PyTorch 2.14.1 (CUDA 13.0 build) and Triton 3.8.0. The setup cell stops with an error when it finds a
  different PyTorch and Triton pair, unless you set `CH6_ALLOW_OTHER_STACK=1`.

## How to run

1. Install the pinned pair, then run [`chapter06_companion_2p14.ipynb`](chapter06_companion_2p14.ipynb) top to
   bottom on a GPU machine:

   ```bash
   pip install torch==2.14.1 triton==3.8.0 --index-url https://download.pytorch.org/whl/cu130
   ```

2. Optional, the measurements of the chapter in one script, and the Triton RMSNorm inside Gemma-2B decode:

   ```bash
   cd chapter06/scripts
   python ch6_measure_2p14.py steady   --out r1.json        # vector add, softmax, matmul, GROUP_SIZE_M
   python ch6_measure_2p14.py fused    --out f1.json        # RMSNorm, LayerNorm, QuickGELU + dropout
   python ch6_measure_2p14.py sweep    --out s1.json        # 48-shape softmax sweep, with torch.compile
   python ch6_measure_2p14.py autotune --mode cold --out a1.json
   python ch6_measure_2p14.py aggregate --out final.json r*.json a*.json
   python ch6_rmsnorm_compiled_decode.py --variant compile_triton --out r1_compile_triton.json
   ```

## What to predict first

- A fused memory-bound kernel (softmax, RMSNorm) approaches the copy bandwidth of the GPU once the tensor is large
  enough to fill the GPU, and loses to launch overhead on small tensors.
- On plain matrix multiplication, expect the Triton matmul to run slower than cuBLAS; a Triton matmul pays off when
  it fuses work that the library cannot express.
- The first call of an autotuned kernel costs orders of magnitude more than a steady-state call, because it compiles
  and times every configuration.
- Replacing a kernel that `torch.compile` already fuses with a custom one can make the compiled model slower.

## Reference results

Each kernel is checked against a plain PyTorch reference at a dtype-appropriate tolerance, most with
`torch.testing.assert_close` and the fused softmax with `torch.allclose`.


The chapter's measurements: one NVIDIA H100 80GB HBM3 (SXM, 700 W) on a GPU cluster node, PyTorch 2.14.1+cu130,
Triton 3.8.0, five processes per measurement, 24 November 2026
([`results/ch6_2p14_h100_2026-11-24.json`](results/ch6_2p14_h100_2026-11-24.json); the same measurements on an
H200 are in [`results/ch6_2p14_h200_2026-11-24.json`](results/ch6_2p14_h200_2026-11-24.json)).

| Kernel and size | Bandwidth (GB/s) | Share of the 3,350 GB/s datasheet value |
|---|---|---|
| Vector add, 1,000,003 elements (CUDA events, no benchmark helper) | 477.4 | 14% |
| Vector add, 89,478,485 elements (CUDA events, no benchmark helper) | 2,894.5 | 86% |

Gemma-2B-IT FP16 decode, 512-token prompt, 20 new tokens, with the 37 RMSNorm modules replaced by the Triton kernel,
one H100 80GB HBM3, PyTorch 2.14.1+cu130, Triton 3.8.0, transformers 5.20.2, median of five rounds, 29 November 2026
([`results/rmsnorm_in_compiled_decode_h100_2026-11-29.json`](results/rmsnorm_in_compiled_decode_h100_2026-11-29.json)):

| Variant | Decode (ms per token) |
|---|---|
| Eager | 8.99 |
| Eager, Triton RMSNorm | 8.70 |
| `torch.compile` | 3.88 |
| `torch.compile`, Triton RMSNorm | 4.17 |

Timings differ between GPUs and software releases.

## Files

| File | Contents |
|---|---|
| [`chapter06_companion_2p14.ipynb`](chapter06_companion_2p14.ipynb) | The chapter's kernels with correctness checks and timings, and Exercises 6.1 to 6.9 |
| `scripts/ch6_measure_2p14.py` | Every measured quantity of the chapter, by section |
| `scripts/ch6_gemma_decode_2p14.py` | One Gemma-2B decode step with and without the Triton RMSNorm |
| `scripts/ch6_rmsnorm_compiled_decode.py` | The Triton RMSNorm inside eager and compiled Gemma-2B decode |
| `scripts/matmul_sizes_2p14.py` | Triton matmul against cuBLAS at 1,024³, 2,048³ and 4,096³, and the autotuning first call |
| `results/ch6_2p14_h100_2026-11-24.json`, `results/ch6_2p14_h200_2026-11-24.json` | The chapter's measurements on the H100 and H200 |
| `results/rmsnorm_in_compiled_decode_h100_2026-11-29.json` | Triton RMSNorm inside Gemma-2B decode, with pip freeze |
| `scripts/matmul_sizes.py`, `results/matmul_sizes_2026-11-23.json`, `results/matmul_sizes_pcie_2026-11-23.json` | Matmul sizes on PyTorch 2.6.0 and Triton 3.2.0, A100-SXM4-80GB and A100 80GB PCIe (Modal, 23 November 2026) |
| `run_on_modal.py`, `run_on_modal_a100.py`, `confirm_softmax_wins_a100.py`, `sweep_softmax_shapes_a100.py`, `compute_figure_data.py`, `figure_data.json` | Modal drivers and figure data for the PyTorch 2.6.0 / Triton 3.2.0 stack; they load a notebook for that stack, which is not in this repository |

## Online resources

- [`online_resources.md`](online_resources.md): release details of the kernel languages around Triton, and enabling
  the CuTeDSL GEMM backend in TorchInductor.
- [`knowledge_check_solutions.md`](knowledge_check_solutions.md): knowledge check answers.
- [`docs/principles.md`](../docs/principles.md): the book's 51 Performance Engineering Principles.
