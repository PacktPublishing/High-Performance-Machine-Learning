# Chapter 7 online resources

Scaling Out: Choosing a Distributed Training Strategy

This document collects the online resources that the print chapter refers to: the full results of the 8 x H100 runs, the all-reduce algorithm choice by message size, and API and hardware notes. Knowledge check answers are in [`knowledge_check_solutions.md`](knowledge_check_solutions.md).

## DDP, ZeRO-2 and FSDP on one 8 x H100 node

Table 7.9 of the chapter prints the Llama-3.2-3B rows. This table adds Llama-3.2-1B, the range of the three repeats and the NCCL kernel time. Setup: one GPU cluster node with 8 NVIDIA H100 80GB HBM3 SXM GPUs, every pair connected through NVSwitch (NV18, [`topo.txt`](results/nvlink_8xh100_2026-11-29/topo.txt)), PyTorch 2.14.1+cu130, NCCL 2.30.7, transformers 5.20.2, 29 November 2026. Script: [`strategies_train.py`](strategies_train.py). Llama-3.2 architectures with random weights, synthetic token ids, sequence length 2,048, 2 sequences per GPU (global batch 16), FP32 master weights and AdamW states, BF16 compute and BF16 gradient communication. DDP uses `bf16_compress_hook`; ZeRO-2 is FSDP2 with `reshard_after_forward=False`; FSDP is FSDP2 with its default. Step time is the median of 50 steps after 10 warm-up steps; each value is the median of three repeats (range in parentheses). MFU is against 989 TFLOP/s per GPU. The memory model (in parentheses after the peak) and the modelled transfer time were written before the runs ([`predictions.json`](results/nvlink_8xh100_2026-11-29/predictions.json)). Exposed communication is NCCL kernel time on rank 0 not overlapped by any compute kernel, from a 3-step profiler trace.

| Model | Strategy | Checkpointing | Step (ms) | Tokens/s | MFU | Peak allocated, GB (model) | NCCL kernels, ms per step (modelled transfer) | Exposed communication, ms (range) |
|---|---|---|---|---|---|---|---|---|
| Llama-3.2-1B | DDP | No | 139 (139–139) | 236,180 | 24.5% | 39.6 (27.5) | 31.2 (4.8) | 6.3 (6.1–6.6) |
| Llama-3.2-1B | ZeRO-2 | No | 105 (104–105) | 311,695 | 32.4% | 17.9 (12.4) | 35.7 (4.8) | 11.2 (9.3–11.5) |
| Llama-3.2-1B | FSDP | No | 112 (112–113) | 291,760 | 30.3% | 16.1 (10.2) | 49.8 (7.2) | 10.6 (9.1–13.8) |
| Llama-3.2-3B | DDP | No | Out of memory in 3 of 3 repeats (75.3 GiB allocated when the next 1.96 GiB allocation failed) | | | – (66.5) | – (12.5) | |
| Llama-3.2-3B | ZeRO-2 | No | 241 (241–242) | 135,741 | 36.7% | 32.8 (27.2) | 53.1 (12.5) | 7.7 (6.6–9.1) |
| Llama-3.2-3B | FSDP | No | 256 (256–256) | 127,878 | 34.6% | 27.3 (21.6) | 84.3 (18.7) | 9.8 (8.7–10.9) |
| Llama-3.2-3B | DDP | Yes | 389 (388–390) | 84,222 | 22.8% | 66.9 (55.7) | 95.8 (12.5) | 13.9 (12.6–15.3) |
| Llama-3.2-3B | ZeRO-2 | Yes | 295 (294–295) | 111,238 | 30.1% | 18.4 (16.3) | 68.8 (12.5) | 10.1 (10.0–12.4) |
| Llama-3.2-3B | FSDP | Yes | 310 (310–311) | 105,564 | 28.5% | 13.0 (10.7) | 100.1 (18.7) | 13.1 (11.8–16.2) |

Notes from the run ([`summary.json`](results/nvlink_8xh100_2026-11-29/summary.json), key `notes`):

- Llama-3.2-3B is the largest model tried that all three strategies fit with activation checkpointing. Under DDP, Llama-3.1-8B would need 128 GB of model state per GPU (16 bytes per parameter).
- The memory model counts 16 bytes per parameter of model state, divided as in Table 7.2, plus activations and logits. The measured peaks exceed it by 2.1 to 12.1 GB; they include FP32 copies of the logits over the 128,256-token vocabulary, autocast copies and allocator overhead.
- DDP keeps FP32 parameters and runs under autocast, so its kernels include casts that the FSDP paths, which compute on BF16 parameter copies, do not run.
- The NCCL kernels run concurrently with the compute kernels, so their duration (31 to 100 ms per step) exceeds the modelled transfer time (4.8 to 18.7 ms); the exposed part is 6.3 to 13.9 ms per step.

## All-reduce algorithm choice, three repeats

The same node, all-reduce of FP16 tensors over 8 GPUs, 5 warm-up and 20 timed operations per size, bus bandwidth = algorithm bandwidth x 2(P − 1)/P. Three default runs in separate processes, then one run each with `NCCL_ALGO=Ring` and `NCCL_ALGO=NVLS`; NCCL's choice is read from `NCCL_DEBUG=INFO` with `NCCL_DEBUG_SUBSYS=INIT,TUNING,COLL`. Script: [`allreduce_sweep.py`](allreduce_sweep.py); results: [`allreduce_repeats_8xh100_2026-11-29.json`](results/allreduce_repeats_8xh100_2026-11-29.json). NVLS is NCCL's NVLink SHARP algorithm, which performs the reduction inside the NVSwitch. The last column is the single run of Figure 7.8 (Modal 8 x H100 80GB HBM3, NCCL 2.30.7, 23 October 2026).

| Message size | Bus bandwidth, GB/s, median (range) of 3 | NCCL choice (all 3 repeats) | Ring forced | NVLS forced | Figure 7.8 run, Modal, 23 October 2026 |
|---|---|---|---|---|---|
| 1 MiB | 47.0 (45.0–48.8) | RING / LL | 47.2 | 29.0 | 62.0 |
| 4 MiB | 137.6 (110.0–138.9) | NVLS / SIMPLE | 131.6 | 141.0 | 108.7 |
| 16 MiB | 246.3 (244.8–247.6) | NVLS / SIMPLE | 228.6 | 247.4 | 247.3 |
| 64 MiB | 361.7 (361.7–361.8) | NVLS / SIMPLE | 324.1 | 361.8 | 363.4 |
| 256 MiB | 433.2 (433.0–433.2) | NVLS / SIMPLE | 349.6 | 431.6 | 433.9 |
| 1 GiB | 467.8 (467.4–468.0) | NVLS / SIMPLE | 361.4 | 467.5 | 469.1 |

From 4 MiB up, NCCL selected NVLS in every repeat, and at 1 GiB it reached 467.4 to 468.0 GB/s against 361.4 GB/s with the ring forced, so the bus bandwidth above the 450 GB/s link figure comes from the reduction in the switch. At 1 MiB NCCL used a ring with the LL protocol and reached 45.0 to 48.8 GB/s, below the 62.0 GB/s of the Figure 7.8 run on another node.

## PyTorch API history for DeviceMesh and fully_shard

The tensor-parallel and sharded-data-parallel APIs used in Chapter 7 reached their current form over several
releases: DeviceMesh arrived as a beta feature in PyTorch 2.2, and the per-module `fully_shard` API is importable from
`torch.distributed.fsdp` from PyTorch 2.6 onward (in 2.4 and 2.5 it was a prototype under
`torch.distributed._composable.fsdp`). On an older release the imports fail or only the older
`FullyShardedDataParallel` wrapper exists, and the code needs adjusting. The chapter was tested with PyTorch 2.14.1.

## NVLink bandwidth by GPU generation

NVIDIA lists 900 GB/s of bidirectional NVLink bandwidth per GPU for H100 (fourth-generation NVLink), 1.8 TB/s for
Blackwell, and 3.6 TB/s for Rubin (NVIDIA, "NVLink and NVSwitch", https://www.nvidia.com/en-us/data-center/nvlink/).
Check the NVIDIA page for the current generation.
