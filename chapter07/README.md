# Chapter 7: Scaling Out: Choosing a Distributed Training Strategy

## What this lab shows

The notebook reproduces the chapter's quantitative results in two kinds of cell: analytical cells that compute the
chapter's models on any machine (the memory wall, the cost of an all-reduce, pipeline bubbles, tensor-parallel and
mixture-of-experts arithmetic), and measured cells that report DDP and FSDP runs on two GPUs. Two scripts measure DDP,
ZeRO-2 and FSDP and the all-reduce on one 8-GPU node. The code demonstrates Principles #19 to #23: budget training
memory, estimate communication from the bytes each collective moves, shard redundant state before splitting the
model, put the most communication-heavy parallelism on the fastest interconnect, and choose among the strategies that
fit by step time and exposed communication.

## Requirements

- Hardware: the analytical cells run on a CPU. The measured cells need two GPUs (reference: two NVIDIA A10G, 24 GB
  each, PCIe, no NVLink, on Modal). `strategies_train.py` and `allreduce_sweep.py` need 8 GPUs (reference: one node
  with 8 NVIDIA H100 80GB HBM3 SXM GPUs connected through NVSwitch).
- Software: Python 3.11, PyTorch 2.14.1 (CUDA 13.0); NCCL 2.30.7 on the 8-GPU node. FSDP2
  (`torch.distributed.fsdp.fully_shard`) needs PyTorch 2.6 or later.

## How to run

1. Open [`chapter07_companion.ipynb`](chapter07_companion.ipynb) and run the analytical cells on any runtime. They
   import `mem_wall`, `comm_cost`, `bubble`, `tp_mlp` and `moe_routing`, which must sit next to the notebook.
2. Two-GPU studies, with `torchrun` or on Modal:

   ```bash
   cd chapter07
   torchrun --standalone --nproc_per_node=2 ddp_train.py --steps 60 --warmup 15 --batch-size 32 --d-model 1024
   torchrun --standalone --nproc_per_node=2 ddp_train.py --steps 60 --warmup 15 --batch-size 64 --d-model 4096
   torchrun --standalone --nproc_per_node=2 fsdp_train.py --steps 50 --warmup 15
   torchrun --standalone --nproc_per_node=2 fsdp_train.py --steps 50 --warmup 15 --checkpoint
   modal run modal_run.py                        # analytics on CPU, then both studies on 2 GPUs
   ```

   Use `--nproc_per_node=1` for the one-GPU baselines.
3. Eight-GPU studies (Table 7.9 and the all-reduce sweep):

   ```bash
   torchrun --standalone --nproc_per_node 8 strategies_train.py --model 3b --strategy fsdp --checkpoint --out r.json
   torchrun --standalone --nproc_per_node 8 allreduce_sweep.py --label default_r1 --out ar.json
   ```

## What to predict first

- Mixed-precision Adam training holds about 16 bytes of model state per parameter; sharding it across N GPUs brings
  the floor to about 16/N bytes per parameter per GPU, with activations on top.
- A ring all-reduce moves about 2(N − 1)/N times the gradient bytes per GPU, so its time is those bytes divided by
  the link bandwidth plus a latency term per step (the α–β model).
- The pipeline bubble fraction falls as the number of microbatches grows relative to the number of stages.
- Data-parallel scaling across two PCIe GPUs without NVLink is limited by the gradient all-reduce for a small model,
  and more so for a large one whose gradients take longer to send than its compute takes.

## Reference results

Two NVIDIA A10G GPUs on Modal (PCIe, no NVLink), one run per configuration
([`results/modal_results_2xa10g.txt`](results/modal_results_2xa10g.txt); the file does not record the date or the
software versions):

| Study | 1 GPU | 2 GPUs |
|---|---|---|
| DDP, small model (d_model 1,024), aggregate samples/s | 11,377.9 | 11,752.0 |
| DDP, large model (d_model 4,096), aggregate samples/s | 1,788.9 | 1,570.7 |
| FSDP, 407.0M parameters, peak allocated per GPU, no checkpointing (modeled 16/N state 3.26 GB) | – | 7.10 GB |
| FSDP, 407.0M parameters, peak allocated per GPU, activation checkpointing | – | 4.32 GB |

On a node with NVLink, DDP scales further than on the two PCIe A10Gs; the chapter explains why the interconnect sets
the ceiling.

Table 7.9 rows on one node with 8 NVIDIA H100 80GB HBM3 SXM GPUs (NVSwitch), PyTorch 2.14.1+cu130, NCCL 2.30.7,
median of three repeats (range), 29 November 2026
([`results/nvlink_8xh100_2026-11-29/summary.json`](results/nvlink_8xh100_2026-11-29/summary.json)), Llama-3.2-3B
architecture, sequence length 2,048:

| Strategy | Checkpointing | Step (ms) | MFU | Peak allocated (GB) | Exposed communication (ms) |
|---|---|---|---|---|---|
| DDP | No | out of memory in 3 of 3 repeats | – | – | – |
| ZeRO-2 | No | 241 (241–242) | 36.7% | 32.8 | 7.7 (6.6–9.1) |
| FSDP | No | 256 (256–256) | 34.6% | 27.3 | 9.8 (8.7–10.9) |
| DDP | Yes | 389 (388–390) | 22.8% | 66.9 | 13.9 (12.6–15.3) |
| ZeRO-2 | Yes | 295 (294–295) | 30.1% | 18.4 | 10.1 (10.0–12.4) |
| FSDP | Yes | 310 (310–311) | 28.5% | 13.0 | 13.1 (11.8–16.2) |

All-reduce bus bandwidth of FP16 tensors over 8 GPUs, the same node, three default repeats
([`results/allreduce_repeats_8xh100_2026-11-29.json`](results/allreduce_repeats_8xh100_2026-11-29.json)), next to
the single run of Figure 7.8 (Modal, 8 x H100 80GB HBM3, NCCL 2.30.7, 23 October 2026,
[`case_study/reference_results/x5_2026-10-23/master_tables.md`](../case_study/reference_results/x5_2026-10-23/master_tables.md)):

| Message size | Cluster node, median (range) of 3, GB/s | Modal, 1 run, GB/s |
|---|---|---|
| 1 MiB | 47.0 (45.0–48.8) | 62.0 |
| 16 MiB | 246.3 (244.8–247.6) | 247.3 |
| 1 GiB | 467.8 (467.4–468.0) | 469.1 |

## Files

| File | Contents |
|---|---|
| [`chapter07_companion.ipynb`](chapter07_companion.ipynb) | Analytical and measured cells of the chapter |
| `mem_wall.py` | Bytes per parameter for four training regimes; replicated and sharded model state; minimum GPU count |
| `comm_cost.py` | Ring all-reduce and parameter-server volume, alpha-beta time, bus bandwidth |
| `bubble.py` | Pipeline bubble fraction (plain and interleaved 1F1B) and the microbatches needed for a target |
| `tp_mlp.py` | Megatron column-then-row split of the MLP, checked against the unsplit layer |
| `moe_routing.py` | Top-1 routing, per-expert load and capacity-factor dropping |
| `ddp_train.py` | DDP scaling study (throughput, peak memory, gradient check across ranks) |
| `fsdp_train.py` | FSDP2 peak memory against the 16/N floor, with and without activation checkpointing |
| `modal_run.py` | Runs the analytics and both studies on a two-GPU Modal container and writes `modal_results.txt` |
| `strategies_train.py` | DDP, ZeRO-2 (FSDP2, `reshard_after_forward=False`) and FSDP on Llama-3.2-1B and -3B architectures: step time, MFU, peak memory, NCCL and exposed communication time |
| `allreduce_sweep.py` | All-reduce bus bandwidth from 1 MiB to 1 GiB with NCCL's algorithm choice logged, default and forced Ring or NVLS |
| `results/modal_results_2xa10g.txt` | Output of the two-GPU studies |
| `results/nvlink_8xh100_2026-11-29/` | Table 7.9 runs: `summary.json`, `predictions.json` (written before the runs), `topo.txt`, pip freeze |
| `results/allreduce_repeats_8xh100_2026-11-29.json` | All-reduce sweep, three repeats, with NCCL's algorithm choice |

## Online resources

- [`online_resources.md`](online_resources.md): full results of the 8 x H100 runs (Llama-3.2-1B and -3B, NCCL kernel
  time, repeat ranges), the all-reduce algorithm choice by message size, the PyTorch API history of DeviceMesh and
  `fully_shard`, and NVLink bandwidth by GPU generation.
- [`knowledge_check_solutions.md`](knowledge_check_solutions.md): knowledge check answers.
- [`docs/principles.md`](../docs/principles.md): the book's 51 Performance Engineering Principles.
