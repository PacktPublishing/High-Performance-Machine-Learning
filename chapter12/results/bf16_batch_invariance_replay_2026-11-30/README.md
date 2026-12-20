# BF16 batch-invariance replay (2026-11-30)

Companion to `../batch_invariance_replay_2026-11-29/` (FP8 Qwen3-VL-8B, 19% identical answers in default mode and 20% with
`VLLM_BATCH_INVARIANT=1` at 0.5 tasks/s). Same 100 questions and the same recorded search results
(`replay_fixed_retrieval.py --exp E7 --record-from ../fixed_retrieval_replay_2026-11-29`), temperature 0, 20 warm-up tasks per server
session, two replays per arm at 0.5 tasks/s, agreement computed within each pair. One NVIDIA H100 80GB HBM3 (SXM),
driver 590.48.01, vLLM 0.33.0, torch 2.14.0+cu130, transformers 5.20.2 (`env/pip_freeze*.txt`).

File names carry `E7` because the client used E7's agent settings (parallel tools, E3 image budget). The server for B1 to B3
was configuration E4 (Qwen/Qwen3-VL-8B-Instruct @ 0c351dd0, BF16 weights, BF16 KV cache, E3 image budget) with E7's
`--gpu-memory-utilization=0.80`.

| Arm | Model | Flags | Identical answers | Wilson 95% |
|---|---|---|---|---|
| B1 | BF16, BF16 KV | default | 59/100 | 49.2-68.1 |
| B2 | BF16, BF16 KV | `VLLM_BATCH_INVARIANT=1`, `VLLM_USE_BREAKABLE_CUDAGRAPH=0` | 100/100 | 96.3-100 |
| B3 | BF16, BF16 KV | as B2, `--no-enable-prefix-caching --no-enable-chunked-prefill` | 100/100 | 96.3-100 |
| B4 | FP8, FP8 KV | not run: the B1 and B2 intervals do not overlap (rule fixed before the run) | | |

Cross-arm agreement (run a against run a): B1 vs B2 48%, B2 vs B3 46%. Each batch-invariant configuration repeats exactly,
and the two configurations produce different, equally repeatable answers.

First divergence in B1 (41 differing questions): final answer 33, tool-call argument 7, first model call 1; median first
differing token at index 54 of the call's output; 39 of the 41 issued the same search queries in both runs.

Task p50 at 0.5 tasks/s: B1 2.31 s and 2.23 s; B2 5.32 s and 4.93 s; B3 5.83 s and 5.84 s.

Startup lines (`env/server_b*_kernel_lines.txt`): attention FLASH_ATTN in all arms; in B2 and B3 FlashInfer is excluded
("batch invariance not supported") and BF16 matmuls run the Triton `matmul_kernel_persistent`; vision encoder FLASH_ATTN;
CUDA graphs FULL_AND_PIECEWISE; KV cache BF16 (`kv_cache_dtype=auto`). B1 and B2: prefix caching on, chunked prefill on with
max_num_batched_tokens 8,192. B3: both off, max_num_batched_tokens 32,768, with the warning "This model does not officially
support disabling chunked prefill".

`failed_breakable_cudagraph/`: B2 with the breakable CUDA graph runner on. `VLLM_BATCH_INVARIANT=1` auto-enables `VLLM_USE_BREAKABLE_CUDAGRAPH=1`
in vLLM 0.33.0 for this model; the engine died on the first loaded step ("Input tensor addresses changed between capture and
replay") and all 200 tasks failed. The FP8 run of 2026-11-29 had the breakable CUDA graph runner off, so B2 and B3 set
`VLLM_USE_BREAKABLE_CUDAGRAPH=0`.

Searches not matched exactly in the record (answered by position or last result): 37% of calls in every arm, against 24-33%
for the FP8 model, because the BF16 model writes different queries from the FP8 model that made the record.

GPU: SM clock 1,980 MHz under load, no power or thermal clock events (`env/gpu_trace*.csv`).
