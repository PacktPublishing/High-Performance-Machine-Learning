# Chapter 12: The Mature ML System

## What this lab shows

The case study builds the multimodal, agentic RAG system: Qwen3-VL-8B-Instruct served with vLLM 0.33.0 behind an
agent that retrieves from a BGE-M3 + FAISS text index and a ColQwen3 page-image index over the ViDoRe V3 corpora
(computer science, finance and HR). A cumulative ladder of experiments (E0 to E7) adds one serving optimization at a
time on H100 GPUs and measures goodput, latency, accuracy and GPU-seconds per completed task. E8 measures scale-out
with three routing policies, E9 the choice of GPU, R0 retrieval quality, R1 run-to-run variation and a vLLM version
regression gate, and R2 batch invariance. The code demonstrates Principles #47 to #51: account cost per completed task
at the latency objective, size prefill and decode capacity for their objectives, measure multi-step workloads by task
completion time, gate every change on pinned measurements, and evaluate an architecture by its measured cost.

## Requirements

| Item | Value |
|---|---|
| Hardware | NVIDIA H100 80GB HBM3 (SXM, 700 W), driver 590.48.01, on a GPU cluster with 8 H100 GPUs per node (NVLink 4 through NVSwitch). One H100 for vLLM; E0-E6 run the retriever on a second H100 of the same node; E7 shares one GPU; E8 uses 2 or 4 GPUs of one node |
| Software | vLLM 0.33.0 (R1 baseline: 0.32.0), torch 2.14.0+cu130, transformers 5.20.2 (serving) / 5.23.0 (retriever), FlagEmbedding, faiss-cpu, auto-round 0.16.1 |
| Generator | Qwen/Qwen3-VL-8B-Instruct @0c351dd0 (E0-E4); Qwen/Qwen3-VL-8B-Instruct-FP8 @9cdc6310 (E5 onward) |
| Retrievers | BAAI/bge-m3 + FAISS inner product (text); TomoroAI/tomoro-colqwen3-embed-4b @13517a29 (FP16) and tomoro-ai-colqwen3-embed-4b-awq @309474f5 (4-bit, E7), MaxSim on the GPU |
| Judge | Qwen/Qwen3-32B-FP8 @aa55da1e on its own H100, thinking mode off; used only when exact or numeric matching fails; both answer orders must agree |
| Corpus | ViDoRe V3 computer science, finance (English) and HR at pinned revisions: 5,412 pages, 842 English questions, graded qrels |
| Load | open-loop Poisson task arrivals; rates 0.5, 1, 2, 4, 8, 16 tasks/s in ascending order, stopping one rate above goodput; 600 s per rate after 60 s warm-up; 3 repeats per rate (E8: 1) |
| Objective | task completion time <= 20 s; goodput = highest rate at which >= 90% of tasks met it in all 3 repeats; table rows are medians of the 3 repeats at goodput |
| Cost | GPU-seconds per task = GPUs / goodput, at utilization 1.0 (E0-E6: two H100s; E7 and E9: one GPU). Cost per task at a price per GPU-hour = GPU-seconds per task x price / 3,600 (`cost.py`); see [GPU-seconds and cost per task](online_resources.md#gpu-seconds-and-cost-per-task-for-the-case-study) |

E9 ran the E7 configuration on an L40S and an A100 on Modal. The Kubernetes values in `k8s/` (llm-d 1.0) are an
optional setup that the reference results do not include.

## How to run

```bash
cd chapter12
python smoke_test.py                                   # checks the vLLM 0.33.0 features the experiments use
python build_corpus.py --out data/                     # pages/*.png, corpus.jsonl, queries.jsonl, license report
modal run indexing.py::build --data data/              # text and page indexes on the Modal volume hpml-ch12-index
modal deploy indexing.py                               # retrieval service (or set RETRIEVAL_URL for an HTTP service)
modal run indexing.py::eval_retrieval                  # R0: nDCG@10 and recall@5
modal deploy serve_vlm.py                              # vLLM server, one configuration per experiment
VLM_URL=... python loadgen_agent.py --exp E2 --gpu H100
VLM_URLS=url1,url2,url3,url4 python loadgen_agent.py --exp E8 --policy prefix
python regress.py results/candidate.json results/baseline.json
python report.py                                       # builds results/case_study.json
```

The experiments, load points and objectives are in `configs/experiments.yaml`. Single measurements:

```bash
VLM_URL=... RETRIEVAL_URL=... python unique_eval.py --exp E0s --concurrency 4 --out results/unique_question_accuracy/E0s_unique.jsonl
python replay_fixed_retrieval.py --exp E7 --questions 100 --out results/fixed_retrieval_replay_2026-11-29
python energy_per_token.py --config llama_bf16 --model meta-llama/Llama-3.1-8B-Instruct --dtype bfloat16 ...
```

Notes on the case study:

- Agent: the first model call of each task must be a tool call (`require_tool_first: true` in `configs/experiments.yaml`).
  Without it, Qwen3-VL-8B answered 46% of E2 tasks at step 0 without opening any document (accuracy 10.6% on those
  tasks). The tool list and the prompt are unchanged, so prefix reuse is not affected. E0 does not use the agent loop.
- The FP8 linear layers (E5 onward) JIT-compile FlashInfer kernels at start-up and need `nvcc` from a CUDA 13.0 toolkit.
- E7's page retriever is compiled with `torch.compile(dynamic=True)` and warmed up on 16 query lengths before serving;
  a static compile recompiled for each new query length and stalled requests.
- The 4-bit page model is loaded with the FP16 repository's model code, which supports transformers 5.x.
- The regression gate (R1) runs the full 842-question set at 4 tasks/s, 3 repeats per vLLM version.
- The judge runs with Qwen3's thinking mode off (`chat_template_kwargs: {enable_thinking: false}`); with thinking on,
  its 3-token reply never reached YES.
- Judge check: a second judge from another model family (google/gemma-3-27b-it) labelled 99 sampled E7 answers;
  agreement with the case study's verdicts 84.8% (Cohen's kappa 0.60), and 86.0% (kappa 0.72) on the
  answers that the first judge decided (`results/judge_agreement.json`). The author labelled the 15 answers where the
  two judges disagreed; with these labels, 89.9% of the case-study verdicts on the sample hold (92.0% of the "correct"
  verdicts and 83.3% of the "wrong" verdicts). Exact or numeric matching is the weaker part (87.8%, against 92.0% for
  the judge). The sample is half judged-correct and half judged-wrong, so these figures describe the verdicts, not task accuracy.

## What to predict first

- Task time of the agent is the sum of its steps; with a stable prompt prefix, most of each step's prompt is already
  in the prefix cache, so the prefix hit rate rises and the prefill cost per step falls.
- Goodput is set by the step that saturates first; lowering the image resolution and the weight and KV bytes raises
  it, and GPU-seconds per task fall in proportion.
- Prefix-aware routing keeps the hit rate of a single replica as replicas are added; round-robin lowers it.
- At temperature 0, load changes the batch composition, and without batch-invariant kernels it changes the
  arithmetic and some answers; requests sent one at a time repeat their answers more often.

## Reference results

Retrieval (R0, 842 questions, nDCG@10): text 48.3, page image 69.5, hybrid (reciprocal rank
fusion) 60.3, page image in 4 bits 69.3. Recall@5: 40.7, 60.2, 52.0, 60.1.

### The cumulative ladder (H100, median of 3 repeats at goodput)

| ID | Change | Accuracy (%) | Task time p50 / p95 (s) | Steps per task | Prefix hit rate (%) | Images per task | Goodput (tasks/s) | GPUs | GPU-seconds per task |
|---|---|---|---|---|---|---|---|---|---|
| E0 | Single pass: hybrid retrieval, top-3 pages to the model | 56.2 | 4.6 / 11.7 | 1.0 | 5 | 3.0 | 1 | 2 | 2.0 |
| E1 | Agent loop (unstable prompt prefix) | 44.0 | 4.4 / 11.2 | 4.0 | 1 | 1.9 | 1 | 2 | 2.0 |
| E2 | Stable prompt prefix | 45.7 | 4.9 / 11.5 | 4.0 | 61 | 1.8 | 2 | 2 | 1.0 |
| E3 | Image resolution limit (1,310,720 pixels) | 41.4 | 3.9 / 8.2 | 4.2 | 70 | 2.1 | 4 | 2 | 0.5 |
| E4 | Parallel tool calls | 41.6 | 3.9 / 8.2 | 4.2 | 71 | 2.1 | 4 | 2 | 0.5 |
| E5 | FP8 weights and FP8 KV cache | 43.3 | 8.2 / 17.3 | 4.2 | 72 | 2.0 | 8 | 2 | 0.25 |
| E6 | N-gram speculative decoding (two lowest rates) | 44.5 | 1.4 / 2.8 | 4.2 | 73 | 2.0 | 1 | 2 | 2.0 |
| E7 | 4-bit page retriever on the generator's GPU, compiled | 42.7 | 3.0 / 6.0 | 4.2 | 71 | 2.1 | 4 | 1 | 0.25 |

E6 was run at the two lowest rates only, so its goodput and GPU-seconds per task are not comparable with the other rows.

The goodputs are grid values. E3 and E7 at 6 tasks/s, three repeats each, 29 November 2026
([`results/knee_rates_2026-11-29/`](results/knee_rates_2026-11-29/)): E3 met the objective for 96.6, 97.0 and 98.6% of
tasks and E7 for 100% in all three repeats, so both reach at least 6 tasks/s and E7 uses at most 0.17 GPU-seconds per
task.

Single pass with the final serving changes (E0s: E0 with the E3 image budget, the E5 FP8 model and FP8 KV cache, and
the E7 colocated, compiled 4-bit retriever on one H100), each of the 842 questions once, concurrency 4, 28 November
2026 ([`results/unique_question_accuracy_2026-11-28/summary.json`](results/unique_question_accuracy_2026-11-28/summary.json)):

| Configuration | Accuracy, judge (%) | Wilson 95% | Exact match (%) | Task time p50 (s) | Model calls per task |
|---|---|---|---|---|---|
| E0 | 57.6 | 54.2–60.9 | 33.4 | 3.70 | 1.0 |
| E0s | 54.5 | 51.1–57.9 | 32.2 | 1.87 | 1.0 |
| E7 | 44.5 | 41.2–47.9 | 23.0 | 2.01 | 4.17 |

Paired differences on the judge verdicts: E0s − E0 −3.1 points (paired SE 1.2), E7 − E0s −10.0 points (paired SE 1.6).
E0s goodput on one H100: 2 tasks/s under the three-repeat rule; 3 tasks/s passed in the two repeats that ran within
the job's time limit.

### Scale-out and routing (E8, E7 configuration, one repeat)

| Replicas | Rate (tasks/s) | Policy | Prefix hit rate (%) | p95 task time (s) | Tasks within objective |
|---|---|---|---|---|---|
| 2 | 4 | round-robin | 60 | 4.2 | 100% |
| 2 | 4 | affinity | 71 | 3.9 | 100% |
| 2 | 4 | prefix | 74 | 3.8 | 100% |
| 2 | 8 | round-robin | 60 | 7.4 | 100% |
| 2 | 8 | affinity | 70 | 5.7 | 100% |
| 2 | 8 | prefix | 75 | 5.6 | 100% |
| 2 | 16 | round-robin | 48 | 415.5 | 8% |
| 2 | 16 | affinity | 46 | 325.1 | 1% |
| 2 | 16 | prefix | 66 | 74.0 | 13% |
| 4 | 8 | round-robin | 53 | 4.8 | 100% |
| 4 | 8 | affinity | 71 | 4.5 | 100% |
| 4 | 8 | prefix | 83 | 4.2 | 100% |
| 4 | 16 | round-robin | 53 | 34.8 | 68% |
| 4 | 16 | affinity | 71 | 30.0 | 69% |
| 4 | 16 | prefix | 82 | 33.1 | 70% |
| 4 | 32 | round-robin | 51 | 325.7 | 2% |
| 4 | 32 | affinity | 60 | 310.4 | 2% |
| 4 | 32 | prefix | 79 | 307.0 | 1% |

### Choosing the GPU (E9, E7 configuration)

| GPU | Goodput (tasks/s) | p50 / p95 at goodput (s) | GPU-seconds per task |
|---|---|---|---|
| NVIDIA L40S (48 GB) | 1 | 7.5 / 15.3 | 1.0 |
| NVIDIA A100-SXM4-80GB | 1 | 5.4 / 13.5 | 1.0 |
| NVIDIA H100 80GB HBM3 (SXM) | 4 | 3.0 / 6.0 | 0.25 |

The E7 setting `--gpu-memory-utilization=0.80` does not fit on one L40S next to the 4-bit retriever (36.2 of 47.4 GiB
free at vLLM start-up, 37.9 GiB requested), so the L40S row uses 0.70. L40S and A100: one repeat per rate (0.5, 1 and
2 tasks/s; at 2 tasks/s 8% and 53% of tasks met the objective); H100: three repeats (E7). Files: `results/e9_modal/`.

### Regression gate and batch invariance

| Test | Result |
|---|---|
| R1: run-to-run variation | coefficient of variation of p50 task time over 3 repeats: 1.5% |
| R1: vLLM 0.32.0 to 0.33.0, E7 at 4 tasks/s | PASS (p50 3.01 vs 2.99 s, p95 6.00 vs 5.79 s, accuracy 42.7 vs 41.6%) |
| R1: Chapter 8 benchmark (Llama-3.1-8B), 0.32.0 to 0.33.0 | goodput within 0.2% at every rate from 1 to 48 req/s |
| R2: `VLLM_BATCH_INVARIANT=1` on E7 | goodput change 0% (4 tasks/s in both); p50 at goodput +14%; identical answers across load 18.8% (17.9% without) |

Answers repeat between runs at 0.5 tasks/s in 53-59% of tasks for E2-E4 and in 20-26% from E5 on (FP8 weights and FP8
KV cache); R2 ran batch invariance on E7 only, where it left agreement unchanged. Replays of 100 E7 questions with the
search results fixed, one H100, vLLM 0.33.0:

| Replay session | Setup | Identical answers between two runs |
|---|---|---|
| 29 November 2026, retriever process running, retrieval service re-queried and fixed ([`results/fixed_retrieval_replay_2026-11-29/summary.json`](results/fixed_retrieval_replay_2026-11-29/summary.json), key `replay`) | FP8, default kernels, 0.5 tasks/s | 41% |
| same session | FP8, default kernels, one task at a time | 91% |
| same session | FP8, live retrieval service, 0.5 tasks/s | 19% |
| 29 November 2026, recorded searches, no retriever process ([`results/batch_invariance_replay_2026-11-29/`](results/batch_invariance_replay_2026-11-29/), `E7_divergence.json`) | FP8, default kernels, 0.5 tasks/s | 19% |
| same session | FP8, `VLLM_BATCH_INVARIANT=1`, 0.5 tasks/s | 20% |
| same session | FP8, `VLLM_BATCH_INVARIANT=1`, one task at a time | 91% |
| 30 November 2026, recorded searches ([`results/bf16_batch_invariance_replay_2026-11-30/`](results/bf16_batch_invariance_replay_2026-11-30/)) | BF16 weights and KV cache, default kernels, 0.5 tasks/s | 59% |
| same session | BF16, `VLLM_BATCH_INVARIANT=1`, 0.5 tasks/s | 100% |

The retrieval service was deterministic (130 of 130 recorded calls returned identical results). With
`VLLM_BATCH_INVARIANT=1` in the FP8 configuration, 20 of the 80 differing questions already differed in the first model
call; vLLM kept the FLASH_ATTN backend and replaced the BF16 matmuls with a Triton kernel, while the FP8 linear layers
ran the same block-scaled DeepGEMM kernel in both modes. The BF16 replay, where batch-invariant mode gave 100%
agreement, places the remaining load-dependent differences in the FP8 path. The two FP8 sessions at 0.5 tasks/s with
default kernels gave 41% and 19%.

## Files

| File | Purpose |
|---|---|
| `build_corpus.py` | Download ViDoRe V3 CS, Finance-EN and HR at run time; render pages; license report |
| `indexing.py` | BGE-M3 + FAISS text index, ColQwen3 page index, retrieval service (Modal, or HTTP when `RETRIEVAL_URL` is set), R0 evaluation |
| `serve_vlm.py` | vLLM 0.33.0 server for Qwen3-VL-8B-Instruct on Modal, one configuration per experiment |
| `configs/experiments.yaml` | The cumulative experiments E0–E9, R1, R2, load points, objectives |
| `agent.py`, `tools.json`, `system_prompt.txt` | Agent controller, tools, OpenTelemetry-named spans |
| `router.py`, `routed_client.py` | Round-robin, session-affinity and prefix-aware routing (E8) |
| `loadgen_agent.py` | Open-loop multi-turn load generator |
| `evaluate.py`, `metrics.py` | Exact/numeric match, then a position-swapped judge; nDCG and recall |
| `cost.py` | Cost per completed task |
| `regress.py` | The regression gate |
| `smoke_test.py` | Checks vLLM 0.33.0 features before any experiment |
| `report.py` | Builds results/case_study.json for the chapter |
| `k8s/` | Optional llm-d 1.0 values for the Kubernetes run |
| `retrieval_client.py` | HTTP client of the retrieval service |
| `unique_eval.py` | Accuracy on each of the 842 questions once, without a rate limit |
| `replay_fixed_retrieval.py`, `replay_divergence.py` | Replays with recorded search results, and the first point where two runs differ |
| `energy_per_token.py` | GPU board energy per output token from NVML |

| Path | Contents |
|---|---|
| `results/case_study.json` | all values above, in the schema of `report.py` |
| `results/E*_H100_single_<rate>_<repeat>.jsonl` | one line per task: arrival, task time, steps, tokens, cached tokens, images, answer |
| `results/*.judged.json` | per-task accuracy verdicts at goodput |
| `results/E8_*`, `results/R1_*`, `results/R2.json`, `results/R0*.json` | scale-out, regression gate, batch invariance, retrieval |
| `results/e9_modal/`, `results/E9.json` | GPU choice (L40S and A100 on Modal) |
| `results/judge_agreement.json` | second-judge and human check of the verdicts |
| `results/fixed_retrieval_replay_2026-11-29/` | E7 replay with fixed retrieval (`summary.json`, key `replay`; per-task records; pip freezes) |
| `results/knee_rates_2026-11-29/` | E3 and E7 at 6 tasks/s, three repeats (`summary.json`, key `knees`; per-task records; pip freezes) |
| `results/unique_question_accuracy_2026-11-28/` | accuracy on the 842 unique questions for E0, E0s and E7, and the E0s goodput (`summary.json`, per-question verdicts in `*_unique_verdicts.jsonl`) |
| `results/bf16_batch_invariance_replay_2026-11-30/` | E7 replay with BF16 weights and a BF16 KV cache, default and batch-invariant (see its README) |
| `results/batch_invariance_replay_2026-11-29/` | E7 replay with recorded retrieval, default and `VLLM_BATCH_INVARIANT=1`, every model call logged (`E7_divergence.json`) |
| `results/energy_per_token_h100_2026-11-29.json` | GPU board energy per output token (NVML) for Gemma-2B and Llama-3.1-8B in vLLM 0.33.0 on one H100 (`energy_per_token.py`) |

Traces (`*_trace.jsonl`) are not in the repository.

## Online resources

- [`online_resources.md`](online_resources.md): final quiz answers, energy per output token and the replay
  measurements, cluster serving frameworks, failure modes of a multi-replica service, architecture choices and their
  effect on inference cost, GPU-seconds and cost per task, the H100 price trend, the status of the OpenTelemetry GenAI
  conventions, serving-framework notes, disaggregated prefill and batch invariance in vLLM 0.33.0, and the full
  reference list of the chapter, numbered as in the text.
- [`k8s/`](k8s/README.md): the routing comparison on Kubernetes with llm-d 1.0 and four vLLM pods. llm-d replaces the
  case study's router with its precise prefix-cache scorer and adds flow control and autoscaling.
- [`knowledge_check_solutions.md`](knowledge_check_solutions.md): final quiz answers.
- [`docs/principles.md`](../docs/principles.md): the book's 51 Performance Engineering Principles.
