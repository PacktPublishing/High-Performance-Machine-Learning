# Changes to the companion code and results

This file lists the changes to the companion code and the measured results while the book was written, from the
first draft to the delivery of the manuscript. Behaviour that changes after an edition goes to print is recorded in
[`CHANGES_SINCE_PUBLICATION.md`](CHANGES_SINCE_PUBLICATION.md), which keeps that separate purpose. The renamed
results paths are listed under 30 November 2026.

## February to August 2026

- 2026-02-11: Repository created.
- 2026-05-04: Chapter 2 notebook added.
- 2026-07-27: Companion notebooks for Chapters 1 to 5, with self-check assertions; Chapter 2 and 4 notebooks run outside Colab.
- 2026-08-10: Chapter 6 companion notebook (Triton kernels, PyTorch 2.6 and Triton 3.2); A100 run added on 2026-08-18.

## October 2026

- 2026-10-23: Case study (`case_study/`) measures the RAG pipeline on Modal A100 80GB, H100 and T4 in one command and checks the principles; the Chapter 2 lab uses BGE-M3.
- 2026-10-23: Reference results: two single runs (`run1`, `run2`) and five-repeat medians (`x5`). The `run1` "eager static cache" row was compiled by transformers' automatic compilation; `run2` splits the Chapter 4 decode variants.
- 2026-10-23: The H100 is pinned (`H100!`) because Modal may place an H100 request on an H200; each container's device is checked.
- 2026-10-23: One tested stack stated in every notebook and README (PyTorch 2.14.1, transformers 5.20.2, sentence-transformers 6.2.0).
- 2026-10-23: Chapter 7 notebook, helper modules and the two-GPU A10G results; drift check, releasing guide and `CHANGES_SINCE_PUBLICATION.md`.
- 2026-10-24: Chapter 8 companion code and serving case study (Gemma-2B-IT on A100 80GB, H100, T4; Llama-3.1-8B on A100 80GB and H100).
- 2026-10-24: Chapter 8 load generator: end of each stream timed correctly; all five serving results measured again with the corrected timing.
- 2026-10-25: Chapter 8 load studies run with prefix caching off; the earlier results with prefix caching on are kept in `chapter08/results/serving_studies_prefix_caching_on_2026-10-24/`.
- 2026-10-25: Chapter 8 requires the A100 SXM4 card and retries on a PCIe card; the Llama A100 studies were measured on the SXM4 card.
- 2026-10-25 to 2026-10-26: Chapter 9 teaching scripts and case study (quantization and 2:4 sparsity on three GPUs); W4A16 speed runs use the chapter's own GPTQ checkpoint; FP8 KV scales isolated; answers scored against SQuAD references.

## November 2026

- 2026-11-14: Root README lists Chapters 8 and 9.
- 2026-11-15 to 2026-11-23: Chapter 11 case study on A100 (Colab), H100 (Modal and a GPU cluster node) and TPU v5e and v6e (Colab). The H100 rows of Tables 11.8 to 11.10 come from the cluster node run of 23 November; the two Modal sessions are kept as results files.
- 2026-11-20 to 2026-11-23: Chapter 10 case study on H100 (GPU cluster), with T4 and A100 rows on Modal.
- 2026-11-19 to 2026-11-23: Chapter 12 case study on H100 (GPU cluster); E9 on L40S and A100 on Modal. The optional llm-d run on Kubernetes (`chapter12/k8s/`) was not run.
- 2026-11-23: Chapter 1 lab uses the 2,000 WikiText-2 passages of the case study; MiniLM timings on CPU and T4.
- 2026-11-23: Chapter 2 regression test uses the median of 20 queries and a 10% margin; checked on a Modal T4. On 2026-11-24 a parsing error for nvidia-smi values with decimals was fixed and the test was checked again; on 2026-11-25 it was redesigned to report NOISY when the baseline varies by more than half the margin.
- 2026-11-23: Chapter 4 `mode="reduce-overhead"` with a hand-compiled forward tested again on T4, A100 SXM and H100 with PyTorch 2.14.1 and 2.15.0 (`chapter04/results/reduce_overhead_static_cache_2026-11-23.json`).
- 2026-11-23: Chapter 6 matmul sizes on A100 SXM4 and A100 PCIe (PyTorch 2.6, Triton 3.2).
- 2026-11-23: Chapters 10 to 12: material moved out of the print chapters into the online resources.
- 2026-11-25: Chapter 6 notebook ported to PyTorch 2.14.1 and Triton 3.8.0, with H100 and H200 measurements of 2026-11-24; the PyTorch 2.6 / Triton 3.2 notebook was removed on 2026-11-27.
- 2026-11-25: Chapter 9 Gemma-2B 2:4 checkpoints rebuilt with the decoder projections as targets, because llm-compressor 0.14.0.1 had also pruned the tied output layer and embedding; the first builds had WikiText perplexities of 1.6 × 10⁶ (SparseGPT) and 8.9 × 10¹⁰ (Wanda).
- 2026-11-25: Chapter 9 Llama-3.1-8B 2:4 SparseGPT rebuilt with the output layer dense; the Table 9.11 row uses the rebuilt checkpoint.
- 2026-11-25: Chapter 12 reports GPU-seconds per task; prefill FLOPs counted on non-embedding parameters.
- 2026-11-25 to 2026-11-26: Chapter 3 Colab T4 measurements; Chapter 2 knowledge check answers; online resources sections with sources.
- 2026-11-28: Chapter 2 lab times decode without prefill in the Roofline cell.
- 2026-11-28: Online resources and knowledge check answers for every chapter; Chapter 10 capacity ablation.
- 2026-11-28: Prompt-builder comparison and the compiled request (`case_study/results/prompt_builder_and_compiled_request_2026-11-28.json`); Chapter 12 accuracy on the 842 unique questions and the E0s single-pass configuration.
- 2026-11-29: Online exercises for Chapters 4, 10 and 11.
- 2026-11-29: H100 measurements on a GPU cluster node: Chapter 1 index scaling, Chapter 3 DataLoader at steady state, Chapter 5 empirical roofline and Nsight Compute counters, Chapter 6 Triton RMSNorm in compiled decode, Chapter 7 8 x H100 strategies and all-reduce repeats, Chapter 8 serving repeats, Llama decode, draft speculation and KV capacity, Chapter 9 interleaved capacity, KV scales, AWQ calibration slices and weight bytes, Chapter 10 answer-only loss, answer metrics and three-seed forgetting, Chapter 11 parity on 256 prompts, determinism repeats and H100 against H200, Chapter 12 knee rates, fixed-retrieval replay, batch-invariance replay and energy per token.
- 2026-11-29: Chapter 9 capacity measured with both formats alternated in one session: Gemma-2B passed at every rate up to 136 req/s, against 96 req/s in the Chapter 8 sweep on Modal.
- 2026-11-29: Chapter 10 three-seed forgetting table: seed 0 of Llama-3.1-8B full fine-tuning was trained again with the same recipe, because the checkpoint of the first seed-0 run was no longer available. The unmerged-adapter serving rows were not measured again.
- 2026-11-29: Chapter 12 E7 replays: the fixed-retrieval session gave 41% identical answers at 0.5 tasks/s; a second session with recorded searches and no retriever process gave 19%.
- 2026-11-30: Chapter 12 BF16 batch-invariance replay (59% default, 100% batch-invariant).
- 2026-11-30: Chapter READMEs rewritten as labs in one structure; online material moved from the READMEs into `online_resources.md` (new files for Chapters 5, 6, 8 and 9); `CHANGES.md` added.
- 2026-11-30: Results folders and scripts renamed to describe the experiment:
  `chapter08/results/group2_2026-11-29/` -> `serving_repeats_h100_2026-11-29/` and `llama_decode_h100_2026-11-29/`;
  `chapter08/results/archive_2026-10-24/` -> `serving_studies_prefix_caching_on_2026-10-24/`;
  `chapter09/results/group2_2026-11-29/` -> `capacity_interleaved_h100_2026-11-29/`, `kv_scale_check_h100_2026-11-29/`, `awq_calibration_slices_h100_2026-11-29/`;
  `chapter09/{gemma,llama}24_rerun.py` -> `{gemma,llama}24_checkpoints.py`, with results `{gemma,llama}_24_checkpoints_2026-11-25.json`;
  `chapter10/results/group2_2026-11-29/` -> `answer_only_loss_h100_2026-11-29/` and `hotpot_answer_metrics_2026-11-29.json`;
  `chapter12/results/group1_2026-11-29/` -> `fixed_retrieval_replay_2026-11-29/` and `knee_rates_2026-11-29/`;
  `chapter12/results/review_followup_2026-11-28/` -> `unique_question_accuracy_2026-11-28/`;
  `case_study/modal_review_followup.py` -> `modal_prompt_builder_compiled_request.py`, with results `prompt_builder_and_compiled_request_2026-11-28.json`;
  `chapter04/scripts/reduce_overhead_retest.py` -> `reduce_overhead_static_cache.py`, with results `reduce_overhead_static_cache_2026-11-23.json`;
  `chapter11/h100/modal_ch11_fixups.py` -> `modal_onnx_dtensor.py`, with results `modal_onnx_dtensor_2026-11-16_0109.json`.
