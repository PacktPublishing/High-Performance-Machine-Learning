# Chapter 8: High-Performance Inference and Serving

## What this lab shows

The analytical scripts compute the quantities that size a serving deployment: KV cache bytes per token, the
bookkeeping of a paged KV cache, attention computed tile by tile, the expected gain of speculative decoding and the
prefill and decode pools of a disaggregated deployment. The case study serves the RAG generator (Gemma-2B-IT, FP16)
with vLLM under open-loop load on an A100 80GB, an H100 and a T4, and Llama-3.1-8B-Instruct (BF16) on the A100 and
H100, where the KV cache limits the batch. The code demonstrates Principles #24 to #29: report throughput with its
latency (goodput), schedule at the iteration level with a token budget, size a deployment by its KV cache, allocate
the KV cache in blocks and reuse prefixes, compare memory traffic with its minimum, and use speculative decoding when
decode is memory-bound and enough draft tokens are accepted to pay for drafting and verification.

## Requirements

- Hardware: the analytical scripts run on a CPU. The case study needs an NVIDIA GPU; the reference runs used Modal
  A100-SXM4-80GB, H100 80GB HBM3 and T4 GPUs, and one H100 80GB HBM3 of a GPU cluster node.
- Software: vLLM 0.32.0 in its own image for the case study (vLLM pins its own PyTorch build; set `CH08_VLLM` to try
  another version and record it with your results). The draft-model speculation and Little's-law scripts used vLLM
  0.33.0. `tiled_attention.py` needs PyTorch.
- A Modal secret named `huggingface` whose token can read `google/gemma-2b-it` and `meta-llama/Llama-3.1-8B-Instruct`.

## How to run

```bash
# analytical scripts
python chapter08/paged_kv.py
python chapter08/spec_math.py
python chapter08/pd_size.py
python chapter08/tiled_attention.py                     # needs PyTorch (CPU is fine)
python chapter08/kv_calc.py google/gemma-2b-it --weight-gb 5.0

# case study on Modal
modal run chapter08/modal_serving.py                    # all GPUs and models, all studies
modal run chapter08/modal_serving.py --gpus T4 --models gemma --studies single,sweep
python chapter08/summarize_results.py                   # tables and results/sweep.png
```

On your own GPU, build the workload once and point the load generator at a running server. The load studies repeat
prompts, so prefix caching is off, as in the reference runs:

```bash
python chapter08/build_prompts.py --out-dir data --num 1000
vllm serve google/gemma-2b-it --dtype float16 --max-model-len 2048 --no-enable-prefix-caching
python chapter08/loadgen.py --model google/gemma-2b-it --prompts data/prompts_single.jsonl \
    --rate 4 --num 200 --max-tokens 128 --slo-ttft-ms 500 --slo-tpot-ms 50
```

Single-server measurements on one GPU (each script starts its own vLLM server):

```bash
python chapter08/decode_eager_compiled.py --variant eager --prompts prompts_single.jsonl --out r1_eager.json
python chapter08/draft_speculation.py --prompts prompts_single.jsonl --out draft_speculation.json --raw raw/
python chapter08/kv_littles_law.py --prompts prompts_single.jsonl --out kv_littles_law.json --raw raw/
```

[`chapter08_companion.ipynb`](chapter08_companion.ipynb) walks through the analytical models and the measured
results; `python chapter08/build_companion_nb.py` regenerates it.

## What to predict first

- KV bytes per token = 2 x layers x KV heads x head dimension x bytes per value; the requests a GPU can hold are the
  memory left after the weights divided by the KV bytes of one request.
- Time per output token at low load is close to the weight bytes divided by the memory bandwidth.
- Goodput rises with the offered load until a TTFT or TPOT objective fails, then falls; the knee comes earlier for a
  model whose KV cache fills the memory first.
- Prefix caching shortens the TTFT of a follow-up turn by the prefill of the shared prefix.
- Speculative decoding lowers TPOT at low load in proportion to the accepted draft tokens, and gains less or loses
  throughput as the batch grows.

## Reference results

Case study, vLLM 0.32.0 on Modal, October 2026, prefix caching off in the load studies, objectives TTFT ≤ 500 ms and
TPOT ≤ 50 ms, 128 output tokens (`results/<gpu>_<model>.json`, tables in
[`results/summary.txt`](results/summary.txt)). Capacity is the highest rate at which all three repeats near the knee
had at least 90% of requests within both objectives.

| GPU | Model | TTFT p50, 1 request (ms) | TPOT p50, 1 request (ms) | Capacity (req/s) | Follow-up TTFT p50, prefix caching on / off (ms) | n-gram draft acceptance |
|---|---|---|---|---|---|---|
| A100 80GB (SXM4) | Gemma-2B-IT FP16 | 26 | 4.34 | 48 | 18 / 27 | 0.49 |
| A100 80GB (SXM4) | Llama-3.1-8B BF16 | 54 | 10.81 | 12 | 36 / 70 | 0.15 |
| H100 80GB HBM3 | Gemma-2B-IT FP16 | 16 | 2.45 | 96 | 11 / 14 | 0.49 |
| H100 80GB HBM3 | Llama-3.1-8B BF16 | 22 | 6.22 | 48 | 21 / 30 | 0.14 |
| T4 | Gemma-2B-IT FP16 | 180 | 21.99 | 100% within objectives at 2 req/s, 41.9% at 4 req/s (sweep, one run) | 92 / 296 | 0.49 |

The same studies with prefix caching on in the load studies (Modal, 24 October 2026) are in
[`results/serving_studies_prefix_caching_on_2026-10-24/`](results/serving_studies_prefix_caching_on_2026-10-24/).

One H100 80GB HBM3 of a GPU cluster node, vLLM 0.32.0, 29 November 2026:

- [`results/serving_repeats_h100_2026-11-29/serving_features_repeats_h100.json`](results/serving_repeats_h100_2026-11-29/serving_features_repeats_h100.json):
  three repeats of the H100 column of Table 8.8 (prefix caching, token budget, n-gram speculation). Every run met
  both objectives for every request, and each effect larger than the range of the repeats kept its direction. With
  the end-of-sequence token honoured (`loadgen.py --honor-eos`), n-gram speculation on Gemma-2B accepted 6% of drafted
  tokens and raised the TPOT p50 from 2.42 to 2.97 ms; the Gemma speculation gain of Table 8.8 depends on
  `ignore_eos`, which every load study of the chapter uses.
- [`results/serving_repeats_h100_2026-11-29/client_cpu_h100.json`](results/serving_repeats_h100_2026-11-29/client_cpu_h100.json):
  the load generator used 0.17 to 0.38 of one CPU core at 48 to 112 req/s, with a median send lag of 0.2 to 0.5 ms;
  pinning it to two cores (`taskset`) changed no outcome. Gemma-2B met the objectives for every request at 112 req/s.
- [`results/llama_decode_h100_2026-11-29/llama_decode_eager_compiled_h100.json`](results/llama_decode_h100_2026-11-29/llama_decode_eager_compiled_h100.json):
  Llama-3.1-8B BF16 single-request decode in Hugging Face transformers (`decode_eager_compiled.py`, 502-token prompt,
  128 tokens, five runs): 15.8 ms per token eager and 8.8 ms with `torch.compile` and a static cache, the H100 values
  of Table 8.5. With `mode="reduce-overhead"` all five runs exited after Inductor logged "skipping cudagraphs due to
  mutated inputs".

With vLLM 0.33.0 on the same kind of node, 29 November 2026:
[`results/draft_speculation_h100_2026-11-29.json`](results/draft_speculation_h100_2026-11-29.json) (Llama-3.2-1B
drafting for Llama-3.1-8B, γ = 1, 2, 4, 8; best γ 2 at 1.47x batch-1 TPOT speedup, γ 8 at 0.78x) and
[`results/kv_littles_law_h100_2026-11-29.json`](results/kv_littles_law_h100_2026-11-29.json) (452,240 KV tokens
against 452,280 from 131,072 bytes per token; Little's law 140.6 against 139.9 requests in flight at 48 req/s).

Measurements of the same quantities in different setups, October and November 2026:

| Quantity | Measured values | Why they differ |
|---|---|---|
| Eager and `torch.compile` time per output token at batch size 1 (Table 8.5) | Gemma-2B eager on an A100 80GB: 16.2 ms (FP16, 20 output tokens, Modal) and 25.2 ms (BF16, 128 output tokens, Colab Pro, Chapter 11). On an H100: 11.3 and 18.7 ms in two Modal sessions with the same script | Limited by CPU-side overhead: host CPU, PyTorch and transformers versions, data type and timing harness all change it |
| vLLM time per output token at low load | Within 2% (Gemma-2B) and 5% (Llama-3.1-8B) between Chapters 8 and 11 | Close to the weight-read floor, so set mainly by memory bandwidth |
| Capacity and goodput under load | The A100 ran at 1,245 to 1,320 MHz against its 1,410 MHz boost clock during the load sweeps | Depends on the GPU's power limit and clock under sustained load |

Compare the ordering of the stacks and each value's ratio to the weight-read floor. Record the GPU, driver, host CPU
and package versions with every result (the scripts in this folder do), and repeat each measurement at least three
times before comparing it with the book.

## Files

| File | Contents |
|---|---|
| [`chapter08_companion.ipynb`](chapter08_companion.ipynb), `build_companion_nb.py` | Companion notebook and the script that generates it |
| `kv_calc.py` | KV bytes per token from a model config; tokens that fit in the memory left after the weights |
| `paged_kv.py` | Teaching model of a paged KV cache manager (no tensors, runs anywhere) |
| `tiled_attention.py` | Online-softmax attention and split-KV decoding, checked against the reference |
| `pd_size.py` | Prefill and decode pool sizes for a workload from the Roofline step time and KV capacity |
| `spec_math.py` | Speculative decoding: expected tokens per pass and speedup against acceptance rate and draft length |
| `build_prompts.py` | The RAG serving workload (1,000 distinct SQuAD questions, BGE-M3 + FAISS top-5 over the Chapter 2 corpus), a follow-up turn for each, and 4,096-token long-context prompts |
| `loadgen.py` | Open-loop Poisson load generator for OpenAI-compatible servers; TTFT, ITL, TPOT, E2E percentiles and goodput |
| `modal_serving.py` | Runs the case-study studies on Modal, one fresh `vllm serve` per configuration; writes `results/<gpu>_<model>.json` |
| `summarize_results.py` | Prints the case-study tables and plots the load sweep |
| `decode_eager_compiled.py` | Eager and compiled single-request decode in transformers |
| `draft_speculation.py`, `kv_littles_law.py`, `vllm_probe.py` | Draft-model speculation and KV capacity measurements, and their shared vLLM server helpers |
| `results/<gpu>_<model>.json`, `results/summary.txt`, `results/sweep.png` | Case-study results |
| `results/serving_studies_prefix_caching_on_2026-10-24/` | Case-study results with prefix caching on in the load studies |
| `results/serving_repeats_h100_2026-11-29/` | Repeats of the Table 8.8 studies and the client CPU check, with pip freeze |
| `results/llama_decode_h100_2026-11-29/` | Llama-3.1-8B eager and compiled decode, with pip freeze |
| `results/draft_speculation_h100_2026-11-29.json`, `results/kv_littles_law_h100_2026-11-29.json` | Draft-model speculation and KV capacity, with pip freezes |

## Online resources

- [`online_resources.md`](online_resources.md): open-source LLM serving engines (October 2026).
- [`knowledge_check_solutions.md`](knowledge_check_solutions.md): knowledge check answers.
- [`docs/principles.md`](../docs/principles.md): the book's 51 Performance Engineering Principles.
