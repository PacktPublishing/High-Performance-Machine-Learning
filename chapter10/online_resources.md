# Chapter 10 online resources

Efficient Model Adaptation and Maintenance

This document collects the online resources that the print chapter refers to: the answers to the knowledge check, the hands-on exercises and the references cited in the chapter, numbered as in the text. It also holds the tables that the print chapter refers to online. The measured results of the case study are in the [chapter README](README.md#reference-results).

## Knowledge check answers

The same answers are in [`knowledge_check_solutions.md`](knowledge_check_solutions.md).

Section names refer to the chapter.

### Question 1

Using 16 bytes per parameter for full fine-tuning, 2 bytes per frozen parameter and 16 bytes per adapter parameter
for LoRA, estimate the static training memory of a 3B-parameter model with a rank-16 adapter of 15 million
parameters. Which method fits on a 24 GB GPU?

**Answer.** Full fine-tuning: 3 × 10⁹ × 16 bytes = 48 GB. LoRA: 3 × 10⁹ × 2 bytes + 15 × 10⁶ × 16 bytes =
6 GB + 0.24 GB, about 6.2 GB. LoRA fits on a 24 GB GPU with room for activations; full fine-tuning does not fit.

**Explanation.** The counts are those of Code 10.1 and Principle #38; activations come on top of each figure
(*Memory of full fine-tuning*, *Low-rank adaptation*).

### Question 2

Why does a LoRA training step with gradient checkpointing cost about three quarters of the FLOPs of a full
fine-tuning step? Which extra work does QLoRA add, and how would you measure its cost on your GPU?

**Answer.** Per token, the forward pass costs 2N FLOPs, checkpointing recomputes it (2N), and the backward pass costs
2N for the gradients with respect to the inputs plus, when the weights are trained, 2N for the gradients with
respect to the weights. Full fine-tuning totals 8N; LoRA skips the weight gradients of the frozen base and totals
6N, three quarters. QLoRA dequantizes each block of 4-bit base weights to BF16 in every forward and backward pass.
Time a short run of LoRA and QLoRA on your GPU with your library version and compare tokens per second.

**Explanation.** *Estimating the time of a fine-tuning run*, Code 10.3, and Principle #38. In the case study QLoRA
processed 1.8% to 4.4% more tokens per second than LoRA (bitsandbytes 0.50.2, with paged 8-bit AdamW against LoRA's
fused AdamW), so the cost of dequantization depends on the GPU and the library version.

### Question 3

A merged adapter and an unmerged adapter produce the same outputs. When would you serve the adapter unmerged, and
what would you measure before deciding?

**Answer.** Serve unmerged when many adapters share one base model, for example one per customer, language or task,
so that one copy of the base weights serves all of them. Measure TPOT, capacity and TTFT at capacity with the engine
version you deploy, with the number of distinct adapters per batch that your traffic produces.

**Explanation.** In Table 10.13 (vLLM 0.33.0, H100) the merged adapter matched the base model (6.45 against 6.47 ms
TPOT, and at least 64 requests per second, a lower bound set by the benchmark client), one unmerged adapter raised TPOT
by 22% and lowered the measured capacity to 48, and 16 distinct
adapters per batch lowered capacity to 24 (*Serving fine-tuned adapters*, *Results: serving the adapters*,
Principle #39).

### Question 4

Why can token-level distillation transfer knowledge from Llama-3.1-8B to Llama-3.2-1B but not to Gemma-2B? Which
form of distillation works for the second pair?

**Answer.** Token-level distillation matches the student's distribution to the teacher's logits over the student's
vocabulary, which needs a shared tokenizer; Llama-3.1-8B and Llama-3.2-1B share a 128,256-token vocabulary, and Llama
and Gemma do not. For Gemma-2B only the teacher's generated text can be transferred: sequence-level, black-box
distillation, in which the student is fine-tuned on the teacher's outputs.

**Explanation.** *Knowledge distillation* and *Distillation methods for LLMs*; the case study trains Gemma-2B on the
teacher's text only.

### Question 5

A company's internal documents change every week, and users complain that the RAG assistant answers in the wrong
format. Which update would you apply to each problem, and what would your release gate measure?

**Answer.** Put the changing documents in the retrieval index, re-indexed each week, and fix the format with a
prompt change or, if that is not enough, a LoRA adapter trained on examples in the required format. The release gate
measures target quality as a paired difference with the current model, forgetting on a fixed suite of tasks outside
the target domain together with the KL divergence on a fixed prompt set, serving performance (TTFT, TPOT and
capacity under the load test of Chapter 8), and stores the data version, configuration and results for
reproducibility.

**Explanation.** New facts belong in the retrieval index and new behaviors in the weights (Principle #41, *New facts
and new behaviors*); in the case study an adapter trained on articles answered 2.5% of questions about them
closed-book, against 79.0% for the base model with the articles retrieved. The gate is described in *Release gates*.

## Exercises

### Exercise 10.1: LoRA and QLoRA memory

**Goal:** Compare the static training memory of Code 10.1 with the peak memory of short LoRA and QLoRA runs on your own GPU (*Memory of full fine-tuning*, *QLoRA and 4-bit base weights*, Principle #38).

**What to run:** `python train_memory.py` from `chapter10/` on a CPU. Then, in the training environment of the chapter's technical requirements, with `CH10_VOL` set to a local directory:

```bash
cd chapter10
python prep_data.py --skip-probe
python train_peft.py --model gemma-2b --method lora --max-steps 100
python train_peft.py --model gemma-2b --method qlora --max-steps 100
```

Gemma-2B runs on a 16 GB GPU such as the Colab T4, where `train_peft.py` trains in FP16. Llama-3.1-8B (`--model llama-3.1-8b`) needs a 40 GB or 80 GB GPU for LoRA; compare your QLoRA prediction with the memory of your GPU before you run it. On Modal, `modal run chapter10/modal_app.py::train --model gemma-2b --method qlora --gpu T4 --extra "--max-steps 100"` runs the same QLoRA step count on a T4.

**Predict first:** For your model and rank, write down the static memory of each method from the counts in Code 10.1: 16 bytes per parameter for full fine-tuning; 2 bytes per frozen parameter plus 16 per adapter parameter for LoRA; 4.127/8 bytes per linear-layer parameter, 2 per embedding parameter and 16 per adapter parameter for QLoRA. Add the activation memory that Table 10.10 implies for 1,024-token sequences with gradient checkpointing, the gap between the measured peak and the static count on the H100.

**Measure:** Read `peak_mem_gb` and `tokens_per_s` from `$CH10_VOL/runs/<run>/train_metrics.json`, and record the GPU name and the package versions. Run each configuration twice, and once more with `--max-len 512`, to see the run-to-run spread and the part of the peak that scales with the sequence length.

**Check:** The measured peak minus your static count is the activation memory, and it should fall with `--max-len`. A peak below the static count points to a precision that differs from the count's assumption, as in the Gemma-2B full fine-tuning row of Table 10.10; on the T4, `train_peft.py` keeps the trainable weights in FP32 under FP16 mixed precision. Compare the ratio of QLoRA to LoRA throughput with Table 10.10: in the case study QLoRA was slightly faster with bitsandbytes 0.50.2, and the ratio depends on the GPU and the library version.

### Exercise 10.2: Rank and learning-rate sweep

**Goal:** Measure how the rank, the scaling rule and the learning rate change the target accuracy and the drift from the base model (*Rank, scaling, target modules and learning rate*, Table 10.2, and the rank sweep in the online resources of `chapter10/README.md`).

**What to run:** `train_peft.py` on Gemma-2B with LoRA at ranks 4, 16 and 64 (`--rank`), each at learning rates 5e-5, 1e-4 and 2e-4 (`--lr`), and with `--rslora` at ranks 16 and 64. `--max-examples 5000 --epochs 1` lowers the cost of each run. The default run name contains the model, method, rank, `rs` and seed, so pass `--run` with a name that includes the learning rate. Evaluate each adapter in the serving environment with `python eval_quality.py --model gemma-2b --run <run> --task hotpot --limit 1000` and with `--task kl`, which reads the RAG prompts given by `--rag-prompts`. A 16 GB GPU holds each Gemma-2B LoRA run. On Modal, `modal run chapter10/modal_app.py::train --model gemma-2b --method lora --rank 64 --extra "--lr 1e-4 --rslora"` runs one configuration.

**Predict first:** Compute the adapter size at each rank from r(d + k) parameters per adapted layer (Code 10.1) at 2 bytes per parameter. `train_peft.py` sets α = 2r, so the α / r factor is 2 at every rank and the rsLoRA factor α / √r is 2√r: write down that factor for each rsLoRA run, and predict the rank and learning rate at which rsLoRA stops training. From the studies cited in the chapter, predict how far the learning rate with the highest exact match moves with the rank under α / r scaling.

**Measure:** For each run, record HotpotQA exact match with its paired standard error against the base model, the KL divergence from the base model, the final training loss in the trainer's log, and the adapter file size. Repeat the two configurations with the highest exact match with `--seed 1` and `--seed 2`.

**Check:** Compare the trends with the learning-rate and rank-sweep tables in `chapter10/README.md`. A difference between two configurations smaller than the paired standard error (about 1.6 points in the rank sweep) or the seed standard deviation is not resolved by the sweep. If rsLoRA diverges at a high rank, rerun it at a lower learning rate before you compare it with α / r scaling, because the case study shows that rsLoRA at high rank needs its own learning-rate sweep.

### Exercise 10.3: Serving several adapters with vLLM

**Goal:** Measure the serving cost of unmerged adapters against a merged adapter, and check that merging leaves the answers unchanged (*Serving fine-tuned adapters*, Principle #39, Table 10.13).

**What to run:** Merge a trained adapter in the training environment, then benchmark and evaluate in the serving environment (vLLM 0.33.0), from `chapter10/`:

```bash
python merge_adapter.py --model llama-3.1-8b --run <run>
python serve_bench.py --model llama-3.1-8b --mode base
python serve_bench.py --model llama-3.1-8b --mode merged --run <run>
python serve_bench.py --model llama-3.1-8b --mode unmerged --run <run> --adapters 1
python serve_bench.py --model llama-3.1-8b --mode unmerged --run <run> --adapters 4
python serve_bench.py --model llama-3.1-8b --mode unmerged --run <run> --adapters 16
python eval_quality.py --model llama-3.1-8b --run <run> --task hotpot
python eval_quality.py --model llama-3.1-8b --run <run> --merged --task hotpot
```

Llama-3.1-8B uses an 80 GB GPU, as in Table 10.13. On a 16 GB GPU, use `--model gemma-2b` with a Gemma-2B adapter and a lower list of request rates in `--rates`. In unmerged mode, `serve_bench.py` registers N copies of the adapter under different names, so each request in a batch uses a distinct adapter.

**Predict first:** At small batch, a decode step reads the base weights once and each distinct adapter in the batch once. From the parameter counts that `train_memory.py` prints, at 2 bytes per parameter, write down the byte bound on the TPOT increase for 1, 4 and 16 distinct rank-16 adapters. Predict whether the merged adapter's TPOT and capacity match those of the base model.

**Measure:** Record the single-request TPOT, the capacity and the TTFT p90 at capacity that `serve_bench.py` reports for each configuration, with the vLLM version. The script runs 60 s per rate; repeat the rates next to each capacity limit three times. Record HotpotQA exact match for the merged and the unmerged adapter on the same items, with their paired difference.

**Check:** The merged adapter should match the base model within the run-to-run spread, and the unmerged adapters should exceed the byte bound by an amount that grows with the number of distinct adapters, as in Table 10.13. The benchmark reuses its prompts with prefix caching on, so its capacity applies to a workload that repeats prompts, as the discussion of Table 10.13 explains. A QLoRA adapter merged into the BF16 weights is applied to weights that differ from the NF4 weights it was trained against; the chapter measured a change of 0.1 points in exact match for Llama-3.1-8B. A larger change points to a merge into a different base revision or data type: compare the base model and revision recorded with the adapter with those used by `merge_adapter.py`.

### Exercise 10.4: Token-level distillation

**Goal:** Work through the token-level loss of Code 10.4, its temperature and the storage cost of teacher logits, then train a 1B student with it (*Knowledge distillation*, *Distillation methods for LLMs*).

**What to run:** On a CPU, the function `kd_loss` of Code 10.4, defined in `chapter10/distill.py`, on random logits:

```python
import torch
V = 1000
labels = torch.randint(0, V, (2, 16))
teacher = 3 * torch.randn(2, 16, V)
student = torch.randn(2, 16, V, requires_grad=True)
for T in (1.0, 2.0, 4.0):
    loss = kd_loss(student, teacher, labels, T=T, alpha=1.0)
    loss.backward()
    print(T, loss.item(), student.grad.norm().item())
    student.grad = None
```

Then, with the merged Llama-3.1-8B teacher of Exercise 10.3 (`--teacher-run` names it), run `python distill.py --arm tokenkd --student llama-3.2-1b --max-examples 2000` and `python distill.py --arm sft --student llama-3.2-1b --max-examples 2000` on an 80 GB GPU, which holds the teacher and the student together. On Modal, `modal run chapter10/modal_app.py::distill --arm tokenkd` runs the full arm.

**Predict first:** Write down how the gradient norm of the soft term should change with T when the T² factor is kept and when it is removed (*Knowledge distillation*). Compute the storage of the teacher's full logits for your training set, tokens × vocabulary size × 2 bytes, and of the 20 largest logits with their indices, tokens × 20 × (bytes per value + bytes per index).

**Measure:** Record the loss and the gradient norm at each temperature, with and without the T² factor (edit a copy of `kd_loss`). For the two students, record HotpotQA exact match (`eval_quality.py --model llama-3.2-1b --run distill-llama-3.2-1b-<arm> --task hotpot`), IFEval (`--task forget --forget-tasks ifeval:0`) and the GPU-hours that `distill.py` writes to the run's `train_metrics.json`.

**Check:** With the T² factor, the gradient norms at the three temperatures should stay within a small factor of each other. Compare the students with Table 10.14. In the case study the token-level student scored 0.3 ± 0.9 points above the SFT student, with a different data budget and loss coverage; with the same `--max-examples` for both arms, your comparison holds the data budget fixed. A difference smaller than its paired standard error does not rank the two training signals.

### Exercise 10.5: Sequence-level distillation across tokenizers

**Goal:** Distill through generated text, the form that remains when the teacher and the student use different tokenizers (*Distillation methods for LLMs*, Table 10.3, Principle #40).

**What to run:** From `chapter10/`, generate the teacher's answers in the serving environment with `python distill.py --arm sft --make-teacher-data`, which writes `teacher_answers.jsonl`. Then train students with `--arm seqkd` and with `--arm sft`, each for `--student llama-3.2-1b` and `--student gemma-2b`. Teacher generation needs a GPU that holds Llama-3.1-8B in BF16 in vLLM, 40 GB or 80 GB. The students are trained on all of their weights, which needs an 80 GB GPU such as the Colab A100 runtime of Chapter 11 or a Modal A100-80GB. On Modal, `modal run chapter10/modal_app.py::distill --arm sft --make-teacher-data` generates the answers and `modal run chapter10/modal_app.py::distill --arm seqkd --student gemma-2b` trains one student.

**Predict first:** Write down the student-to-teacher ratio of single-request TPOT that the weight-read bound predicts, the weight bytes of the student divided by those of the teacher, and the GPU-hours of one teacher generation pass over the training prompts at the teacher's throughput. Predict the sign of the change in HotpotQA exact match and in IFEval from `sft` to `seqkd` for each student.

**Measure:** Record HotpotQA exact match and IFEval for each student, the GPU-hours of the teacher generation and of each training run, and the single-request TPOT of each student architecture with `python serve_bench.py --mode base --model llama-3.2-1b` and `--model gemma-2b`; the case study measured TPOT on the base model of each architecture. Read 20 teacher answers next to their reference answers and note the differences in length and format.

**Check:** Compare with Table 10.14. The measured TPOT ratio should lie above the byte ratio, because a fixed per-step cost (kernel launches, synchronization, sampling) takes a larger share of a small model's step; Chapter 11 measures this cost. A drop in IFEval after either arm points to the training targets: the Gemma-2B students of the case study were trained on short answers and lost about half of a low IFEval score.

### Exercise 10.6: A release gate that measures forgetting

**Goal:** Build the release gate of *Release gates* for two candidate adapters, with the forgetting suite and the KL divergence that Principle #37 calls for.

**What to run:** Train two Gemma-2B candidates, a LoRA adapter and one with 10% general instruction data (`train_peft.py --mix-general 0.1`). In the serving environment, from `chapter10/`, evaluate the base model (omit `--run`) and each candidate:

```bash
python eval_quality.py --model gemma-2b --run <run> --task hotpot --limit 1000
python eval_quality.py --model gemma-2b --run <run> --task abstain
python eval_quality.py --model gemma-2b --run <run> --task forget --forget-tasks gsm8k_cot:8:250,ifeval:0
python eval_quality.py --model gemma-2b --run <run> --task kl
python serve_bench.py --model gemma-2b --mode unmerged --run <run> --adapters 1
```

A 16 GB GPU runs the Gemma-2B evaluations. Compute each gate quantity as a paired difference from the per-item results in `$CH10_VOL/results/eval/` and the per-sample logs of lm-evaluation-harness, and apply the thresholds:

```python
import math

def paired(base, cand):
    """Per-item scores (0 or 1) for the same items in the same order."""
    d = [c - b for b, c in zip(base, cand)]
    n = len(d); m = sum(d) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1))
    return 100 * m, 100 * sd / math.sqrt(n)    # points, paired standard error

def gate(r, min_gain, max_drop, max_kl, max_tpot_ratio):
    gain, se = r["hotpot"]
    ok = gain - 2 * se > min_gain
    for task in ("abstain", "gsm8k", "ifeval"):
        change, se = r[task]
        ok = ok and change + 2 * se > -max_drop
    return ok and r["kl"] <= max_kl and r["tpot_ratio"] <= max_tpot_ratio
```

**Predict first:** Before any run, write down the thresholds: the smallest HotpotQA gain worth a release, the largest drop allowed in abstention F1 and on each forgetting task, the largest KL divergence and the largest TPOT increase. Then predict from Table 10.11 and the rank sweep which candidate passes.

**Measure:** Record each gate quantity with its paired standard error, the KL divergence in nats per token, the TPOT and capacity from `serve_bench.py`, and the items that Table 10.8 lists: base model and revision, data version, recipe, seed and library versions.

**Check:** Compare the measured changes with Table 10.11 and with your thresholds. A drop smaller than about two paired standard errors is not established by one seed at these item counts; rerun with more items (`--limit`) or more seeds before a candidate passes or fails on it. A large KL divergence with small changes in the task scores points to a change in answer format or length: compare the generations of the base model and the candidate on the KL prompt set.

## Forgetting results over three training seeds

Table 10.17 gives the means and standard deviations over three training seeds behind Table 10.11, with both GSM8K filters. The new seeds and the GSM8K evaluations ran on H100 80GB GPUs of a GPU cluster node on 29 November 2026 (Llama-3.1-8B full fine-tuning on two GPUs with FSDP), with PyTorch 2.14.0, transformers 5.23, PEFT 0.21.2 and TRL 1.17.1 for training, and vLLM 0.33.0 with lm-evaluation-harness 0.4.13 for evaluation. On all 1,319 GSM8K test problems the base models scored 80.3% (strict match) and 84.5% (flexible extract) for Llama-3.1-8B-Instruct, and 7.0% and 10.7% for Gemma-2B-IT. The three-task average is the mean change on GSM8K with flexible extract, IFEval and ARC-C. Seed 0 of Llama-3.1-8B full fine-tuning in this table is a separate training run with the same recipe, and MMLU, run for seed 0 only, is in Table 10.11. Data: [`results/forgetting_3seeds_2026-11-29/forgetting_3seeds.json`](results/forgetting_3seeds_2026-11-29/forgetting_3seeds.json).

**Table 10.17:** Change from the base model in percentage points as mean (standard deviation) over three training seeds, and KL divergence from the base model in nats per token.

| Model | Variant | HotpotQA EM | Abstention F1 | GSM8K strict | GSM8K flexible | IFEval | ARC-C | Three-task average | KL vs base |
|---|---|---|---|---|---|---|---|---|---|
| Llama-3.1-8B | LoRA r=16 | +26.6 (0.4) | -8.1 (1.2) | -12.2 (0.5) | -10.0 (0.5) | -11.8 (1.4) | -1.3 (1.1) | -7.7 (1.0) | 0.865 (0.010) |
| Llama-3.1-8B | LoRA r=16 + 10% general data | +25.9 (0.3) | -6.9 (1.9) | -17.7 (1.0) | -9.2 (0.3) | -21.1 (0.7) | -1.9 (0.9) | -10.7 (0.3) | 0.808 (0.015) |
| Llama-3.1-8B | QLoRA r=16 | +26.3 (0.4) | -18.9 (6.0) | -8.2 (0.4) | -9.5 (0.1) | -7.9 (1.3) | -0.7 (1.1) | -6.1 (0.6) | 0.685 (0.010) |
| Llama-3.1-8B | Full FT (FSDP, 2 GPUs) | +28.4 (0.8) | -5.5 (2.7) | -17.3 (1.5) | -17.1 (0.5) | -46.2 (5.5) | -4.2 (0.7) | -22.5 (2.0) | 1.062 (0.012) |
| Gemma-2B | LoRA r=16 | +52.5 (0.2) | +13.5 (2.1) | -1.7 (1.4) | -3.4 (1.6) | -4.7 (0.6) | -2.5 (1.6) | -3.5 (0.9) | 0.912 (0.007) |
| Gemma-2B | QLoRA r=16 | +50.8 (0.9) | +19.2 (4.0) | -0.9 (1.6) | -2.6 (1.8) | -4.7 (0.2) | -0.8 (1.2) | -2.7 (0.8) | 0.863 (0.007) |
| Gemma-2B | Full FT | +53.8 (1.3) | +22.2 (0.5) | -0.4 (0.7) | -1.9 (0.6) | -3.2 (1.7) | +1.3 (0.2) | -1.3 (0.8) | 0.927 (0.009) |

## Rank sweep on Gemma-2B

Change in HotpotQA exact match and in the forgetting-suite average, in points, with the original α / r scaling and
with rsLoRA (α = 2r), learning rate 2e-4. Data: `results/ch10_results.json` (key `rank`).

| Rank | α / r: HotpotQA | α / r: forgetting | rsLoRA: HotpotQA | rsLoRA: forgetting | Adapter size (MB) |
|---|---|---|---|---|---|
| 4 | +50.3 ± 1.6 | −3.8 ± 1.0 | +51.8 ± 1.6 | −3.3 ± 1.0 | 10 |
| 16 | +52.6 ± 1.6 | −2.5 ± 1.0 | +52.0 ± 1.6 | −4.4 ± 1.0 | 39 |
| 64 | +54.3 ± 1.6 | −3.6 ± 1.1 | +45.6 ± 1.6 | −9.9 ± 1.1 | 157 |
| 256 | +54.9 ± 1.6 | −5.6 ± 1.0 | −0.1 ± 0.1 | −10.5 ± 1.2 | 627 |

With α / r, exact match rises with the rank and forgetting grows from rank 16 upward. rsLoRA multiplies the update by
α / √r, which at rank 256 is 16 times the α / r value; at the same learning rate the run at rank 256 did not train.
rsLoRA at high rank needs its own learning-rate sweep.

## Singular values of the weight update

![Singular values of the weight change of one MLP projection of Gemma-2B](online/lora_update_spectrum.png)

Singular values of the weight change ΔW of one MLP projection of Gemma-2B after full fine-tuning and after LoRA at
ranks 16 and 256, normalized to the largest. The LoRA updates have exactly r non-zero singular values: the 17th
singular value of the rank-16 update is 0.4% of the largest. The full fine-tuning update decays slowly, and its 512th
singular value is 34% of the largest. Script: `svd_spectrum.py`; data: `results/spectrum.json`.

## Variants of LoRA

Reported results are from the original papers, under their conditions. Reference numbers are those of the chapter.

| Method | What changes | Training memory | Reported result | How to enable |
|---|---|---|---|---|
| rsLoRA [16] | Scaling α/√r | Same as LoRA | Stable training at high rank | `use_rslora=True` |
| DoRA [21] | Separate magnitude vector; LoRA updates the direction | Slightly higher | Higher accuracy than LoRA at equal rank on commonsense tasks; merge for inference | `use_dora=True` |
| LoRA+ [22] | Larger learning rate for B than for A | Same as LoRA | Up to 2× faster convergence | `create_loraplus_optimizer` |
| PiSSA [23] | Initializes A and B from the top singular vectors of W₀ | Same as LoRA | Mistral-7B GSM8K 72.9 vs 67.7 with LoRA | `init_lora_weights="pissa"` |
| VeRA [24] | Shared frozen random A and B; trains scaling vectors | Far fewer trainable parameters | Comparable accuracy with 10× or more fewer parameters | `VeraConfig` |
| LoRA-FA [25] | Freezes A | Lower activation memory | LLaMA-7B memory 56 → 27.5 GB | `create_lorafa_optimizer` |
| GaLore [26] | Full-rank weights; low-rank projection of gradients | Optimizer states up to 65.5% smaller | 7B pre-training on a 24 GB GPU | Trainer `optim="galore_adamw"` |

## Structured pruning of transformer language models

| Method | Unit removed | Recovery training | Result |
|---|---|---|---|
| Michel et al. [45] | Attention heads | None | 40% of BERT's heads with no noticeable loss on MNLI |
| ShortGPT [46] | Layers, by input-output similarity | None | 10 of 40 layers of Llama-2-13B, about 92% of benchmark performance kept |
| Gromov et al. [47] | Contiguous deep layers | Short QLoRA fine-tune, one GPU | Up to half of the layers of large Llama-2 models with little MMLU loss |
| Sheared-LLaMA [48] | Layers, heads, width | 50B tokens | Llama-2-7B to 1.3B and 2.7B, about 3% of the compute of training from scratch |
| Minitron [49], [51] | Width or depth | 94B tokens, distillation | Llama-3.1-8B to 4B: MMLU 60.5 (width) or 58.7 (depth) vs 65.3; about 1.8× and 2.7× faster in TensorRT-LLM |

## References

The 65 references cited in Chapter 10, numbered as in the text.

**[1]** vLLM project, "v0.33.0" release notes, 2026. <https://github.com/vllm-project/vllm/releases>

**[2]** Google, "Gemma 4: Expanding the Gemmaverse with Apache 2.0," Google Open Source Blog, 2026. <https://opensource.googleblog.com/2026/03/gemma-4-expanding-the-gemmaverse-with-apache-20.html>

**[3]** OpenAI, "Deprecations," API documentation (fine-tuned models and their base models). <https://developers.openai.com/api/docs/deprecations>

**[4]** Chen, L., Zaharia, M., and Zou, J., "How Is ChatGPT's Behavior Changing Over Time?," Harvard Data Science Review, 2024. <https://arxiv.org/abs/2307.09009>

**[5]** Meta, "Llama 3.1 model card" (knowledge cutoff, training tokens and GPU hours). <https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md>

**[6]** Cheng, J., Marone, M., Weller, O., Lawrie, D., Khashabi, D., and Van Durme, B., "Dated Data: Tracing Knowledge Cutoffs in Large Language Models," COLM 2024. <https://arxiv.org/abs/2403.12958>

**[7]** Luo, Y., Yang, Z., Meng, F., Li, Y., Zhou, J., and Zhang, Y., "An Empirical Study of Catastrophic Forgetting in Large Language Models During Continual Fine-tuning," 2023. <https://arxiv.org/abs/2308.08747>

**[8]** Biderman, D., et al., "LoRA Learns Less and Forgets Less," Transactions on Machine Learning Research, 2024. <https://arxiv.org/abs/2405.09673>

**[9]** Shuttleworth, R., Andreas, J., Torralba, A., and Sharma, P., "LoRA vs Full Fine-tuning: An Illusion of Equivalence," NeurIPS 2025. <https://arxiv.org/abs/2410.21228>

**[10]** Gekhman, Z., et al., "Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?," EMNLP 2024. <https://aclanthology.org/2024.emnlp-main.444>

**[11]** Sculley, D., et al., "Hidden Technical Debt in Machine Learning Systems," NeurIPS 2015. <https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems>

**[12]** Dmonte, A., et al., "Improving Training Efficiency and Reducing Maintenance Costs via Language Specific Model Merging," 2026. <https://arxiv.org/abs/2601.16127>

**[13]** Hu, E. J., et al., "LoRA: Low-Rank Adaptation of Large Language Models," ICLR 2022. <https://arxiv.org/abs/2106.09685>

**[14]** Schulman, J., and Thinking Machines Lab, "LoRA Without Regret," Connectionism, 2025. <https://thinkingmachines.ai/blog/lora/>

**[15]** Dettmers, T., Pagnoni, A., Holtzman, A., and Zettlemoyer, L., "QLoRA: Efficient Finetuning of Quantized LLMs," NeurIPS 2023. <https://arxiv.org/abs/2305.14314>

**[16]** Kalajdzievski, D., "A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA," 2023. <https://arxiv.org/abs/2312.03732>

**[17]** bitsandbytes contributors, "bitsandbytes" release notes (v0.48–v0.50). <https://github.com/bitsandbytes-foundation/bitsandbytes/releases>

**[18]** Hugging Face, "LoRA," PEFT developer guide (v0.21). <https://huggingface.co/docs/peft/developer_guides/lora>

**[19]** Hugging Face, "TRL: Transformer Reinforcement Learning," documentation, GKD Trainer (v1.17). <https://huggingface.co/docs/trl/main/en/gkd_trainer>

**[20]** Meta PyTorch, "torchtune" README (project status). <https://github.com/meta-pytorch/torchtune>

**[21]** Liu, S.-Y., et al., "DoRA: Weight-Decomposed Low-Rank Adaptation," ICML 2024. <https://arxiv.org/abs/2402.09353>

**[22]** Hayou, S., Ghosh, N., and Yu, B., "LoRA+: Efficient Low Rank Adaptation of Large Models," ICML 2024. <https://arxiv.org/abs/2402.12354>

**[23]** Meng, F., Wang, Z., and Zhang, M., "PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models," NeurIPS 2024. <https://arxiv.org/abs/2404.02948>

**[24]** Kopiczko, D. J., Blankevoort, T., and Asano, Y. M., "VeRA: Vector-based Random Matrix Adaptation," ICLR 2024. <https://arxiv.org/abs/2310.11454>

**[25]** Zhang, L., Zhang, L., Shi, S., Chu, X., and Li, B., "LoRA-FA: Memory-efficient Low-rank Adaptation for Large Language Models Fine-tuning," 2023. <https://arxiv.org/abs/2308.03303>

**[26]** Zhao, J., et al., "GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection," ICML 2024. <https://arxiv.org/abs/2403.03507>

**[27]** Zhao, J., et al. (Predibase), "LoRA Land: 310 Fine-tuned LLMs that Rival GPT-4, A Technical Report," 2024. <https://arxiv.org/abs/2405.00732>

**[28]** Chen, L., et al., "Punica: Multi-Tenant LoRA Serving," MLSys 2024. <https://arxiv.org/abs/2310.18547>

**[29]** Sheng, Y., et al., "S-LoRA: Serving Thousands of Concurrent LoRA Adapters," MLSys 2024. <https://arxiv.org/abs/2311.03285>

**[30]** Amazon Web Services, "Efficiently Serve Dozens of Fine-Tuned Models with vLLM on Amazon SageMaker AI and Amazon Bedrock," AWS Machine Learning Blog, 2026. <https://aws.amazon.com/blogs/machine-learning/efficiently-serve-dozens-of-fine-tuned-models-with-vllm-on-amazon-sagemaker-ai-and-amazon-bedrock>

**[31]** Fireworks AI, "Understanding LoRA Performance," documentation. <https://docs.fireworks.ai/guides/understanding_lora_performance>

**[32]** vLLM project, "LoRA Adapters," vLLM documentation. <https://docs.vllm.ai/en/latest/features/lora/>

**[33]** Hinton, G., Vinyals, O., and Dean, J., "Distilling the Knowledge in a Neural Network," 2015. <https://arxiv.org/abs/1503.02531>

**[34]** Gu, Y., Dong, L., Wei, F., and Huang, M., "MiniLLM: Knowledge Distillation of Large Language Models," ICLR 2024. <https://arxiv.org/abs/2306.08543>

**[35]** Kim, Y., and Rush, A. M., "Sequence-Level Knowledge Distillation," EMNLP 2016. <https://arxiv.org/abs/1606.07947>

**[36]** Agarwal, R., et al., "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes," ICLR 2024. <https://arxiv.org/abs/2306.13649>

**[37]** Ko, J., Kim, S., Chen, T., and Yun, S.-Y., "DistiLLM: Towards Streamlined Distillation for Large Language Models," ICML 2024. <https://arxiv.org/abs/2402.03898>

**[38]** DeepSeek-AI, "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning," 2025. <https://arxiv.org/abs/2501.12948>

**[39]** Lu, K., and Thinking Machines Lab, "On-Policy Distillation," Connectionism, 2025. <https://thinkingmachines.ai/blog/on-policy-distillation/>

**[40]** Google, "Gemma 3 QAT Models: Bringing State-of-the-Art AI to Consumer GPUs," Google Developers Blog, 2025. <https://developers.googleblog.com/en/gemma-3-quantized-aware-trained-state-of-the-art-ai-to-consumer-gpus/>

**[41]** Meta, "Introducing Quantized Llama Models with Increased Speed and a Reduced Memory Footprint," 2024. <https://ai.meta.com/blog/meta-llama-quantized-lightweight-models/>

**[42]** Liu, Z., et al., "LLM-QAT: Data-Free Quantization Aware Training for Large Language Models," Findings of ACL 2024. <https://arxiv.org/abs/2305.17888>

**[43]** Han, S., Pool, J., Tran, J., and Dally, W. J., "Learning both Weights and Connections for Efficient Neural Networks," NeurIPS 2015. <https://arxiv.org/abs/1506.02626>

**[44]** Frankle, J., and Carbin, M., "The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks," ICLR 2019. <https://arxiv.org/abs/1803.03635>

**[45]** Michel, P., Levy, O., and Neubig, G., "Are Sixteen Heads Really Better than One?," NeurIPS 2019. <https://arxiv.org/abs/1905.10650>

**[46]** Men, X., et al., "ShortGPT: Layers in Large Language Models are More Redundant Than You Expect," Findings of ACL 2025. <https://arxiv.org/abs/2403.03853>

**[47]** Gromov, A., et al., "The Unreasonable Ineffectiveness of the Deeper Layers," ICLR 2025. <https://arxiv.org/abs/2403.17887>

**[48]** Xia, M., Gao, T., Zeng, Z., and Chen, D., "Sheared LLaMA: Accelerating Language Model Pre-training via Structured Pruning," ICLR 2024. <https://arxiv.org/abs/2310.06694>

**[49]** Muralidharan, S., et al., "Compact Language Models via Pruning and Knowledge Distillation," NeurIPS 2024. <https://arxiv.org/abs/2407.14679>

**[50]** NVIDIA, "NVIDIA Blackwell Platform Sets New LLM Inference Records in MLPerf Inference v4.1," NVIDIA Technical Blog, 2024. <https://developer.nvidia.com/blog/nvidia-blackwell-platform-sets-new-llm-inference-records-in-mlperf-inference-v4-1>

**[51]** Sreenivas, S. T., et al., "LLM Pruning and Distillation in Practice: The Minitron Approach," 2024. <https://arxiv.org/abs/2408.11796>

**[52]** Meta, "Llama 3.2 model card" (pruning and distillation from Llama 3.1 8B and 70B). <https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/MODEL_CARD.md>

**[53]** Gemma Team, Google DeepMind, "Gemma 2: Improving Open Language Models at a Practical Size," 2024. <https://arxiv.org/abs/2408.00118>

**[54]** Yuan, Z., et al., "ASVD: Activation-aware Singular Value Decomposition for Compressing Large Language Models," 2023. <https://arxiv.org/abs/2312.05821>

**[55]** Wang, X., Zheng, Y., Wan, Z., and Zhang, M., "SVD-LLM: Truncation-aware Singular Value Decomposition for Large Language Model Compression," ICLR 2025. <https://arxiv.org/abs/2403.07378>

**[56]** Liu, J., et al., "BitDelta: Your Fine-Tune May Only Be Worth One Bit," NeurIPS 2024. <https://arxiv.org/abs/2402.10193>

**[57]** Busbridge, D., et al., "Distillation Scaling Laws," ICML 2025. <https://proceedings.mlr.press/v267/busbridge25a.html>

**[58]** Ovadia, O., Brief, M., Mishaeli, M., and Elisha, O., "Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs," EMNLP 2024. <https://arxiv.org/abs/2312.05934>

**[59]** Zhang, T., et al., "RAFT: Adapting Language Model to Domain Specific RAG," COLM 2024. <https://arxiv.org/abs/2403.10131>

**[60]** Wang, R., et al., "Trans-LoRA: Towards Data-free Transferable Parameter Efficient Finetuning," NeurIPS 2024. <https://arxiv.org/abs/2405.17258>

**[61]** Xia, F., Liao, M., et al., "Cross-LoRA: A Data-Free LoRA Transfer Framework across Heterogeneous LLMs," 2025. <https://arxiv.org/abs/2508.05232>

**[62]** Ibrahim, A., et al., "Simple and Scalable Strategies to Continually Pre-train Large Language Models," Transactions on Machine Learning Research, 2024. <https://arxiv.org/abs/2403.08763>

**[63]** Yang, Z., et al., "HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering," EMNLP 2018. <https://arxiv.org/abs/1809.09600>

**[64]** Rajpurkar, P., Jia, R., and Liang, P., "Know What You Don't Know: Unanswerable Questions for SQuAD," ACL 2018. <https://arxiv.org/abs/1806.03822>

**[65]** Qwen Team, "Qwen3-VL-8B-Instruct," model card. <https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct>
