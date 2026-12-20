# Chapter 11 online resources

Navigating the Accelerator and Compiler Landscape

This document collects the online resources that the print chapter refers to: the answers to the knowledge check, the hands-on exercises and the references cited in the chapter, numbered as in the text. It also holds the tables and notes that the print chapter refers to online. The measured results of the case study are in the [chapter README](README.md#reference-results).

## Knowledge check answers

The same answers are in [`knowledge_check_solutions.md`](knowledge_check_solutions.md).

Section names refer to the chapter.

### Question 1

An accelerator offers 2,300 TFLOP/s in BF16 and 7.4 TB/s of HBM bandwidth. Compute its BF16 ridge point and the
batch-size-1 decode bound for a model with 16 GB of BF16 weights. Which property would you change to double the
tokens per second at batch size 1?

**Answer.** Ridge point: 2,300 × 10¹² / 7.4 × 10¹² ≈ 311 FLOP/B. Decode bound: 16 GB / 7.4 TB/s ≈ 2.2 ms per token,
about 460 tokens/s. Batch-1 decode at about 1 FLOP/B is bound by memory bandwidth, so doubling the bandwidth (or
halving the bytes read per token) doubles the bound; more compute changes nothing.

**Explanation.** The ridge point is peak compute over bandwidth for the format in use, and decode at small batch is
bound by the bandwidth of the memory that holds the weights (*Five properties that describe an accelerator*,
Principle #42).

### Question 2

Why does a TPU program pad its inputs to a few fixed lengths, and what does the same technique achieve in a GPU
serving engine?

**Answer.** XLA compiles for static shapes, so every distinct prompt length would compile a new program; padding to
a small set of bucket sizes bounds the number of compiled programs. Serving engines use the same technique to bound
the number of CUDA graphs they capture, padding each step to the nearest captured batch size.

**Explanation.** *PyTorch beyond NVIDIA GPUs* (TorchTPU compiles with `dynamic=False`) and *What transfers between
stacks*; Chapter 8 describes the CUDA-graph padding.

### Question 3

An SRAM-based chip holds about 500 MB. How many chips does a 70B-parameter model in FP8 need for its weights alone,
and what else must fit in fast memory during long-context decode?

**Answer.** 70 × 10⁹ bytes / 500 MB ≈ 140 chips. The KV cache of every running request must also fit: at 128 KiB per
token for Llama-3.1-8B in BF16, a single 100K-token request needs about 13 GB, and it competes with the weights for
SRAM.

**Explanation.** *What limits dataflow designs*, Figure 11.6; one survey estimated about 576 first-generation Groq
chips for a 70B model.

### Question 4

The same prompt sent at temperature 0 returns two different completions at different times of day. Name the most
likely cause, and describe how you would confirm it.

**Answer.** Kernels that are not batch-invariant: a sequence's result depends on the batch it is processed with, and
under load the batch changes with every step. To confirm, send the same prompt many times while a background load
keeps different numbers of requests running, count the distinct completions and the first divergent token, and
repeat with batch-invariant kernels (`VLLM_BATCH_INVARIANT=1` in vLLM); the divergence should disappear.

**Explanation.** In the chapter's experiment (Llama-3.1-8B, vLLM 0.33.0), 100 identical requests gave one
completion alone on the GPU and up to 4 (A100) and 12 (H100) distinct completions with 64 requests running, and a
single completion in batch-invariant mode, at a throughput cost (*Determinism constraints*, *Measuring
nondeterminism on the case-study model*, Principle #44).

### Question 5

A model ported to a new accelerator matches the reference on every operator test but scores two points lower on its
task evaluation. List the steps you would take to find the cause.

**Answer.** Record and compare the full environment (drivers, framework, compiler, serving engine, model revision,
tokenizer, container digest, precision settings). Run a layer-level comparison with hooks that save every decoder
layer's output and look for a jump at one layer. Run model-level checks: KL divergence and top-1 agreement of the
next-token distributions against an FP32 reference, then greedy generations and task accuracy with paired error
bars. Check operator coverage and fallbacks, check precision defaults and the serving-stack configuration, and bisect
to a minimal reproduction.

**Explanation.** These are the steps of *Debugging Methodology for New Hardware* (Figure 11.9). Model-level checks
catch errors that operator tests miss: providers serving the same gpt-oss-120B weights scored between 80.0% and
93.3% on AIME 2025 because of their serving stacks (Principle #46).

### Question 6

Your workload is interactive decode for a 70B model with 32K-token contexts. Which properties from Figure 11.1 limit
it, and which evidence would you ask each vendor for?

**Answer.** Memory bandwidth of the memory that holds the weights and KV cache sets the per-token time; memory
capacity sets how many chips the weights and the 32K-token caches need; interconnect bandwidth matters once the
model is split across chips; and the software stack sets how close the workload comes to the bandwidth roof. Ask for
per-user tokens per second and TTFT, and capacity and TPOT, at 32K tokens of context, measured with the serving
stack you will deploy.

**Explanation.** Table 11.6 lists bandwidth for interactive decode and HBM capacity and scale-up bandwidth for long
context, with this evidence (*A decision table*, Principles #42 and #43).

### Question 7

An FP8 checkpoint runs on a GPU whose FP8 rate is twice its BF16 rate, and on an accelerator whose FP8 rate equals
its BF16 rate. On which phase would you expect FP8 to help on each, and why?

**Answer.** On the GPU, FP8 helps both phases: prefill, which is compute-bound, runs at twice the rate, and decode,
which is bandwidth-bound, reads half the weight bytes. On the accelerator (for example Gaudi 3, which runs FP8 at its
BF16 rate), FP8 helps decode through the halved bytes and gives prefill no compute gain.

**Explanation.** Compare accelerators on the roof that bounds each phase (Principle #42, *Number formats as a
hardware feature*). On the H100, FP8 weights cut Llama-3.1-8B's time per output token by 1.5× against a bound ratio
of 1.8, because the embedding and output head stay in BF16 (Table 11.10).

### Question 8

A JAX training step slows down after you change the sharding of one weight, and the Python code shows no new
communication. Where would you look, and what would you expect to find?

**Answer.** In the compiled program (`jit(...).lower(...).compile().as_text()`) or a profile: in JAX the shardings
propagate and the compiler inserts the collectives, so you would expect new all-gathers or reduce-scatters, or a
resharding of the changed weight, that the Python code does not show.

**Explanation.** *Sharding in JAX and PyTorch*; the communication costs of Chapter 7 apply unchanged.

## Exercises

### Exercise 11.1: Decode bounds

**Goal:** Compute the bandwidth bound of a batch-size-1 decode step on your GPU and compare it with the time per output token of three software stacks (*The Roofline model for SRAM-resident designs*, *Predictions* in the case study, Figure 11.10, Principle #42).

**What to run:** `chapter11/colab/gpu_reference_v3.py` with `chapter11/common.py` in the same directory, as `chapter11/colab/HPML_Ch11_GPU_case_study.ipynb` arranges them. `python gpu_reference_v3.py torch` measures PyTorch eager and `torch.compile` with a static cache; `python gpu_reference_v3.py vllm` measures vLLM 0.33.0 in its own process. `CH11_MODEL` selects the model, `CH11_TAG` the name of the output files and `CH11_REPEATS` the number of repeats. Gemma-2B-IT runs on a 16 GB GPU such as the Colab T4 or L4 (the script uses FP16 on GPUs without BF16 support); Llama-3.1-8B-Instruct needs a GPU with 40 GB or more, such as an A100 or H100. The script writes `case_study_gpu_<gpu>_<tag>.json`.

**Predict first:** For each model, write down the bound on your GPU, weight bytes ÷ memory bandwidth, with 5.0 GB for Gemma-2B and 16.1 GB for Llama-3.1-8B in 16-bit formats and the bandwidth from your GPU's datasheet. Write down the 16-bit ridge point, peak FLOP/s ÷ bandwidth, and its distance from the intensity of a decode step, about 1 FLOP/B. Predict the order of the three stacks and their ratios to the bound from Tables 11.8 and 11.9.

**Measure:** Record `tpot_b1_ms`, `tpot_b16_ms` and `prefill_ms` for each stack as medians of three repeats, with the environment record in the JSON file and the host's CPU model and core count.

**Check:** Divide each measured TPOT by the bound and compare the ratios with Tables 11.8 and 11.9. Compute the achieved bandwidth, weight bytes ÷ TPOT, for both models, and fit the two vLLM points to TPOT = weight bytes ÷ bandwidth + c, as the case study did, to estimate the fixed cost c per step on your GPU. Eager and compiled rows that differ from the book by up to a factor of two reflect the host CPU (*Configurations and method*). A vLLM row far from the book's ratio points to a configuration difference, which the environment record shows.

### Exercise 11.2: A JAX port

**Goal:** Practice JAX's transformations and its compilation for each input shape, then run a case-study generator in JAX (*JAX: transformations of pure functions*, Table 11.3, *What the port uncovered*).

**What to run:** `python chapter11/jax_basics.py` on a CPU, GPU or TPU, then the sketch below appended to it. On a Colab TPU runtime, run `chapter11/tpu/run_jax.sh` with `jax_basics.py`, `sharding_compare.py` and `jax_gemma.py` in the same directory. The script removes TensorFlow from the image and installs KerasHub without its dependencies, the workaround described in `chapter11/README.md`, and then times Gemma-2B-IT with `jax_gemma.py speed`.

```python
import time
f = jax.jit(mlp)
for n in (64, 64, 128, 128, 256):
    x = jnp.ones((n, 512))
    t0 = time.perf_counter()
    f(params, x).block_until_ready()
    print(n, round((time.perf_counter() - t0) * 1e3, 2), "ms")

def mlp_branch(params, x):
    h = jax.nn.gelu(x @ params["w1"])
    if h.sum() > 0:                  # Python branch on a traced value
        h = h * 0.5
    return h @ params["w2"]

jax.jit(mlp_branch)(params, x)       # record the error, then rewrite with jax.lax.cond
```

**Predict first:** Write down which of the five calls compile and which reuse a compiled program, and what `jax.jit` does with the Python branch while it traces. For the TPU run, write down the decode bound of Exercise 11.1 for Gemma-2B on the TPU generation you have, with the bandwidth from Google's documentation.

**Measure:** Record the time of each call. After rewriting the branch with `jax.lax.cond`, record the first-call time and the steady-state time of the jitted function. On the TPU, record the compile time, prefill and TPOT that `jax_gemma.py` reports, and the versions of JAX, Keras and KerasHub that `run_jax.sh` prints.

**Check:** A call with a new shape should take much longer than a repeated call with a shape already seen; this is the recompilation that Table 11.3 lists for JAX. On a v5e, compare your TPU row with the JAX row of Table 11.8. The chapter's JAX and TorchTPU rows differ in harness as well as in framework: KerasHub compiles the whole generation loop, and Hugging Face generate launches each step from Python. A comparison of your JAX result with a TorchTPU run on the same chip needs the same prompt length and the same loop structure before it attributes a difference to the framework.

### Exercise 11.3: Sharding in DTensor and JAX

**Goal:** Find where each framework inserts communication for a sharded matrix multiplication, and predict it for two layouts of the weight (*Sharding in JAX and PyTorch*, Code 11.2).

**What to run:** `chapter11/sharding_compare.py`. The PyTorch part needs two GPUs: `torchrun --nproc_per_node=2 sharding_compare.py torch`; `chapter11/h100/modal_onnx_dtensor.py` includes the same DTensor check on two H100s. The JAX part runs on any CPU, including a Colab CPU runtime, with eight simulated devices:

```bash
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=8 python sharding_compare.py jax
```

Then edit a copy of the script to shard the weight by columns, `[Shard(1)]` in the PyTorch part and `P(None, "data")` in the JAX part, and run both parts again.

**Predict first:** For the row-sharded weight of Code 11.2 and for the column-sharded weight, write down the layout of y = x @ w.T, the collectives that each framework needs, and the bytes each collective moves, from the shapes in the script (x is 16 × 4096 and w is 8192 × 4096, in FP32) and the collective costs of Chapter 7.

**Measure:** Record the output placement and the collective counts that `CommDebugMode` reports for the multiplication and for `full_tensor()`, and the collectives that the script finds in the program XLA compiled. Save the full text of `f.lower(...).compile().as_text()` for the column-sharded case.

**Check:** For the row-sharded weight, both frameworks should reproduce the chapter's result: no collective in the multiplication and one all-gather in `full_tensor()`. For the column-sharded weight, the contraction runs over the sharded dimension, so each device holds a partial sum of every output element, and a reduction across devices is needed before y is complete. Compare the collective that each framework chose: DTensor applies a fixed rule for each operator, and XLA's partitioner decides for the whole program, which the compiled text shows, for example as an all-reduce or a reduce-scatter.

### Exercise 11.4: ONNX export

**Goal:** Export a case-study generator to ONNX, check where ONNX Runtime places its operators, and time the two runtimes on the same work (*Exchange formats: ONNX and StableHLO*, Code 11.4, *Step 3: Check operator coverage and fallbacks*).

**What to run:** `modal run chapter11/onnx/export_and_run.py`, which exports Gemma-2B-IT in FP16 on an L4 (24 GB), times a 512-token forward pass in PyTorch and in ONNX Runtime with the CUDA execution provider (three warm-up calls and ten timed calls each), lists the nodes placed on the CPU, and saves logits from both runtimes when the FP32 reference of Exercise 11.6 exists. `chapter11/h100/modal_onnx_dtensor.py` repeats the timing on an H100 with the outputs copied to the host and with the outputs left on the GPU through ONNX Runtime's IO binding.

**Predict first:** Compute the bytes of the logits of one forward pass, batch × sequence length × vocabulary size × 2 bytes in FP16, with Gemma-2B's vocabulary of 256,000 tokens, and the time to copy them to the host at the PCIe bandwidth of your GPU. Predict the time of `sess.run`, which returns NumPy arrays, as the PyTorch time with the logits left on the GPU plus that copy.

**Measure:** Record the prefill time of PyTorch and of ONNX Runtime, the export time, and the number and names of the nodes placed on the CPU. From the IO-binding run, record the four timings with the outputs on the host and on the GPU. Compare the saved logits of the two runtimes with `python parity/compare_logits.py onnx/out/l4_torch_fp16.npy onnx/out/l4_ort_fp16.npy --key onnx_vs_torch --out onnx_parity.json`, run from `chapter11/`.

**Check:** Compare like with like: PyTorch with the logits on the GPU against ONNX Runtime with IO binding, and PyTorch with a copy to the host against `sess.run`. In the case study the first comparison fell within the spread of the PyTorch runs, and the copy to the host explained the first timing. A nonzero count of CPU nodes is a Step 3 finding: list the operators and check whether the CUDA execution provider of your ONNX Runtime version supports them. Top-1 agreement below 100% between the two runtimes in the same precision points to an operator whose ONNX translation computes differently, which a layer-level comparison (Step 2) localizes.

### Exercise 11.5: Batch invariance

**Goal:** Reproduce the effect of other traffic on a temperature-0 completion, and measure the throughput cost of vLLM's batch-invariant mode (*Determinism constraints*, *Measuring nondeterminism on the case-study model*, Table 11.4, Principle #44).

**What to run:** `chapter11/colab/determinism_colab.py` with `chapter11/common.py` in the same directory, in a vLLM 0.33.0 environment: `python determinism_colab.py default`, then `python determinism_colab.py invariant`, which sets `VLLM_BATCH_INVARIANT=1`. `CH11_CONC` sets the concurrencies (default 1, 16 and 64), `CH11_PROBES` the number of probe requests (default 100) and `CH11_MODEL` the model (default Llama-3.1-8B-Instruct). vLLM supports the mode on GPUs of compute capability 8.0 and later, which excludes the T4; an L4 with `CH11_MODEL=google/gemma-2b-it` is a Colab option, and an A100 or H100 runs the chapter's Llama-3.1-8B configuration. `chapter11/determinism/run_determinism.py` is a Modal version for an H100, with concurrencies 1, 8, 32 and 64 and 200 probes.

**Predict first:** For each concurrency and mode, write down the number of distinct completions you expect, and the throughput ratio of the two modes, from the prediction in *Measuring nondeterminism on the case-study model* and from whether vLLM lists its tuned path for your GPU generation.

**Measure:** Record the distinct completions, the share of the most common completion, the first divergent token position and the output tokens per second for each cell, with both modes in the same session. Run each cell a second time to see whether the number of distinct completions changes between runs.

**Check:** Compare with Table 11.4. One completion at a concurrency of 1 in the default mode, and one completion at every concurrency in batch-invariant mode, confirm the mechanism. Several completions in batch-invariant mode point to a component that the mode does not cover in your configuration: check the vLLM documentation for the version you run. A divergence at a concurrency of 1 points to a source of order changes other than the batch, such as the atomic operations listed in *Determinism constraints*.

### Exercise 11.6: Parity checks

**Goal:** Check numerical agreement at the operator level and at the model level, with tolerances set by the number format (*Step 2: Establish numerical parity*, Table 11.5, Code 11.5, Principle #46).

**What to run:** At the operator level, on any CUDA GPU, the sketch below; the T4 has no BF16 matrix multiplication, so it uses FP16 with the FP16 row of Table 11.5.

```python
import torch
bf16 = torch.cuda.get_device_capability()[0] >= 8
dt, rtol = (torch.bfloat16, 1.6e-2) if bf16 else (torch.float16, 1e-3)
for k in (256, 1024, 4096, 16384):
    a = torch.randn(64, k, device="cuda"); b = torch.randn(k, 64, device="cuda")
    ref = a.double() @ b.double()
    out = (a.to(dt) @ b.to(dt)).double()
    err = ((out - ref).abs().max() / ref.abs().max()).item()
    within = ((out - ref).abs() <= 1e-5 + rtol * ref.abs()).float().mean().item()
    print(k, err, within)    # within: share of elements that pass assert_close's test
```

At the model level, copy `common.py`, `parity/cpu_reference.py`, `parity/compare_logits.py` and `colab/gpu_reference_v3.py` from `chapter11/` into one working directory, as the Colab notebooks do. Run `python cpu_reference.py` on a CPU, which writes the FP32 reference to `ref/` (about an hour for the 22 prompts, per the script); then `python gpu_reference_v3.py torch` on the GPU, which finds `ref/` and saves the GPU logits to `out/`; then `python compare_logits.py ref/ref_cpu_fp32.npy out/<gpu>_gemma2b_<mode>.npy --key <name> --out parity.json` for each mode.

**Predict first:** For each reduction length k, write down the expected relative error from the unit roundoff of the format in Table 11.5, growing roughly with √k, and predict the k at which the default tolerance of `torch.testing.assert_close` stops passing for most elements. At the model level, write down the top-1 agreement and the mean KL divergence you expect for eager and compiled 16-bit runs, from the predictions in the case study and Table 11.11.

**Measure:** Record the relative error and the share within tolerance at each k. At the model level, record `kl_mean`, `kl_p99`, `top1_agreement` and `max_rel_logit_err` for each mode, with the environment record of both the reference and the candidate.

**Check:** Compare the model-level values with Table 11.11. One mismatched position changes top-1 agreement by 100 ÷ (prompts × 32) points, so agreement values that differ by one or two mismatches are not separated by this sample. A value far outside the table points first to the environment record, the weight format and the precision settings, as in *What the port uncovered*; a remaining difference calls for the layer-level comparison of Step 2, with hooks that save the output of every decoder layer.

## Selected accelerators (November 2026)

Vendor-stated dense peak rates per chip, memory and scale-up links. A dash means the format is not supported or not stated. TPU ICI figures are bidirectional. Cerebras quotes its peak with sparsity; the WSE-3 value is an estimated dense rate. Sources: references [15], [16] and [19] to [25] of the chapter.

| Accelerator | BF16 TFLOP/s | FP8 TFLOP/s | FP4 TFLOP/s | Memory | Bandwidth | Scale-up link |
|---|---|---|---|---|---|---|
| NVIDIA A100 SXM | 312 | – | – | 80 GB HBM2e | 2.04 TB/s | NVLink 600 GB/s |
| NVIDIA H100 SXM | 989 | 1,979 | – | 80 GB HBM3 | 3.35 TB/s | NVLink 900 GB/s |
| NVIDIA B200 (HGX) | 2,250 | 4,500 | 9,000 | about 180 GB HBM3e | 8 TB/s | NVLink 1.8 TB/s |
| AMD MI355X | 2,517 | 5,033 | 10,066 (MXFP4) | 288 GB HBM3E | 8 TB/s | Infinity Fabric |
| Google TPU v5e | 197 | – (INT8 393) | – | 16 GB HBM | 0.82 TB/s | ICI 400 GB/s |
| Google TPU v6e | 918 | – (INT8 1,836) | – | 32 GB HBM | 1.64 TB/s | ICI 800 GB/s |
| Google TPU7x (Ironwood) | 2,307 | 4,614 | – | 192 GiB HBM | 7.4 TB/s | ICI 1.2 TB/s |
| AWS Trainium3 | 671 | 2,517 (MXFP8) | 2,517 (MXFP4) | 144 GiB HBM | 4.9 TB/s | NeuronLink-v4 |
| Cerebras WSE-3 | about 12,500 (FP16, estimated dense) | – | – | 44 GB on-wafer SRAM | about 21 PB/s | System fabric |
| Groq 3 LP30 | – | 1,200 | – | about 500 MB SRAM | about 150 TB/s | 256 chips per LPX rack |

## Execution models of current accelerators

| Property | GPU (SIMT) | Systolic, compiler-scheduled | Spatial dataflow |
|---|---|---|---|
| Examples | NVIDIA, AMD Instinct | TPU, Trainium, Gaudi | Groq LPU (language processing unit), Cerebras WSE, SambaNova RDU |
| Who schedules | Hardware at run time | Compiler, with hardware queues | Compiler, fully static |
| Where weights live during decode | HBM | HBM | On-chip SRAM (SambaNova: SRAM, HBM and DDR) |
| Shapes | Dynamic | Static or bucketed | Static |
| Run-to-run timing | Variable | Mostly predictable | Predictable |
| Strength | Generality, software ecosystem | Efficiency on large matrix work | Latency at small batch |
| Main limit | Overhead per instruction | Compile time, shape changes | Capacity per chip, compile time |

## Disaggregation by layer type (NVIDIA LPX)

NVIDIA's LPX configuration, announced in March 2026, is the first commercial example: GPUs run prefill and decode
attention, and Groq-derived LP30 chips run the feed-forward layers, with NVIDIA Dynamo orchestrating the two [25].

![Disaggregation by layer type in NVIDIA's LPX configuration](online/lpx_disaggregation.png)

Disaggregation by layer type in NVIDIA's LPX configuration, as described by NVIDIA. Prefill and decode attention run on GPUs, where the KV cache is held in HBM; the feed-forward layers of decode run on SRAM-based LPUs; activations move between them at each layer. Source: reference [25].

## Sources of nondeterminism and their controls

| Source | Varies between | Control | Cost |
|---|---|---|---|
| Atomic accumulation | Identical runs | torch.use_deterministic_algorithms(True), CUBLAS_WORKSPACE_CONFIG | Slower kernels, errors where no deterministic kernel exists |
| Batch-dependent kernels | Runs with different load | Batch-invariant kernels (vLLM VLLM_BATCH_INVARIANT=1) | Lower throughput; some fast paths disabled |
| Collective algorithm | Message sizes, library versions | Fixed algorithm and versions; batch-invariant mode | Possibly slower collectives |
| Precision defaults | Platforms and frameworks | Explicit precision (TF32 off, precision=HIGHEST in JAX) | Up to several times slower FP32 matrix multiplications |
| FP8 variant | Vendors | Convert checkpoints and rescale | One conversion step |

## Exchange formats, compilers and runtimes (November 2026)

| Tool | Input | Targets | Typical use |
|---|---|---|---|
| ONNX Runtime | ONNX graphs | CPUs, NVIDIA, AMD, Intel, Apple, Qualcomm via execution providers | Portable inference of fixed graphs |
| XLA (OpenXLA) | StableHLO | TPUs, GPUs, CPUs, PJRT plugins | JAX and TorchTPU compilation |
| IREE | StableHLO, other MLIR dialects | CPUs, Vulkan, CUDA, ROCm, accelerators | Embedded and mobile deployment |
| TensorRT-LLM | Hugging Face checkpoints | NVIDIA GPUs | High-throughput NVIDIA serving |
| AOTInductor | torch.export programs | CPUs, GPUs | Python-free PyTorch deployment |
| ExecuTorch | torch.export programs | Phones, microcontrollers, NPUs | On-device inference |
| Apache TVM | Several frameworks | CPUs, GPUs, accelerators | Research, custom hardware |

## Debugging and profiling tools and switches by platform

| Platform | Profiler | Compiler diagnostics | Useful switches |
|---|---|---|---|
| NVIDIA GPU | Nsight Systems, Nsight Compute, PyTorch profiler | TORCH_COMPILE_DEBUG=1, TORCH_LOGS | CUDA_LAUNCH_BLOCKING=1, NVIDIA_TF32_OVERRIDE=0 |
| AMD GPU (ROCm) | rocprofv3 (ROCprofiler-SDK), PyTorch profiler | TORCH_COMPILE_DEBUG=1 | HIP_LAUNCH_BLOCKING=1 |
| Google TPU (JAX, TorchTPU) | XProf in TensorBoard | XLA_FLAGS=--xla_dump_to=DIR | TORCH_TPU_LAUNCH_BLOCKING=1, jax_default_matmul_precision |
| AWS Trainium | Neuron profiler (Neuron Explorer) | Neuron compiler logs | Neuron runtime log level |
| ONNX Runtime | Session profiling (JSON trace) | Graph optimization level settings | log_severity_level=0 for provider assignment |
| vLLM (any backend) | Engine metrics, PyTorch profiler | Attention backend selection logs | VLLM_LOGGING_LEVEL=DEBUG |

## Number formats by hardware generation

The print chapter summarizes this material in one paragraph and refers to Chapter 9. References [4] to [15].

-   FP16 and mixed-precision training (2017). The V100's Tensor Cores multiply FP16 values and accumulate in FP32. FP16's 5-bit exponent gives a normal range of 6.1 × 10⁻⁵ to 65,504, too narrow for many activation gradients, so mixed-precision training keeps FP32 master weights and scales the loss to move the gradients into range [4], the pattern Chapter 5 shows in PyTorch.
-   BF16. Google Brain's bfloat16 keeps FP32's 8-bit exponent and cuts the fraction to 7 bits. It has FP32's range, so training needs no loss scaling, and models across vision, speech, language and recommendation reached FP32 accuracy with unchanged hyperparameters [5]. NVIDIA added BF16 with the A100 in 2020; the T4 has none, so a BF16-trained model runs there in FP16, where activations above 65,504 overflow.
-   TF32 (2020). The A100 also introduced TF32, a Tensor Core mode with no storage format: FP32 inputs are rounded to a 10-bit fraction, multiplied exactly and accumulated in FP32 [6]. It gives FP32 code Tensor Core speed, 156 against 19.5 TFLOP/s on the A100, without saving memory. PyTorch enables it with torch.backends.cuda.matmul.fp32_precision = "tf32", while JAX by default uses TF32 on GPUs and BF16 on TPUs for float32 matrix multiplications [7], a difference that the Portability and Performance section and the case study return to.
-   INT8 and INT4 for inference. Google's first TPU, deployed in 2015, ran inference with 65,536 8-bit integer multiply-accumulate units [8]. NVIDIA's Turing T4 (2018) added INT8 and INT4 Tensor Cores at two and four times its FP16 rate [9]. Integer formats suit inference because the ranges of a trained model's tensors can be measured in advance and stored as scales.
-   FP8 (2022). Hopper GPUs added FP8 in two variants: E4M3 for weights and activations, which need precision, and E5M2 for gradients, which need range [10]. Unlike INT8, FP8 gives each value its own exponent within the tensor's scale, which suits the long-tailed activations of LLMs, and it is now used for training at scale: DeepSeek-V3 was trained in FP8 with fine-grained block scales [11].
-   Microscaling and FP4 (2023–2025). Below 8 bits, one scale per tensor cannot cover the range of the data, because FP4 spans only from 1 to 6 in its normal values. The OCP Microscaling (MX) specification, from AMD, Arm, Intel, Meta, Microsoft, NVIDIA and Qualcomm, attaches a shared power-of-two scale to every block of 32 elements in FP8, FP6, FP4 or INT8 [12][13]. NVIDIA's NVFP4 uses blocks of 16 values with an FP8 scale [14]. Blackwell GPUs execute the MX formats and NVFP4, AMD's MI355X executes MXFP6 and MXFP4, and AWS Trainium3 executes MXFP8 and MXFP4 [15].

## Apple M5 and MLX: prefill and decode follow different roofs

The same reasoning applies to laptops and phones, whose stacks are ExecuTorch, LiteRT, Core ML and Apple's MLX. Apple's measurements of its M5 chip, which added matrix units to the GPU, show the split between compute-bound and memory-bound phases. For Qwen3 and gpt-oss-20b models in MLX, the time to first token improved by 3.3 to 4.1 times over the M4, because prefill is compute-bound and the new matrix units raised the compute, while token generation improved by 19 to 27%, close to the 28% increase in memory bandwidth from 120 to 153 GB/s [33]. The improvement in each phase followed the roof that bounds it, as the Roofline model predicts.

## Weight-read bound for an announced product (NVIDIA Rubin)

Vendor-stated bandwidth. NVIDIA announced the Rubin GPU with up to 22 TB/s of HBM4 bandwidth (NVIDIA Technical Blog, "Inside the NVIDIA Rubin Platform: Six New Chips, One AI Supercomputer", 5 January 2026, https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/). The Vera Rubin NVL72 product page lists 288 GB of HBM4 at 19.2 TB/s per GPU (NVIDIA, "NVIDIA Vera Rubin NVL72", accessed 25 November 2026, https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/). The bound is the bandwidth divided by the 16 GB read per token for Llama-3.1-8B in BF16. The printed Table 11.2 and Figures 11.2 and 11.5 do not include Rubin.

| Device | Memory holding the weights | Bandwidth | Chips to hold 16 GB | Bound on tokens/s per user |
|---|---|---|---|---|
| NVIDIA Rubin (product page, November 2026) | HBM4 | 19.2 TB/s | 1 | about 1,200 |
| NVIDIA Rubin (announcement, January 2026) | HBM4 | 22 TB/s | 1 | about 1,375 |

## Measured per-user speed of SRAM-based services

Independent measurements show what these designs achieve on larger models. Artificial Analysis, which benchmarks API providers with the same prompts, measured Cerebras serving gpt-oss-120B at about 2,700 output tokens per second with a time to first token of 280 ms in August 2025 [34]. In March 2026 it measured a pre-release Groq 3 LPX endpoint at 3,431 tokens per second on Gemma 4 31B with a 100K-token context, against 870 for the fastest public endpoint; the endpoint was private and was measured at a concurrency of one, so the comparison is indicative only [35]. These figures change from month to month as providers update their software, so the measurement date matters as much as the number.

## TensorFlow status (March 2026)

TensorFlow is in maintenance: with release 2.21 in March 2026, Google limited it to security, bug and dependency fixes and recommended Keras 3, JAX or PyTorch for new generative AI work [38], and its newest TPUs do not support it [23].

## TorchTPU status and roadmap (October 2026)

TorchTPU was announced by Google and Meta in October 2026 [41]. Its authors describe dynamic=False as a limitation they expect to remove. Google's documentation states that TorchTPU replaces PyTorch/XLA [42].

## Workaround: JAX and KerasHub in the Colab TPU image (November 2026)

The JAX path failed at import, in three attempts, with a duplicate registration of an XLA flag, because the runtime image already contained TensorFlow, and installing KerasHub loaded a second copy of XLA into the same process. With TensorFlow removed and KerasHub installed without its dependencies, the same code ran; the version record of step 1 is what exposes such a clash. The case study ran this configuration as "jax.jit, TensorFlow removed from the image". Run records: the three failures are noted in [`results/colab_tpu_v6e1_2026-11-15.json`](results/colab_tpu_v6e1_2026-11-15.json) (TPU v6e-1, 15 November 2026), and the run with TensorFlow uninstalled and keras-hub installed with `--no-deps` is [`results/colab_tpu_v5e1_jax_2026-11-16.json`](results/colab_tpu_v5e1_jax_2026-11-16.json) (TPU v5e-1, 16 November 2026).

## Sample size of the JAX precision comparison

The JAX comparison used a smaller sample than the TorchTPU one, the last 32 prompt positions of 8 prompts against 32 generated positions of all 22, so the two KL values are comparable in size but not to the second digit. Results: [`results/colab_tpu_v5e1_jax_2026-11-16.json`](results/colab_tpu_v5e1_jax_2026-11-16.json) (JAX, key `v5e-1_jax_precision_vs_fp32_highest`) and [`results/colab_tpu_v6e1_2026-11-15.json`](results/colab_tpu_v6e1_2026-11-15.json) (TorchTPU, key `parity_vs_cpu_fp32`).

## References

The 67 references cited in Chapter 11, numbered as in the text.

**[1]** Prabhakar, R., et al., "SambaNova SN40L: Scaling the AI Memory Wall with Dataflow and Composition of Experts," MICRO 2024. <https://arxiv.org/abs/2405.07518>

**[2]** NVIDIA, "NVIDIA H100 Tensor Core GPU," datasheet. <https://www.nvidia.com/en-us/data-center/h100/>

**[3]** Horowitz, M., "Computing's Energy Problem (and What We Can Do About It)," ISSCC 2014. <https://doi.org/10.1109/ISSCC.2014.6757323>

**[4]** Micikevicius, P., et al., "Mixed Precision Training," ICLR 2018. <https://arxiv.org/abs/1710.03740>

**[5]** Kalamkar, D., et al., "A Study of BFLOAT16 for Deep Learning Training," 2019. <https://arxiv.org/abs/1905.12322>

**[6]** NVIDIA, "Accelerating AI Training with NVIDIA TF32 Tensor Cores," NVIDIA Technical Blog, 2021. <https://developer.nvidia.com/blog/accelerating-ai-training-with-tf32-tensor-cores/>

**[7]** JAX authors, "Matmul precision," JAX documentation. <https://docs.jax.dev/en/latest/201/precision.html>

**[8]** Jouppi, N. P., et al., "In-Datacenter Performance Analysis of a Tensor Processing Unit," ISCA 2017. <https://arxiv.org/abs/1704.04760>

**[9]** NVIDIA, "NVIDIA T4 Tensor Core GPU," datasheet. <https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf>

**[10]** Micikevicius, P., et al., "FP8 Formats for Deep Learning," 2022. <https://arxiv.org/abs/2209.05433>

**[11]** DeepSeek-AI, "DeepSeek-V3 Technical Report," 2024. <https://arxiv.org/abs/2412.19437>

**[12]** Open Compute Project, "AMD, Arm, Intel, Meta, Microsoft, NVIDIA, and Qualcomm Standardize Next-Generation Narrow Precision Data Formats for AI," 2023 (OCP Microscaling Formats MX v1.0 Specification). <https://www.opencompute.org/blog/amd-arm-intel-meta-microsoft-nvidia-and-qualcomm-standardize-next-generation-narrow-precision-data-formats-for-ai>

**[13]** Rouhani, B. D., et al., "Microscaling Data Formats for Deep Learning," 2023. <https://arxiv.org/abs/2310.10537>

**[14]** NVIDIA, "Introducing NVFP4 for Efficient and Accurate Low-Precision Inference," NVIDIA Technical Blog, 2025. <https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference>

**[15]** AWS, "Trainium3 architecture," AWS Neuron documentation, and "Amazon EC2 Trn3 instances." <https://aws.amazon.com/ec2/instance-types/trn3/>

**[16]** NVIDIA, "NVIDIA A100 Tensor Core GPU," datasheet. <https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf>

**[17]** AMD, "AMD Instinct MI300X Accelerator," data sheet. <https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf>

**[18]** Intel, "Intel Gaudi 3 AI Accelerator," white paper 817486, 2024. <https://www.intel.com/content/www/us/en/content-details/817486/intel-gaudi-3-ai-accelerator-white-paper.html>

**[19]** NVIDIA, "NVIDIA HGX Platform," product page with HGX B200 and HGX B300 specifications (sparse and dense Tensor Core rates). <https://www.nvidia.com/en-us/data-center/hgx/>

**[20]** AMD, "AMD Instinct MI355X GPU," product brief. <https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/product-briefs/amd-instinct-mi355x-gpu-brochure.pdf>

**[21]** Google Cloud, "TPU v5e," Cloud TPU documentation. <https://docs.cloud.google.com/tpu/docs/v5e>

**[22]** Google Cloud, "TPU v6e," Cloud TPU documentation. <https://docs.cloud.google.com/tpu/docs/v6e>

**[23]** Google Cloud, "TPU7x (Ironwood)," Cloud TPU documentation. <https://docs.cloud.google.com/tpu/docs/tpu7x>

**[24]** The Register, "Cerebras' wafer-scale AI bet delivers blockbuster IPO," May 15, 2026. <https://www.theregister.com/ai-ml/2026/05/15/cerebras-wafer-scale-ai-bet-delivers-blockbuster-ipo/5240821>

**[25]** The Register, "Nvidia LPX deep dive," March 19, 2026. <https://www.theregister.com/2026/03/19/nvidia_lpx_deep_dive/>

**[26]** IBM, "IBM Introduces the Spyre Accelerator for Commercial Availability," IBM Newsroom, October 7, 2025. <https://newsroom.ibm.com/2025-10-07-ibm-introduces-the-spyre-accelerator-for-commercial-availability>

**[27]** Dally, W. J., Turakhia, Y., and Han, S., "Domain-Specific Hardware Accelerators," Communications of the ACM 63(7), 2020. <https://doi.org/10.1145/3361682>

**[28]** Kung, H. T., "Why Systolic Architectures?," IEEE Computer 15(1), 1982. <https://doi.org/10.1109/MC.1982.1653825>

**[29]** AWS, "Trainium2 architecture," AWS Neuron documentation. <https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/trainium2.html>

**[30]** Dennis, J. B., and Misunas, D. P., "A Preliminary Architecture for a Basic Data-Flow Processor," ISCA 1975. <https://doi.org/10.1145/642089.642111>

**[31]** Abts, D., Ross, J., et al., "Think Fast: A Tensor Streaming Processor (TSP) for Accelerating Deep Learning Workloads," ISCA 2020. <https://groq.com/wp-content/uploads/2024/02/2020-Isca.pdf>

**[32]** NVIDIA, "NVIDIA Vera Rubin NVL72," product page (preliminary specifications). <https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72>

**[33]** Apple Machine Learning Research, "Exploring LLMs with MLX and the Neural Accelerators in the M5 GPU," November 19, 2025. <https://machinelearning.apple.com/research/exploring-llms-mlx-m5>

**[34]** Cerebras, "OpenAI gpt-oss-120B runs fastest on Cerebras," August 6, 2025 (reporting Artificial Analysis measurements). <https://cerebras.ai/blog/openai-gpt-oss-120b-runs-fastest-on-cerebras>

**[35]** Tom's Hardware, "Nvidia presents Groq 3 LPX architecture and unveils its first third-party inference benchmark," March 2026. <https://tomshardware.com/tech-industry/semiconductors/nvidia-presents-groq-3-lpx-architecture-and-unveils-its-first-third-party-inference-benchmark>

**[36]** Patel, A., and Singh, R., "AI Hardware Accelerators for LLMs: Architectures and the Memory Wall," 2026. <https://arxiv.org/abs/2608.28048>

**[37]** JAX authors, "JAX changelog" (jax 0.12.0, October 2026) and "Distributed arrays and automatic parallelization." <https://docs.jax.dev/en/latest/changelog.html>

**[38]** Google, "What's new in TensorFlow 2.21," Google Developers Blog, March 2026. <https://developers.googleblog.com/en/whats-new-in-tensorflow-221/>

**[39]** PyTorch, "Facilitating New Backend Integration by PrivateUse1," PyTorch documentation. <https://docs.pytorch.org/tutorials/advanced/privateuseone.html>

**[40]** torch-spyre project, "torch-spyre: PyTorch support for the IBM Spyre accelerator," documentation. <https://torch-spyre.readthedocs.io/>

**[41]** PyTorch Team and Google, "Introducing TorchTPU," PyTorch Blog, October 2026. <https://pytorch.org/blog/introducing-torchtpu/>

**[42]** Google Cloud, "PyTorch on Cloud TPU," Cloud TPU documentation. <https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu>

**[43]** InfoQ, "Google and Meta Introduce TorchTPU," October 25, 2026. <https://infoq.com/news/2026/10/google-meta-torchtpu>

**[44]** vLLM Team, "vLLM TPU: A New Unified Backend Supporting PyTorch and JAX on TPU," vLLM Blog, October 16, 2025. <https://vllm.ai/blog/2025-10-16-vllm-tpu>

**[45]** SemiAnalysis, "MI300X vs H100 vs H200 Benchmark Part 1: Training – CUDA Moat Still Alive," December 22, 2024. <https://newsletter.semianalysis.com/p/mi300x-vs-h100-vs-h200-benchmark-part-1-training>

**[46]** StorageReview, "MLPerf Inference v6.1: 5.7x per-accelerator gains, a 512-GPU run and Vera Rubin's first peer-reviewed numbers," September 16, 2026. <https://www.storagereview.com/news/mlperf-inference-v6-1-5-7x-per-accelerator-gains-a-512-gpu-run-and-vera-rubins-first-peer-reviewed-numbers>

**[47]** SemiAnalysis, "InferenceX: DeepSeek-V4 Pro AgentX, MI355X vs B200," August 2026. <https://inferencex.semianalysis.com/blog/deepseek-v4-pro-agentx-mi355x-vs-b200-august>

**[48]** vLLM Team, "ROCm attention backends in vLLM," vLLM Blog, February 27, 2026. <https://vllm.ai/blog/2026-02-27-rocm-attention-backend>

**[49]** AMD, "AMD Instinct MI300 Series microarchitecture," ROCm documentation. <https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi300.html>

**[50]** He, H., and Thinking Machines Lab, "Defeating Nondeterminism in LLM Inference," Connectionism, September 2025. <https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/>

**[51]** vLLM, "Batch invariance," vLLM documentation. <https://docs.vllm.ai/en/latest/features/batch_invariance/>

**[52]** PyTorch, "Reproducibility," PyTorch documentation (torch.use_deterministic_algorithms and CUBLAS_WORKSPACE_CONFIG). <https://docs.pytorch.org/docs/stable/notes/randomness.html>

**[53]** ONNX Runtime, "Execution Providers," ONNX Runtime documentation (onnxruntime 1.32). <https://onnxruntime.ai/docs/execution-providers/>

**[54]** PyTorch, "torch.export-based ONNX Exporter," PyTorch documentation. <https://docs.pytorch.org/docs/stable/onnx_export.html>

**[55]** OpenXLA, "StableHLO specification." <https://openxla.org/stablehlo/spec>

**[56]** Lattner, C., et al., "MLIR: Scaling Compiler Infrastructure for Domain Specific Computation," CGO 2021. <https://arxiv.org/abs/2002.11054>

**[57]** Google Open Source Blog, "PJRT: Simplifying ML Hardware and Framework Integration," 2023. <https://opensource.googleblog.com/2023/05/pjrt-simplifying-ml-hardware-and-framework-integration.html>

**[58]** NVIDIA, "TensorRT-LLM," documentation. <https://nvidia.github.io/TensorRT-LLM/>

**[59]** PyTorch, "AOTInductor: Ahead-Of-Time Compilation for torch.export-ed Models," PyTorch documentation. <https://docs.pytorch.org/docs/stable/torch.compiler_aot_inductor.html>

**[60]** PyTorch Team, "Introducing ExecuTorch 1.0," PyTorch Blog, October 2025. <https://pytorch.org/blog/introducing-executorch-1-0/>

**[61]** IREE project, "IREE: an MLIR-based compiler and runtime." <https://iree.dev/>

**[62]** Chen, T., et al., "TVM: An Automated End-to-End Optimizing Compiler for Deep Learning," OSDI 2018. <https://arxiv.org/abs/1802.04799>

**[63]** Willison, S., "Inconsistent performance of gpt-oss-120b across providers," August 15, 2025 (reporting Artificial Analysis AIME25 measurements). <https://simonwillison.net/2025/Aug/15/inconsistent-performance/>

**[64]** OpenXLA, "HLO dumps," XLA documentation. <https://openxla.org/xla/hlo_dumps>

**[65]** Artificial Analysis, "gpt-oss-120B (high): API Provider Benchmarking," snapshot of October 26, 2026. <https://artificialanalysis.ai/models/gpt-oss-120b/providers>

**[66]** Gemma Team, Google DeepMind, "Gemma: Open Models Based on Gemini Research and Technology," 2024. <https://arxiv.org/abs/2403.08295>

**[67]** Keras team, "KerasHub: Gemma models," documentation. <https://keras.io/keras_hub/>
