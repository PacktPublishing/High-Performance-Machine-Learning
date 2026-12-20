# Chapter 4 Knowledge check: solutions

Optimizing with torch.compile and Kernel Fusion

Section names refer to the chapter.

## Question 1

What are the two outputs TorchDynamo produces when it captures a function?

**Answer.** (b) An FX graph and a set of guards. The guards record the assumptions (types, shapes, values) under
which the captured graph can be reused.

## Question 2

A model compiles without error but runs only slightly faster than eager. Profiling shows many small kernels with gaps
between them. What is the most likely cause?

**Answer.** (c) Graph breaks split the model into eager-mode sections, so the small kernels and the launch gaps
between them remain.

## Question 3

Why does operator fusion help a chain of elementwise operations (multiply, add, GELU) more than it helps a single
large matrix multiply?

**Answer.** (b) The elementwise chain is memory-bandwidth-bound, and fusion removes the intermediate reads and writes;
the large matmul is compute-bound, so the traffic that fusion removes is a small share of its time.

## Question 4

Which compile mode targets the per-step launch overhead of autoregressive decode at batch size one with a static KV
cache, and why?

**Answer.** (c) reduce-overhead. Batch-1 decode is launch-bound, and CUDA graphs replay the whole step with one
launch.

**Note.** In the case study, transformers' automatic compilation used reduce-overhead for the decode step and ran;
compiling `model.forward` by hand with it crashed with PyTorch 2.14.1 and 2.15.0 (see
[online_resources.md](online_resources.md#cuda-graphs-with-a-hand-compiled-forward-on-pytorch-2141-and-2150)). Principle #10
still applies: start with the default mode, then try reduce-overhead where the work is launch-bound.

## Question 5

A model compiled with dynamic=False recompiles on almost every call. The inputs vary in sequence length. What is the
fix?

**Answer.** (b) Remove `dynamic=False` so that the default marks the varying dimension symbolic after the first
recompile, or mark the sequence dimension dynamic before the first call.

## Question 6

In the case study, compiling the decode step with a static KV cache (transformers' automatic compilation) made decode
about 2.7 times faster on the A100, and on the T4 it gave no consistent gain. What explains the difference?

**Answer.** (c) On the A100, per-step overhead took most of each eager decode step, and compilation removed it. On the
T4 the GPU was already busy for 99% of each eager step (Chapter 2, Figure 2.13), so removing launches did not shorten
it; compilation gave 0.88x in the reference runs and 1.05x in a later run.

## Question 7

A serving pipeline receives requests with sequence lengths that vary between 32 and 512 tokens. The model is compiled
with default settings, and the logs show exactly two compilations at startup and none afterwards. Why two, and how do
you get one?

**Answer.** (b) The first compilation specialized on the first sequence length; the second call with a new length
recompiled with the dimension symbolic. Marking the sequence dimension with `torch._dynamo.mark_dynamic` before the
first call gives one compilation.
