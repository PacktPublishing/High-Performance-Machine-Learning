# Chapter 8 online resources

High-Performance Inference and Serving

This document collects material that the print chapter refers to. The knowledge check answers are in
[`knowledge_check_solutions.md`](knowledge_check_solutions.md).

## Open-source LLM serving engines (October 2026)

Versions and features change from release to release; check each project's documentation.

| Engine | Status | Hardware | Techniques from Chapter 8 |
|---|---|---|---|
| vLLM | PyTorch Foundation hosted project since May 2025 ([PyTorch Foundation, 7 May 2025](https://pytorch.org/blog/pytorch-foundation-welcomes-vllm/)); V1 engine only since release 0.11 ([v0.11.0 release notes](https://github.com/vllm-project/vllm/releases/tag/v0.11.0)); release 0.32 in October 2026 ([v0.32.0 release notes](https://github.com/vllm-project/vllm/releases/tag/v0.32.0)) | NVIDIA, AMD, Intel and CPU; TPU and Ascend through plugins | Continuous batching, PagedAttention, hash-based prefix caching, chunked prefill, speculative decoding (n-gram, draft model, EAGLE, MTP, suffix), structured output, expert parallelism, P/D disaggregation through KV connectors, multi-LoRA |
| SGLang | Incubated at LMSYS; RadixArk, founded by SGLang's creators and core maintainers, is the commercial company behind it (spin-out reported in January 2026 by [TechCrunch](https://techcrunch.com/2026/01/21/sources-project-sglang-spins-out-as-radixark-with-400m-valuation-as-inference-market-explodes); public launch in May 2026, [RadixArk press release](https://www.businesswire.com/news/home/20260505077157/en/)) | NVIDIA, AMD, Intel Xeon, TPU and Ascend | Continuous batching, RadixAttention prefix caching, chunked prefill, EAGLE and MTP speculation, structured output, expert parallelism with DeepEP, P/D disaggregation |
| TensorRT-LLM | Developed by NVIDIA; PyTorch is the only execution backend after the removal of the TensorRT engine backend ([TensorRT-LLM migration guide](https://nvidia.github.io/TensorRT-LLM/latest/legacy/tensorrt-backend-removal.html)) | NVIDIA | In-flight (continuous) batching, paged KV cache, speculative decoding (EAGLE-3, MTP, n-gram, draft model), disaggregated serving, wide expert parallelism |
| llama.cpp server | ggml.ai, part of Hugging Face since February 2026 ([Hugging Face blog, 20 February 2026](https://huggingface.co/blog/ggml-joins-hf)) | CPU, Apple silicon, consumer GPUs; quantized GGUF models | Continuous batching, prompt-cache reuse, speculative decoding, grammar-constrained output, multiple LoRA adapters |
| Text Generation Inference (TGI) | Maintenance mode ([TGI documentation](https://huggingface.co/docs/text-generation-inference/index)); repository archived on 21 March 2026 ([GitHub](https://github.com/huggingface/text-generation-inference)) | – | Hugging Face recommends vLLM and SGLang, and local engines such as llama.cpp and MLX ([TGI documentation](https://huggingface.co/docs/text-generation-inference/index)) |
