# High-Performance Machine Learning

Companion code for *High-Performance Machine Learning* (Packt) by **Dr. Kaoutar El Maghraoui**.

The book treats performance as a design concern of machine learning systems and measures the techniques it teaches: compilation, custom kernels, quantization, continuous batching, KV cache management, distributed training and accelerator portability.

The companion site, <https://kaoutar55.github.io/High-Performance-Machine-Learning/>, shows each chapter's notes and notebooks as readable pages, with an experiment map of the whole book and links back to the code here.

This repository holds a runnable lab for every chapter. One RAG case study runs through all of them: a BGE-M3 embedder, a FAISS index and a generator, Gemma-2B-IT in FP16 in Chapters 1 to 9, Llama-3.1-8B-Instruct from Chapter 8, and Qwen3-VL-8B-Instruct in Chapters 10 and 12, where the system adds a page-image index and an agent. For Chapters 1 to 5 the book measures the pipeline on an NVIDIA A100 80GB (the reference platform), an H100 and a T4, and sets every performance target relative to the measured baseline on the same GPU. On the A100 the naïve pipeline answers a query in 379 ms at the median, and token-by-token decode takes 89% of the sum of the stage medians (Chapter 1, Table 1.3).

## Platforms of Chapters 1 to 5

The case study uses the same two models on every GPU. Absolute numbers change with the GPU and the host; every principle that `case_study/principles.py` checks held on all three GPUs in the reference runs.

| Platform | Role in the book | Memory | Generator | Embedder | Naïve p50 latency (measured) |
|---|---|---|---|---|---|
| NVIDIA A100 80GB (SXM) | Reference: quoted first in every table | 80 GB HBM2e | Gemma-2B-IT, FP16 | BGE-M3 (568M), FP16 | 379 ms |
| NVIDIA H100 80GB | Current generation | 80 GB HBM3 | Gemma-2B-IT, FP16 | BGE-M3 (568M), FP16 | 189 ms |
| NVIDIA T4 16GB | Budget path (free Colab tier) | 16 GB GDDR6 | Gemma-2B-IT, FP16 | BGE-M3 (568M), FP16 | 673 ms |

The latencies are the medians of five independent runs of the Chapter 2 lab (100 requests each, PyTorch 2.14.1, Modal, 23 October 2026), as printed in Chapter 1, Table 1.3; the data is in [`case_study/reference_results/x5_2026-10-23/master_tables.md`](case_study/reference_results/x5_2026-10-23/master_tables.md).

Chapters 1 to 5 use FP16 because the T4 has no BF16 Tensor Core path. Chapter 6 has its own pin: its notebook (`chapter06_companion_2p14.ipynb`) is pinned to PyTorch 2.14.1 (CUDA 13.0 build) and Triton 3.8.0, and its reference measurements were taken on an NVIDIA H100 80GB HBM3 on 24 November 2026 (see its README). The Chapter 1 lab uses the hardware tiers of Table 1.2, with smaller models for CPU-only machines and 16 GB GPUs.

## Case study and principles

[`case_study/`](case_study/README.md) measures the case study on Modal on all three GPUs in one command and checks the book's principles against the measurements. It separates the claims the book teaches (`principles.py`, each with the chapters that teach it and its sources) from the swappable settings (`experiment_config.py`: GPUs, models, sizes, package versions). The measured data that Chapters 1 to 5 quote is in [`case_study/reference_results/`](case_study/reference_results/README.md). The list of the book's 51 Performance Engineering Principles is in [`docs/principles.md`](docs/principles.md).

## Repository layout

```
.
├── README.md                     this file
├── CHANGES.md                    changes to the code and results while the book was written
├── CHANGES_SINCE_PUBLICATION.md  behaviour that changed after an edition went to print
├── LICENSE                       MIT
├── chapter01/ ... chapter12/     one lab per chapter: README.md, notebooks or scripts, results/,
│                                 online_resources.md, knowledge_check_solutions.md
├── case_study/                   multi-GPU measurement, principles, reference results
├── docs/                         companion site sources, including the list of principles
└── tools/drift_check/            monthly check that the code and numbers still hold
```

Each chapter folder is a lab with a README in one structure: what the lab shows and which principles it demonstrates, requirements, how to run each notebook or script, what to predict before running, reference results with model, hardware, software and date, the files, and links to the chapter's online resources (`online_resources.md`, `knowledge_check_solutions.md` and [`docs/principles.md`](docs/principles.md)). Chapters 1 to 8 have a notebook; Chapters 9 to 12 provide scripts and case-study runners. Notebook section headings name the chapter section they accompany. Tested stacks: Python 3.11, PyTorch 2.14.1 (CUDA 13.0), transformers 5.20.2 and sentence-transformers 6.2.0 for Chapters 1 to 5 and 7; PyTorch 2.14.1 and Triton 3.8.0 for Chapter 6; vLLM 0.32.0 for the case studies of Chapters 8 and 9, with llm-compressor 0.14 in a separate image for the Chapter 9 checkpoints; vLLM 0.33.0 for Chapters 10 to 12. The teaching scripts of Chapters 8 and 9 run on a CPU.

## Quick start

### Option 1: Google Colab

1. Click the notebook's **Open in Colab** badge in the [Notebooks](#notebooks) table below.
2. *Runtime → Change runtime type → Hardware accelerator*: a T4 works for Chapters 1 to 5 and 7; Chapter 6 needs a GPU of compute capability 8.0 or newer (Triton lists compute capability 8.0 and newer as supported, and the Chapter 6 notebook is tested only there), and an A100 or H100 matches the book's reference numbers.
3. Run the cells top to bottom.

### Option 2: Local

```bash
git clone https://github.com/PacktPublishing/High-Performance-Machine-Learning.git
cd High-Performance-Machine-Learning

python3 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install jupyter
jupyter lab
```

Install PyTorch for your CUDA version first (https://pytorch.org/get-started/locally/); each notebook then installs the libraries it needs. Without a CUDA GPU the timings are not comparable with the book's.

## Notebooks

Click a badge to open the notebook in Google Colab, then set *Runtime → Change runtime type* to the hardware in the last column. Chapters 9, 10 and 12 run vLLM servers and multi-GPU jobs, so they use Python scripts; each chapter README gives the commands.

| Chapter | Notebook | What it covers | Colab runtime |
|---|---|---|---|
| 1 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PacktPublishing/High-Performance-Machine-Learning/blob/main/chapter01/chapter01_lab.ipynb) [`chapter01_lab.ipynb`](chapter01/chapter01_lab.ipynb) | Lab: the four factors, hardware tiers, latency-throughput curve | T4 |
| 2 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PacktPublishing/High-Performance-Machine-Learning/blob/main/chapter02/chapter02_lab.ipynb) [`chapter02_lab.ipynb`](chapter02/chapter02_lab.ipynb) | Lab: baseline, profiling, Roofline, performance specification, regression test | T4 |
| 3 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PacktPublishing/High-Performance-Machine-Learning/blob/main/chapter03/chapter03_exercises.ipynb) [`chapter03_exercises.ipynb`](chapter03/chapter03_exercises.ipynb) | Exercises: interpreter cost, dispatch, autograd, DataLoader | T4 |
| 3 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PacktPublishing/High-Performance-Machine-Learning/blob/main/chapter03/chapter03_solutions.ipynb) [`chapter03_solutions.ipynb`](chapter03/chapter03_solutions.ipynb) | Solutions to the exercises | T4 |
| 4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PacktPublishing/High-Performance-Machine-Learning/blob/main/chapter04/chapter04_companion.ipynb) [`chapter04_companion.ipynb`](chapter04/chapter04_companion.ipynb) | torch.compile, graph breaks, fusion | T4 or newer |
| 5 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PacktPublishing/High-Performance-Machine-Learning/blob/main/chapter05/chapter05_companion.ipynb) [`chapter05_companion.ipynb`](chapter05/chapter05_companion.ipynb) | GPU architecture, Roofline, Tensor Cores | T4 or newer |
| 6 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PacktPublishing/High-Performance-Machine-Learning/blob/main/chapter06/chapter06_companion_2p14.ipynb) [`chapter06_companion_2p14.ipynb`](chapter06/chapter06_companion_2p14.ipynb) | Triton kernels: fused softmax, RMSNorm, tiled matmul, autotuning | Compute capability 8.0 or newer (L4, A100) |
| 7 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PacktPublishing/High-Performance-Machine-Learning/blob/main/chapter07/chapter07_companion.ipynb) [`chapter07_companion.ipynb`](chapter07/chapter07_companion.ipynb) | Distributed training: memory, communication cost, DDP and FSDP results | Any runtime; multi-GPU results are read from results/ |
| 8 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PacktPublishing/High-Performance-Machine-Learning/blob/main/chapter08/chapter08_companion.ipynb) [`chapter08_companion.ipynb`](chapter08/chapter08_companion.ipynb) | Serving: KV cache sizing, load sweeps, goodput | Any runtime; serving results are read from results/ |
| 11 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PacktPublishing/High-Performance-Machine-Learning/blob/main/chapter11/colab/HPML_Ch11_GPU_case_study.ipynb) [`HPML_Ch11_GPU_case_study.ipynb`](chapter11/colab/HPML_Ch11_GPU_case_study.ipynb) | Case study on NVIDIA GPUs | A100 (T4, L4 for the agreement table) |
| 11 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PacktPublishing/High-Performance-Machine-Learning/blob/main/chapter11/colab/HPML_Ch11_TPU_case_study.ipynb) [`HPML_Ch11_TPU_case_study.ipynb`](chapter11/colab/HPML_Ch11_TPU_case_study.ipynb) | Case study on a TPU | TPU v6e-1 or v5e-1 |
| 11 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PacktPublishing/High-Performance-Machine-Learning/blob/main/chapter11/tpu/ch11_tpu_colab.ipynb) [`ch11_tpu_colab.ipynb`](chapter11/tpu/ch11_tpu_colab.ipynb) | Gemma-2B-IT on a Colab TPU | TPU |

## Chapter map

| #  | Title                                              | Notebook              | What you produce                                           |
|----|----------------------------------------------------|-----------------------|------------------------------------------------------------|
| 1  | The Imperative of Performance in Modern AI         | `chapter01/`          | the four factors, hardware tiering, naïve RAG baseline     |
| 2  | A Methodology for Performance Engineering          | `chapter02/`          | profiler runs, Roofline placement, regression test         |
| 3  | PyTorch Internals and Execution Performance        | `chapter03/`          | the Python tax, launch overhead, autograd cost, DataLoader |
| 4  | Optimizing with `torch.compile` and Kernel Fusion  | `chapter04/`          | graph breaks, fused kernels, eager-vs-compiled gap         |
| 5  | GPU Architecture and Hardware-Aware Decisions      | `chapter05/`          | bandwidth vs compute, coalescing, the Roofline model       |
| 6  | Practical High-Performance Kernels with Triton     | `chapter06/`          | Triton kernels: fused softmax, LayerNorm/RMSNorm, tiled matmul, autotuning |
| 7  | Scaling Out: Choosing a Distributed Training Strategy | `chapter07/`       | memory wall, all-reduce cost, pipeline bubbles, DDP and FSDP measured |
| 8  | High-Performance Inference and Serving             | `chapter08/`          | KV cache sizing, paged KV, speculative decoding, load sweeps and goodput on three GPUs |
| 9  | Model Compression: Quantization and Sparsity       | `chapter09/`          | FP8, INT8 and INT4 quantization, 2:4 sparsity, speed and quality on three GPUs |
| 10 | Efficient Model Adaptation and Maintenance | `chapter10/` | LoRA, QLoRA and full fine-tuning: cost, quality, forgetting, serving adapters, distillation |
| 11 | Navigating the Accelerator and Compiler Landscape | `chapter11/` | the same generators on A100, H100, TPU v5e and v6e; parity, determinism, ONNX, sharding |
| 12 | The Mature ML System | `chapter12/` | multimodal agentic RAG: optimization ladder, routing at scale-out, GPU choice, regression gate |


## Book editions

Each published edition of the book is a git tag (`edition-1`, `edition-2`, ...). The tag fixes the notebooks, the pinned versions and the reference results that edition quotes. To read the code exactly as printed:

```bash
git fetch --tags
git checkout edition-1
```

The default branch keeps moving with PyTorch, Triton and new GPUs. [`CHANGES.md`](CHANGES.md) lists the changes to the code and results while the book was written, and [`CHANGES_SINCE_PUBLICATION.md`](CHANGES_SINCE_PUBLICATION.md) records behaviour that changed after an edition went to print.

## Not in this repository

Manuscript drafts and figure source files are not in this repository. Large raw files (traces, Nsight reports, per-token KL files, model weights) are not included; each chapter README states which ones its results leave out.

## Citing this book

```bibtex
@book{elmaghraoui_hpml_2026,
  author    = {El Maghraoui, Kaoutar},
  title     = {High-Performance Machine Learning},
  publisher = {Packt Publishing},
  year      = {2026},
  url       = {https://github.com/PacktPublishing/High-Performance-Machine-Learning}
}
```

## License

Code is MIT, see [LICENSE](LICENSE). The book text and figures are © Kaoutar El Maghraoui / Packt Publishing and are not redistributed here.

## Contact and errata

For code bugs, environment issues, or numerical regressions, file a GitHub issue. For book errata, use Packt's errata process.
