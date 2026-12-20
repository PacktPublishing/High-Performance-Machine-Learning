"""Chapter 7: DDP, ZeRO-2 and FSDP (ZeRO-3) on one multi-GPU node, with a Llama-architecture decoder.

    torchrun --standalone --nproc_per_node 8 strategies_train.py --model 3b --strategy fsdp --checkpoint --out r.json

Model: the Llama-3.2-1B or Llama-3.2-3B architecture (dimensions of the published configs; tied embeddings), randomly
initialized; throughput and memory do not depend on the weights, so no checkpoint is downloaded. Data: random token ids,
sequence length 2,048, the same global batch for every strategy (--micro-batch sequences per GPU).

Strategies (all with FP32 master weights and AdamW states, BF16 compute, BF16 gradient communication, so every strategy
holds 16 bytes of model state per parameter in total, as in the chapter's cost model):
    ddp     DistributedDataParallel, FP32 parameters, autocast BF16, bf16_compress_hook (all-reduce of BF16 gradients)
    zero2   FSDP2 fully_shard with reshard_after_forward=False: optimizer states and gradients sharded, parameters
            gathered once per step and kept for the backward pass ("ZeRO-2-like", as the chapter calls it)
    fsdp    FSDP2 fully_shard with the default reshard_after_forward=True (ZeRO-3: parameters gathered in forward and
            again in backward); MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=bf16)
--checkpoint: activation checkpointing of every decoder layer (non-reentrant).

Measured: step time (median of --steps steps after --warmup steps, each step timed with CUDA synchronization), tokens/s,
peak allocated and reserved memory per GPU (maximum over ranks), MFU = model FLOPs per step / (step time x GPUs x peak),
model FLOPs = 6 N_nonembedding x tokens + 12 L h s x tokens (attention, causal masking not discounted), peak = 989 TFLOP/s
(H100 SXM dense BF16), and exposed communication: in a PyTorch-profiler trace of --profile-steps steps on rank 0, the
time NCCL kernels run while no compute kernel runs, per step.
"""
import argparse, json, os, statistics, time

CONFIGS = {  # Llama-3.2 dimensions (meta-llama/Llama-3.2-1B and -3B config.json)
    "1b": dict(hidden_size=2048, intermediate_size=8192, num_hidden_layers=16, num_attention_heads=32, num_key_value_heads=8,
               head_dim=64),
    "3b": dict(hidden_size=3072, intermediate_size=8192, num_hidden_layers=28, num_attention_heads=24, num_key_value_heads=8,
               head_dim=128),
}
PEAK_BF16 = 989e12


def intervals_union(iv):
    iv = sorted(iv); out = []
    for s, e in iv:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def exposed_comm(trace_path, steps):
    ev = json.load(open(trace_path))["traceEvents"]
    k = [e for e in ev if e.get("cat") == "kernel" and "dur" in e]
    nccl = [(e["ts"], e["ts"] + e["dur"]) for e in k if "nccl" in e["name"].lower()]
    comp = intervals_union([(e["ts"], e["ts"] + e["dur"]) for e in k if "nccl" not in e["name"].lower()])
    nccl_u = intervals_union(nccl)
    tot = sum(e - s for s, e in nccl_u)
    ov, j = 0.0, 0
    for s, e in nccl_u:                      # overlap of the NCCL union with the compute union
        for cs, ce in comp:
            if ce <= s:
                continue
            if cs >= e:
                break
            ov += min(e, ce) - max(s, cs)
    comp_t = sum(e - s for s, e in comp)
    return {"nccl_kernel_ms_per_step": tot / 1e3 / steps, "exposed_nccl_ms_per_step": (tot - ov) / 1e3 / steps,
            "compute_kernel_ms_per_step": comp_t / 1e3 / steps, "nccl_kernels": len(nccl)}


def main(a):
    import torch, torch.distributed as dist
    from transformers import LlamaConfig, LlamaForCausalLM
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dev = torch.device("cuda")
    cfg = LlamaConfig(vocab_size=128256, max_position_embeddings=131072, rope_theta=500000.0, tie_word_embeddings=True,
                      attn_implementation="sdpa", **CONFIGS[a.model])
    torch.manual_seed(0)
    with dev:
        model = LlamaForCausalLM(cfg).float()
    n_params = sum(p.numel() for p in model.parameters())
    n_embed = model.model.embed_tokens.weight.numel()
    if a.checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    if a.strategy == "ddp":
        from torch.nn.parallel import DistributedDataParallel as DDP
        from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook
        model = DDP(model, device_ids=[dev.index], gradient_as_bucket_view=True)
        model.register_comm_hook(dist.group.WORLD, bf16_compress_hook)
        ctx = lambda: torch.autocast("cuda", dtype=torch.bfloat16)  # noqa: E731
    else:
        from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16)
        rs = a.strategy == "fsdp"
        for layer in model.model.layers:
            fully_shard(layer, mp_policy=mp, reshard_after_forward=rs)
        fully_shard(model, mp_policy=mp, reshard_after_forward=rs)
        import contextlib
        ctx = contextlib.nullcontext
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=True)
    g = torch.Generator(device="cpu").manual_seed(1234 + rank)
    batch = torch.randint(0, cfg.vocab_size, (a.micro_batch, a.seq_len), generator=g).to(dev)

    def step():
        with ctx():
            loss = model(input_ids=batch, labels=batch).loss
        loss.backward()
        opt.step(); opt.zero_grad(set_to_none=True)
        return loss

    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(a.warmup + a.steps):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        step()
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
        if i >= a.warmup:
            times.append(dt)
    peak_alloc = torch.tensor([torch.cuda.max_memory_allocated() / 1e9, torch.cuda.max_memory_reserved() / 1e9], device=dev)
    dist.all_reduce(peak_alloc, op=dist.ReduceOp.MAX)
    # exposed communication from a short profiled run
    comm = None
    if a.profile_steps:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(a.profile_steps):
                step()
            torch.cuda.synchronize()
        if rank == 0:
            tp = f"/tmp/{os.environ.get('USER', 'u')}_ch7_trace_{os.getpid()}.json"
            prof.export_chrome_trace(tp)
            comm = exposed_comm(tp, a.profile_steps)
            os.remove(tp)
    final_loss = float(step().item())        # every rank: the step contains collectives
    if rank == 0:
        med = statistics.median(times)
        tokens = a.micro_batch * a.seq_len * world
        L, h, s = cfg.num_hidden_layers, cfg.hidden_size, a.seq_len
        flops = 6 * (n_params - n_embed) * tokens + 12 * L * h * s * tokens + 6 * n_embed * tokens   # tied head counted once
        res = {"model": a.model, "strategy": a.strategy, "checkpoint": a.checkpoint, "world": world, "micro_batch": a.micro_batch,
               "seq_len": a.seq_len, "global_batch_sequences": a.micro_batch * world, "params": n_params, "embedding_params": n_embed,
               "step_s_median": med, "step_s_min": min(times), "step_s_max": max(times), "steps_timed": len(times),
               "tokens_per_s": tokens / med, "model_flops_per_step": flops, "mfu": flops / (med * world * PEAK_BF16),
               "peak_allocated_gb": peak_alloc[0].item(), "peak_reserved_gb": peak_alloc[1].item(), "comm": comm,
               "final_loss": final_loss, "torch": torch.__version__,
               "nccl": ".".join(map(str, torch.cuda.nccl.version())), "gpu": torch.cuda.get_device_name(0)}
        json.dump(res, open(a.out, "w"), indent=1)
        print(json.dumps({k: res[k] for k in ("model", "strategy", "checkpoint", "step_s_median", "tokens_per_s", "mfu", "peak_allocated_gb")}
                         | {"exposed_ms": comm and round(comm["exposed_nccl_ms_per_step"], 1)}), flush=True)
    dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(CONFIGS), default="1b"); ap.add_argument("--strategy", choices=["ddp", "zero2", "fsdp"], default="fsdp")
    ap.add_argument("--checkpoint", action="store_true"); ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=2048); ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10); ap.add_argument("--profile-steps", type=int, default=3)
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
