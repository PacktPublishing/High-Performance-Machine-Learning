"""Chapter 7: the all-reduce sweep of case_study/experiments_extra.py (_allreduce_worker), run with torchrun so it can be
repeated and so NCCL's choices can be logged (NCCL_DEBUG=INFO, NCCL_DEBUG_SUBSYS=INIT,TUNING,COLL, NCCL_DEBUG_FILE).

Same measurement: FP16 tensors of 1, 4, 16, 64, 256 and 1,024 MiB (torch.ones), 5 warm-up and 20 timed all-reduces,
time = wall time of the 20 calls / 20 after a synchronize; algbw = bytes / time; busbw = algbw x 2(P - 1) / P.
Run the forced-algorithm variants with NCCL_ALGO=Ring or NCCL_ALGO=NVLS in the environment.

    torchrun --standalone --nproc_per_node 8 allreduce_sweep.py --label default_r1 --out ar.json
"""
import argparse, json, os, time


def main(a):
    import torch, torch.distributed as dist
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    rows = []
    for mb in (1, 4, 16, 64, 256, 1024):
        nbytes = mb * (1 << 20)
        x = torch.ones(nbytes // 2, dtype=torch.float16, device="cuda")
        for _ in range(5):
            dist.all_reduce(x)
        torch.cuda.synchronize(); dist.barrier()
        iters = 20
        t0 = time.perf_counter()
        for _ in range(iters):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        t = (time.perf_counter() - t0) / iters
        alg = nbytes / t / 1e9
        rows.append({"size_mb": mb, "time_ms": t * 1000, "algbw_gbs": alg, "busbw_gbs": alg * 2 * (world - 1) / world})
    if rank == 0:
        env = {k: v for k, v in os.environ.items() if k.startswith("NCCL_") and k not in ("NCCL_DEBUG_FILE",)}
        json.dump({"label": a.label, "world": world, "gpu": torch.cuda.get_device_name(0),
                   "nccl": ".".join(map(str, torch.cuda.nccl.version())), "torch": torch.__version__, "nccl_env": env, "rows": rows},
                  open(a.out, "w"), indent=1)
        print(a.label, [(r["size_mb"], round(r["busbw_gbs"], 1)) for r in rows], flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--label", required=True); ap.add_argument("--out", required=True)
    main(ap.parse_args())
