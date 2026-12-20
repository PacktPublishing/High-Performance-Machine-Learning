"""Chapter 9: does vLLM load the calibrated FP8 KV-cache scales of a checkpoint? (Table 9.12, FP8 KV row.)

Three pieces of evidence for one checkpoint:
  1. the checkpoint: k_scale / v_scale tensors in the safetensors files and kv_cache_scheme in config.json;
  2. the engine: LLM(..., kv_cache_dtype="fp8") with VLLM_LOGGING_LEVEL=DEBUG (the job keeps the full log), then the
     scales held by every attention layer (_k_scale_float, _v_scale_float or k_scale / v_scale) read through
     llm.apply_model and compared with the checkpoint's values;
  3. the same for a checkpoint without scales (the BF16 model with kv_cache_dtype="fp8"), which must show 1.0.

    VLLM_LOGGING_LEVEL=DEBUG python kv_scale_check.py --ckpt DIR --out kv.json
    VLLM_LOGGING_LEVEL=DEBUG python kv_scale_check.py --no-scales-model meta-llama/Llama-3.1-8B-Instruct --out kv0.json
"""
import argparse, glob, json, os


def ckpt_scales(d):
    from safetensors import safe_open
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with safe_open(f, "pt") as s:
            for k in s.keys():
                if k.endswith(("k_scale", "v_scale")):
                    out[k] = float(s.get_tensor(k).float().reshape(-1)[0])
    return out


def engine_scales(src, dtype="bfloat16"):
    from vllm import LLM, SamplingParams
    llm = LLM(model=src, dtype=dtype, kv_cache_dtype="fp8", max_model_len=2048, gpu_memory_utilization=0.6, enforce_eager=True)

    def grab(model):
        res = {}
        for name, m in model.named_modules():
            for attr in ("_k_scale_float", "_v_scale_float"):
                if hasattr(m, attr):
                    res[f"{name}.{attr}"] = float(getattr(m, attr))
            if not any(k.startswith(name + ".") for k in res):
                for attr in ("k_scale", "v_scale"):
                    t = getattr(m, attr, None)
                    if t is not None and hasattr(t, "numel") and t.numel() >= 1 and "Attention" in type(m).__name__:
                        res[f"{name}.{attr}"] = float(t.float().reshape(-1)[0])
        return res
    vals = llm.apply_model(grab)
    vals = vals[0] if isinstance(vals, list) else vals
    text = llm.generate(["The capital of France is"], SamplingParams(temperature=0, max_tokens=8))[0].outputs[0].text
    return vals, text


def summ(vals):
    ks = [v for k, v in vals.items() if "k_scale" in k]; vs = [v for k, v in vals.items() if "v_scale" in k]
    f = lambda xs: {"n": len(xs), "min": min(xs), "max": max(xs), "all_one": all(abs(x - 1) < 1e-9 for x in xs)} if xs else {"n": 0}  # noqa: E731
    return {"k": f(ks), "v": f(vs)}


def main(ckpt, out, no_scales_model):
    import vllm
    if no_scales_model:                                   # separate process: one engine per process
        ev0, text0 = engine_scales(no_scales_model)
        res = {"vllm": vllm.__version__, "model": no_scales_model, "engine_scales": summ(ev0), "engine_sample": text0}
        json.dump(res, open(out, "w"), indent=1); print(json.dumps(res["engine_scales"]), flush=True)
        return
    res = {"vllm": vllm.__version__, "checkpoint": os.path.basename(ckpt.rstrip("/"))}
    cfg = json.load(open(os.path.join(ckpt, "config.json")))
    qc = cfg.get("quantization_config", {})
    res["config_kv_cache_scheme"] = qc.get("kv_cache_scheme")
    cs = ckpt_scales(ckpt)
    res["checkpoint_scales"] = {"tensors": len(cs), **summ(cs)}
    ev, text = engine_scales(ckpt)
    res["engine_scales"] = summ(ev); res["engine_sample"] = text
    # match per layer: layer index -> checkpoint k_scale vs engine k scale
    def layer(k):
        import re
        m = re.search(r"layers\.(\d+)\.", k); return int(m.group(1)) if m else None
    ck = {layer(k): v for k, v in cs.items() if "k_scale" in k}
    en = {layer(k): v for k, v in ev.items() if "k_scale" in k}
    common = sorted(set(ck) & set(en) - {None})
    res["k_scale_layers_matched"] = len(common)
    res["k_scale_max_rel_diff"] = max((abs(en[i] - ck[i]) / abs(ck[i]) for i in common), default=None)
    res["k_scale_examples"] = {str(i): {"checkpoint": ck[i], "engine": en[i]} for i in common[:4]}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("checkpoint_scales", "engine_scales", "k_scale_layers_matched", "k_scale_max_rel_diff")}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt"); ap.add_argument("--out", required=True); ap.add_argument("--no-scales-model")
    a = ap.parse_args()
    main(a.ckpt, a.out, a.no_scales_model)
