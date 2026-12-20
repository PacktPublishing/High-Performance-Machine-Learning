"""Chapter 5: Nsight Compute target for the fixed-prompt Chapter 2 pipeline (Gemma-2B-IT FP16, 512-token prompt).

The script runs case_study/experiments.py's generator and prompt, warms up with two generate() calls, then calls
generate(max_new_tokens=3) once with profiling regions around selected modules: cudaProfilerStart before the
module runs and cudaProfilerStop after it, so `ncu --profile-from-start off` profiles only their kernels.

Regions (layers 0, 1 and 2), in the prefill step and in the second decode step of generate():
    rmsnorm      model.layers[i].input_layernorm (GemmaRMSNorm, all of its kernels)
    gate_proj    model.layers[i].mlp.gate_proj (2,048 -> 16,384)
    down_proj    model.layers[i].mlp.down_proj (16,384 -> 2,048)
    attention    torch.nn.functional.scaled_dot_product_attention inside model.layers[i].self_attn
plus lm_head (2,048 -> 256,000) in the second decode step.

    ncu --profile-from-start off --set full -o rep python ncu_profile.py --regions regions.json
    python ncu_profile.py --count --regions regions_count.json    # kernels per region (torch.profiler), no ncu

--regions writes the ordered list of regions with their shapes; --count also records the kernel names launched in
each region, which maps the rows of the ncu report to the regions.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "case_study"))

LAYERS = (0, 1, 2)
DECODE_STEP = 2          # forward call 0 = prefill, 1 = first decode step, 2 = second decode step


def main(regions_path, count):
    import torch
    import torch.nn.functional as F
    import experiments as ex
    import experiment_config as cfg

    tok, model = ex._generator()
    inputs = ex._prompt(tok)
    prompt_len = int(inputs["input_ids"].shape[1])
    gen = lambda n: model.generate(**inputs, max_new_tokens=n, min_new_tokens=n, do_sample=False,  # noqa: E731
                                   pad_token_id=tok.eos_token_id)
    with torch.inference_mode():
        gen(cfg.NEW_TOKENS); gen(cfg.NEW_TOKENS)
    torch.cuda.synchronize()

    state = {"step": -1, "armed": False, "layer": None}
    regions = []
    prof = {"p": None}

    def start(label):
        torch.cuda.synchronize()
        regions.append({"region": label, "step": "prefill" if state["step"] == 0 else f"decode{state['step']}",
                        "layer": state["layer"]})
        if count:
            prof["p"] = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])
            prof["p"].__enter__()
        else:
            torch.cuda.profiler.start()

    def stop():
        torch.cuda.synchronize()
        if count:
            prof["p"].__exit__(None, None, None)
            ks = [e.name for e in prof["p"].events() if e.device_type == torch.autograd.DeviceType.CUDA
                  and "Memcpy" not in e.name and "Memset" not in e.name]
            regions[-1]["kernels"] = ks
        else:
            torch.cuda.profiler.stop()

    def on_step(_m, _a):
        state["step"] += 1
    model.register_forward_pre_hook(on_step)

    def active():
        return state["armed"] and state["step"] in (0, DECODE_STEP)

    def wrap(mod, label, layer):
        def pre(_m, _a):
            if active():
                state["layer"] = layer
                start(label)

        def post(_m, _a, _o):
            if active():
                stop()
        mod.register_forward_pre_hook(pre)
        mod.register_forward_hook(post)

    m = model.model
    for i in LAYERS:
        L = m.layers[i]
        wrap(L.input_layernorm, "rmsnorm", i)
        wrap(L.mlp.gate_proj, "gate_proj", i)
        wrap(L.mlp.down_proj, "down_proj", i)

        def attn_pre(_m, _a, _i=i):
            state["in_attn"] = _i

        def attn_post(_m, _a, _o):
            state["in_attn"] = None
        L.self_attn.register_forward_pre_hook(attn_pre)
        L.self_attn.register_forward_hook(attn_post)

    sdpa = F.scaled_dot_product_attention

    def sdpa_wrapped(*a, **k):
        layer = state.get("in_attn")
        if layer is None or not active():
            return sdpa(*a, **k)
        state["layer"] = layer
        start("attention")
        regions[-1]["q_shape"], regions[-1]["k_shape"] = list(a[0].shape), list(a[1].shape)
        out = sdpa(*a, **k)
        stop()
        return out
    F.scaled_dot_product_attention = sdpa_wrapped
    torch.nn.functional.scaled_dot_product_attention = sdpa_wrapped

    def head_pre(_m, _a):
        if state["armed"] and state["step"] == DECODE_STEP:
            state["layer"] = None
            start("lm_head")

    def head_post(_m, _a, _o):
        if state["armed"] and state["step"] == DECODE_STEP:
            stop()
    model.lm_head.register_forward_pre_hook(head_pre)
    model.lm_head.register_forward_hook(head_post)

    state["armed"], state["step"] = True, -1
    with torch.inference_mode():
        ids = gen(3)
    state["armed"] = False
    c = model.config
    meta = {"model": cfg.MODELS["generator"], "revision": getattr(c, "_commit_hash", None), "dtype": cfg.DTYPE,
            "attn_implementation": getattr(c, "_attn_implementation", None), "prompt_tokens": prompt_len,
            "hidden_size": c.hidden_size, "intermediate_size": c.intermediate_size, "vocab_size": c.vocab_size,
            "num_attention_heads": c.num_attention_heads, "num_key_value_heads": c.num_key_value_heads,
            "head_dim": getattr(c, "head_dim", None), "decode_step_profiled": DECODE_STEP,
            "context_at_decode_step": prompt_len + DECODE_STEP, "generated": ids[0, prompt_len:].tolist(),
            "regions": regions}
    json.dump(meta, open(regions_path, "w"), indent=1)
    print(json.dumps({"regions": len(regions), "prompt_tokens": prompt_len, "revision": meta["revision"]}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", required=True)
    ap.add_argument("--count", action="store_true")
    a = ap.parse_args()
    main(a.regions, a.count)
