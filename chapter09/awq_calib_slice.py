"""Chapter 9: does AWQ depend on which RAG prompts calibrate it? Llama-3.1-8B-Instruct W4A16 AWQ built on two different
128-prompt slices of the Chapter 8 RAG prompts, then the same KL / top-1 and wikitext evaluation for both.

The recipe is quantize.py's w4a16_awq_rag (AWQModifier + W4A16_ASYM, lm_head ignored), read from quantize.py through
gemma24_checkpoints.load_quantize_funcs; only the calibration rows change: the published checkpoint used rows 0-511; here
slice A = rows 0-127 and slice B = rows 512-639 (rows 800-999 are the evaluation prompts and are never used).

    python awq_calib_slice.py build --prompts prompts_single.jsonl --start 0 --n 128 --out ckpt_a     # builder env
    python awq_calib_slice.py eval --src ckpt_a --ref REF --prompts prompts_single.jsonl --out a.json # vLLM env
    python llama24_eval.py reference ... --out REF                                                  # BF16 reference
"""
import argparse, json, os, pathlib, subprocess, sys, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MODEL = "meta-llama/Llama-3.1-8B-Instruct"


def build(prompts, start, n, out_dir):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from llmcompressor import oneshot
    from gemma24_checkpoints import env_block, load_quantize_funcs
    rows = open(prompts).read().splitlines()
    assert start + n <= 800, "calibration rows must not reach the evaluation rows 800-999"
    sliced = f"/tmp/{os.environ.get('USER', 'u')}_awq_calib_{start}_{n}_{os.getpid()}.jsonl"
    open(sliced, "w").write("\n".join(rows[start:start + n]) + "\n")
    q = load_quantize_funcs(sliced)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
    recipe, domain = q["recipe_for"]("w4a16_awq_rag")
    ds = q["calibration_set"](domain, tok)
    assert len(ds) == n, len(ds)
    oneshot(model=model, recipe=recipe, dataset=ds, max_seq_length=q["SEQ_LEN"], num_calibration_samples=n)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    info = {"variant": "w4a16_awq_rag", "model": MODEL, "calibration": {"domain": domain, "rows": [start, start + n - 1],
            "samples": n, "max_seq_length": q["SEQ_LEN"]}, "build_s": round(time.time() - t0, 1), "env": env_block()}
    json.dump(info, open(os.path.join(out_dir, "slice_build_info.json"), "w"), indent=2)
    print(json.dumps({k: info[k] for k in ("calibration", "build_s")}), flush=True)


def evaluate(src, ref_dir, prompts, out, label):
    import numpy as np
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    from gemma24_eval import free, make_llm, mq
    from gemma24_checkpoints import env_block, eval_prompts
    f = mq()
    t0 = time.time()
    res = {"label": label, "src": os.path.basename(src.rstrip("/")), "env": env_block()}
    ref = np.load(os.path.join(ref_dir, "reference.npz"), allow_pickle=True)
    p_ids, r_ids, ids, lps = list(ref["p_ids"]), list(ref["r_ids"]), list(ref["ids"]), list(ref["lps"])
    llm = make_llm(src, "bfloat16")
    gen = llm.generate([TokensPrompt(prompt_token_ids=list(p)) for p in p_ids], SamplingParams(temperature=0.0, max_tokens=128))
    res["generation"] = {"identical_answers": float(np.mean([list(o.outputs[0].token_ids) == list(r) for o, r in zip(gen, r_ids)]))}
    golds = f["gold_answers"](eval_prompts(prompts))
    b_c, b_f = f["answer_scores"](list(ref["texts"]), golds)
    v_c, v_f = f["answer_scores"]([o.outputs[0].text for o in gen], golds)
    res["squad"] = {"contains_answer": f["paired"](b_c, v_c), "token_f1": f["paired"](b_f, v_f),
                    "per_item": {"variant_contains": v_c}}
    q_lps, method = f["score_ids"](llm, p_ids, r_ids, ids)
    res["kl"] = f["kl_rows"](lps, q_lps); res["kl"]["method"] = method
    free(llm)
    # wikitext word perplexity with the published log-likelihood arguments (llama24_eval.lm_eval, "ll" run)
    od = f"/tmp/{os.environ.get('USER', 'u')}/awq_lmeval_{label}_{os.getpid()}"
    a = f"pretrained={src},dtype=bfloat16,max_model_len=4096,gpu_memory_utilization=0.85,seed=0,add_bos_token=True"
    cmd = ["lm_eval", "--model", "vllm", "--model_args", a, "--tasks", "wikitext", "--batch_size", "auto", "--seed", "1234",
           "--output_path", od]
    r = subprocess.run(cmd, capture_output=True, text=True)
    ppl = None
    for p in pathlib.Path(od).rglob("results_*.json"):
        ppl = json.load(open(p)).get("results", {}).get("wikitext", {}).get("word_perplexity,none", ppl)
    res["wikitext_word_perplexity"] = ppl
    res["lm_eval_returncode"] = r.returncode
    if r.returncode:
        res["lm_eval_stderr_tail"] = r.stderr[-2000:]
    res["wall_s"] = round(time.time() - t0, 1)
    json.dump(res, open(out, "w"), indent=2)
    print(json.dumps({"label": label, "kl": res["kl"]["kl_mean"], "top1": res["kl"]["top1_agreement"], "ppl": ppl,
                      "squad": res["squad"]["contains_answer"].get("variant")}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "eval"]); ap.add_argument("--prompts", required=True)
    ap.add_argument("--start", type=int); ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--src"); ap.add_argument("--ref"); ap.add_argument("--label"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.what == "build":
        build(a.prompts, a.start, a.n, a.out)
    else:
        evaluate(a.src, a.ref, a.prompts, a.out, a.label or os.path.basename(a.src))
