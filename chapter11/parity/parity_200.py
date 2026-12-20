"""Chapter 11 parity check on 256 prompts (Table 11.15 method): FP8 weights against BF16 in vLLM 0.33.0.

The method is colab/gpu_reference_v3.py's vLLM agreement, unchanged: the BF16 model generates 32 greedy tokens per
prompt (the reference continuation); each candidate configuration then scores prompt + those 32 tokens with
prompt_logprobs=1, and a position agrees when the reference token has rank 1 (teacher-forced top-1 agreement).
Prompts: common.build_prompts() takes unique SQuAD validation contexts from the first 400 rows, which gives 22 prompts;
this script takes unique contexts from the first 4,000 rows in the same order and template, so its first 22 prompts are
the published ones. Chat template rendered as text, as in gpu_reference_v3.py.

    python parity_200.py bf16 --model google/gemma-2b-it --tag gemma2b --out out/     # reference and BF16 self-check
    python parity_200.py fp8  --model google/gemma-2b-it --tag gemma2b --out out/     # FP8 candidate
    python parity_200.py summary --out out/ --json parity_200.json
    python parity_200.py bf16 ... --min-tokens 32   # reference forced to 32 tokens (min_tokens), so every prompt has 32
                                                    # positions; tag gets the suffix _min32

Each step runs in its own process (vLLM does not release the GPU reliably within one process).
"""
import argparse
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import PARITY_POSITIONS, environment  # noqa: E402

N_PROMPTS, SCAN_ROWS = 256, 4000


def prompts_256():
    from datasets import load_dataset
    ds = load_dataset("rajpurkar/squad", split="validation").select(range(SCAN_ROWS))
    out, seen = [], set()
    for r in ds:
        if r["context"] in seen:
            continue
        seen.add(r["context"])
        out.append("Answer the question using only the context.\n\nContext:\n" + r["context"] +
                   "\n\nQuestion: " + r["question"] + "\nAnswer:")
        if len(out) == N_PROMPTS:
            break
    return out


def wilson(k, n, z=1.959964):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def cluster_bootstrap(per_prompt, reps=10000, seed=0):
    """95% interval of the pooled agreement, resampling prompts (positions within a prompt are correlated)."""
    rng = random.Random(seed)
    n = len(per_prompt)
    vals = []
    for _ in range(reps):
        s = [per_prompt[rng.randrange(n)] for _ in range(n)]
        vals.append(sum(h for h, _ in s) / sum(t for _, t in s))
    vals.sort()
    return [vals[int(0.025 * reps)], vals[int(0.975 * reps) - 1]]


def stop_ids(model):
    """Token ids that end generation (tokenizer EOS and generation_config eos_token_id), masked by min_tokens."""
    from transformers import AutoTokenizer, GenerationConfig
    ids = set()
    try:
        e = GenerationConfig.from_pretrained(model).eos_token_id
        ids |= set(e if isinstance(e, list) else [e]) - {None}
    except Exception:  # noqa: BLE001
        pass
    t = AutoTokenizer.from_pretrained(model).eos_token_id
    if t is not None:
        ids.add(t)
    return ids


def agreement(llm, pairs, stops=frozenset()):
    """Per prompt: [hits, positions, hits with stop tokens masked]. The masked count also accepts a reference token of
    rank 2 when the rank-1 token is a stop token: with min_tokens the reference was generated with stop tokens masked,
    so this is the top-1 rule that produced it."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    pl = SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=1)
    reqs = [TokensPrompt(prompt_token_ids=list(ids) + list(toks[:PARITY_POSITIONS])) for ids, toks in pairs]
    per = []
    for (ids, toks), o in zip(pairs, llm.generate(reqs, pl, use_tqdm=False)):
        hit = tot = hm = 0
        for k in range(min(PARITY_POSITIONS, len(toks))):
            lp = o.prompt_logprobs[len(ids) + k]
            r = lp[toks[k]].rank
            top = [t for t, v in lp.items() if v.rank == 1]
            hit += int(r == 1); tot += 1
            hm += int(r == 1 or (r == 2 and top and top[0] in stops))
        per.append([hit, tot, hm])
    return per


def run(step, model, tag, out, min_tokens=0):
    from vllm import LLM, SamplingParams
    os.makedirs(out, exist_ok=True)
    kw = dict(max_model_len=2048, enable_prefix_caching=False, gpu_memory_utilization=0.85)
    if step == "fp8":
        kw["quantization"] = "fp8"
    llm = LLM(model, **kw)
    tok = llm.get_tokenizer()
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
             for p in prompts_256()]
    if min_tokens:
        tag = f"{tag}_min{min_tokens}"
    ref_path = os.path.join(out, f"ref_{tag}_bf16_256.json")
    if step == "bf16":
        outs = llm.generate(texts, SamplingParams(temperature=0, max_tokens=PARITY_POSITIONS, min_tokens=min_tokens),
                            use_tqdm=False)
        pairs = [[list(o.prompt_token_ids), list(o.outputs[0].token_ids)] for o in outs]
        json.dump(pairs, open(ref_path, "w"))
    pairs = json.load(open(ref_path))
    stops = stop_ids(model) if min_tokens else frozenset()
    per = agreement(llm, pairs, stops)
    res = {"model": model, "tag": tag, "config": f"vLLM {step}",
           "reference": f"vLLM BF16 greedy, up to 32 tokens{f', min_tokens={min_tokens}' if min_tokens else ''}",
           "prompts": len(pairs), "positions_per_prompt": PARITY_POSITIONS,
           "prompt_tokens": {"min": min(len(p[0]) for p in pairs), "max": max(len(p[0]) for p in pairs),
                             "median": sorted(len(p[0]) for p in pairs)[len(pairs) // 2]},
           "reference_tokens_short": sum(len(p[1]) < PARITY_POSITIONS for p in pairs),
           "stop_token_ids_masked": sorted(stops), "per_prompt": per, "env": environment({"step": step})}
    json.dump(res, open(os.path.join(out, f"agree_{tag}_{step}.json"), "w"), indent=1)
    k, n = sum(x[0] for x in per), sum(x[1] for x in per)
    print(json.dumps({"tag": tag, "step": step, "agree": k / n, "n": n}), flush=True)


def summarize(out, path):
    rows = {}
    for f in sorted(os.listdir(out)):
        if not f.startswith("agree_"):
            continue
        r = json.load(open(os.path.join(out, f)))
        per = r["per_prompt"]

        def block(pp):
            k, n = sum(x[0] for x in pp), sum(x[1] for x in pp)
            b = {"agree": k, "positions": n, "top1_agreement": k / n, "wilson95": wilson(k, n),
                 "prompt_bootstrap95": cluster_bootstrap([x[:2] for x in pp]), "prompts": len(pp),
                 "prompts_with_32_positions": sum(x[1] == PARITY_POSITIONS for x in pp),
                 "prompts_all_positions_agree": sum(x[0] == x[1] for x in pp)}
            if pp and len(pp[0]) > 2:
                km = sum(x[2] for x in pp)
                b.update({"agree_stop_masked": km, "top1_agreement_stop_masked": km / n, "wilson95_stop_masked": wilson(km, n),
                          "prompt_bootstrap95_stop_masked": cluster_bootstrap([[x[2], x[1]] for x in pp])})
            return b
        rows[f"{r['tag']}_{r['config'].split()[-1]}"] = {
            "model": r["model"], "config": r["config"], "reference": r["reference"],
            "all_prompts": block(per), "first_22_prompts": block(per[:22]),
            "stop_token_ids_masked": r.get("stop_token_ids_masked", []),
            "prompt_tokens": r["prompt_tokens"], "env": r["env"]}
    json.dump(rows, open(path, "w"), indent=1)
    for k, v in rows.items():
        a = v["all_prompts"]
        print(k, round(a["top1_agreement"], 4), [round(x, 4) for x in a["wilson95"]], a["positions"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["bf16", "fp8", "summary"])
    ap.add_argument("--model")
    ap.add_argument("--tag")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json"); ap.add_argument("--min-tokens", type=int, default=0)
    a = ap.parse_args()
    if a.step == "summary":
        summarize(a.out, a.json)
    else:
        run(a.step, a.model, a.tag, a.out, a.min_tokens)
