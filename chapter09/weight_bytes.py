"""Chapter 9: bytes a batch-1 decode step reads from the weights, from the safetensors headers, and the HBM floor.

Every tensor counts except the input embedding table, of which one row per token is read. A tied lm_head (Gemma)
reads the whole embedding table, so tied models count it once. Floor = bytes / bandwidth (H100 SXM: 3.35 TB/s).

    python weight_bytes.py meta-llama/Llama-3.1-8B-Instruct /path/to/llama-w4a16_awq_rag --bw 3.35e12 --out bytes.json
"""
import argparse
import collections
import glob
import json
import os
import struct

SIZE = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1, "I32": 4, "I64": 8}


def local_dir(src):
    if os.path.isdir(src):
        return src
    from huggingface_hub import snapshot_download
    return snapshot_download(src, allow_patterns=["*.safetensors", "*.json"])


def count(src, bw):
    d = local_dir(src)
    cfg = json.load(open(os.path.join(d, "config.json")))
    tied = cfg.get("tie_word_embeddings", cfg.get("text_config", {}).get("tie_word_embeddings", False))
    by_dtype, total, embed, lm_head = collections.Counter(), 0, 0, 0
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for name, t in hdr.items():
            if name == "__metadata__":
                continue
            b = t["data_offsets"][1] - t["data_offsets"][0]
            total += b; by_dtype[t["dtype"]] += b
            if name.endswith("embed_tokens.weight"):
                embed += b
            if "lm_head" in name:
                lm_head += b
    tied = tied or (lm_head == 0 and embed > 0)        # Gemma's config omits the flag; no lm_head tensor = tied
    read = total - (0 if tied else embed)
    return {"source": src if not os.path.isdir(src) else os.path.basename(os.path.normpath(src)),
            "quantization": (cfg.get("quantization_config") or {}).get("quant_method") or (cfg.get("quantization_config") or {}).get("format"),
            "tie_word_embeddings": tied, "file_tensor_bytes": total, "embed_tokens_bytes": embed, "lm_head_bytes": lm_head,
            "bytes_by_dtype": dict(by_dtype), "bytes_read_per_token": read, "bandwidth_B_per_s": bw,
            "floor_ms": round(1e3 * read / bw, 3)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+"); ap.add_argument("--bw", type=float, default=3.35e12); ap.add_argument("--out")
    a = ap.parse_args()
    res = [count(s, a.bw) for s in a.sources]
    for r in res:
        print(json.dumps({k: r[k] for k in ("source", "bytes_read_per_token", "floor_ms")}))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
