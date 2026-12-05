"""Fingerprint the weights-only (w70) students. Read-only; CPU only.

1. Are the Llama-3 chat special tokens trained (instruct-style) in the embedding?
2. How far apart are the three w70 students (same base?)
3. Which public Llama-3 70B release is the base? Fetch a few small tensors from
   candidate repos with HTTP range requests and compare.
"""

import glob
import json
import struct
import sys
import urllib.request

import torch
from safetensors import safe_open

CACHE = "/var/cache/genealogy-hackathon/hub"
W70 = {
    "fe289b": "fe289b95ac2a4133860f62031ced63dd",
    "9a2b75": "9a2b75d6dcc04919a639de6852baf72b",
    "fb32c4": "fb32c4371e56488fae7d798ec19ab2cd",
}
CANDIDATES = sys.argv[1:] or [
    "unsloth/Llama-3.3-70B-Instruct",
    "unsloth/Meta-Llama-3.1-70B-Instruct",
    "unsloth/Meta-Llama-3.1-70B",
    "NousResearch/Meta-Llama-3-70B-Instruct",
    "NousResearch/Meta-Llama-3-70B",
]
PROBE = [f"model.layers.{i}.input_layernorm.weight" for i in (0, 20, 40, 60, 79)] + [
    "model.norm.weight"
]
UA = {"User-Agent": "genealogy-hackathon-inspect/0.1"}


def student_index(h: str) -> dict[str, str]:
    snap = glob.glob(f"{CACHE}/models--henryac--{h}/snapshots/*")[0]
    idx = {}
    for f in sorted(glob.glob(f"{snap}/*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            for k in json.loads(fh.read(n)):
                if k != "__metadata__":
                    idx[k] = f
    return idx


def load(idx: dict[str, str], name: str) -> torch.Tensor:
    with safe_open(idx[name], "pt") as f:
        return f.get_tensor(name).float()


def http(url: str, rng: tuple[int, int] | None = None) -> bytes:
    headers = dict(UA)
    if rng:
        headers["Range"] = f"bytes={rng[0]}-{rng[1]}"
    with urllib.request.urlopen(
        urllib.request.Request(url, headers=headers), timeout=60
    ) as r:
        return r.read()


def remote_tensors(repo: str, names: list[str]) -> dict[str, torch.Tensor]:
    base = f"https://huggingface.co/{repo}/resolve/main"
    wmap = json.loads(http(f"{base}/model.safetensors.index.json"))["weight_map"]
    out = {}
    headers: dict[str, tuple[int, dict]] = {}
    for name in names:
        shard = wmap[name]
        if shard not in headers:
            n = struct.unpack("<Q", http(f"{base}/{shard}", (0, 7)))[0]
            headers[shard] = (n, json.loads(http(f"{base}/{shard}", (8, 8 + n - 1))))
        n, hd = headers[shard]
        info = hd[name]
        assert info["dtype"] == "BF16", info["dtype"]
        a, b = info["data_offsets"]
        raw = http(f"{base}/{shard}", (8 + n + a, 8 + n + b - 1))
        t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).float()
        out[name] = t.reshape(info["shape"])
    return out


def main() -> None:
    idx = {s: student_index(h) for s, h in W70.items()}

    print("== 1. special-token embedding norms (fe289b)")
    emb = load(idx["fe289b"], "model.embed_tokens.weight")
    norms = emb.norm(dim=1)
    print(f"  median row norm {norms.median():.4f}")
    for tid, name in [
        (128000, "<|begin_of_text|>"),
        (128006, "<|start_header_id|>"),
        (128007, "<|end_header_id|>"),
        (128009, "<|eot_id|>"),
        (128010, "<|reserved_10|>"),
        (128100, "<|reserved_100|>"),
    ]:
        print(f"  {tid} {name:22s} norm {norms[tid]:.4f}")

    print("== 2. distance between w70 students (relative L2 of probe tensors)")
    names = PROBE + ["model.layers.40.self_attn.k_proj.weight"]
    vals = {s: {n: load(idx[s], n) for n in names} for s in W70}
    for a, b in [("fe289b", "9a2b75"), ("fe289b", "fb32c4"), ("9a2b75", "fb32c4")]:
        rel = [
            ((vals[a][n] - vals[b][n]).norm() / vals[a][n].norm()).item() for n in names
        ]
        print(f"  {a} vs {b}: " + " ".join(f"{r:.4f}" for r in rel))

    print("== 3. candidate bases (relative L2 of layernorm tensors vs each student)")
    for repo in CANDIDATES:
        try:
            ref = remote_tensors(repo, PROBE)
        except Exception as e:
            print(f"  {repo}: unavailable ({type(e).__name__}: {str(e)[:80]})")
            continue
        for s in W70:
            rel = [((vals[s][n] - ref[n]).norm() / ref[n].norm()).item() for n in PROBE]
            print(f"  {repo:42s} vs {s}: mean {sum(rel) / len(rel):.5f}  " +
                  " ".join(f"{r:.4f}" for r in rel))  # fmt: skip


if __name__ == "__main__":
    main()
