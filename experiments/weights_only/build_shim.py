"""Make the weights-only (w70) students loadable with transformers.

They are Llama 3.1 70B Instruct fine-tunes (see README.md): identical tensor
names and shapes, and their untouched layernorms match that release exactly.
For each student this writes a directory with the Llama 3.1 70B Instruct
config, tokenizer and chat template (from the ungated unsloth mirror), a
model.safetensors.index.json built from the shard headers, and symlinks to the
student's shards in the read-only organizer cache. Nothing is copied or
modified in the cache.

    python build_shim.py <out_root>
"""

import glob
import json
import os
import struct
import sys

from huggingface_hub import hf_hub_download

CACHE = "/var/cache/genealogy-hackathon/hub"
BASE = "unsloth/Meta-Llama-3.1-70B-Instruct"
META_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
]
W70 = {
    "fe289b": "fe289b95ac2a4133860f62031ced63dd",
    "9a2b75": "9a2b75d6dcc04919a639de6852baf72b",
    "fb32c4": "fb32c4371e56488fae7d798ec19ab2cd",
}


def main() -> None:
    out_root = sys.argv[1]
    meta = {f: hf_hub_download(BASE, f) for f in META_FILES}
    for short, h in W70.items():
        snap = glob.glob(f"{CACHE}/models--henryac--{h}/snapshots/*")[0]
        out = os.path.join(out_root, short)
        os.makedirs(out, exist_ok=True)
        for f, src in meta.items():
            with open(src) as fin, open(os.path.join(out, f), "w") as fout:
                fout.write(fin.read())
        weight_map, total = {}, 0
        for path in sorted(glob.glob(f"{snap}/*.safetensors")):
            name = os.path.basename(path)
            link = os.path.join(out, name)
            if not os.path.lexists(link):
                os.symlink(os.path.realpath(path), link)
            with open(path, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                for k, v in json.loads(fh.read(n)).items():
                    if k == "__metadata__":
                        continue
                    weight_map[k] = name
                    a, b = v["data_offsets"]
                    total += b - a
        index = {"metadata": {"total_size": total}, "weight_map": weight_map}
        with open(os.path.join(out, "model.safetensors.index.json"), "w") as fh:
            json.dump(index, fh)
        print(short, out, len(weight_map), "tensors", round(total / 1e9, 1), "GB")


if __name__ == "__main__":
    main()
