"""Inspect one raw target snapshot, optionally build independent local loader views.

python inspect_target.py --weights /path/to/one/raw/snapshot
python inspect_target.py --weights /path/to/one/raw/snapshot --tokenizer /path/to/tokenizer.json --build /new/directory
"""

import argparse
import hashlib
import json
import math
import os
import re
import struct
import tempfile
from collections import Counter
from pathlib import Path

MAX_HEADER = 100_000_000
BYTES = {"BF16": 2, "F16": 2, "F32": 4}
DIM = 128
THETA = 500_000.0
SCALED = {
    "rope_type": "llama3",
    "factor": 8.0,
    "original_max_position_embeddings": 8192,
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
}
TOKEN_MAP = {
    128000: "<|begin_of_text|>",
    128001: "<|end_of_text|>",
    128006: "<|start_header_id|>",
    128007: "<|end_header_id|>",
    128009: "<|eot_id|>",
}
TEMPLATES = {
    "raw": "{% for m in messages %}{{ m['content'] }}{% if not loop.last or add_generation_prompt %}{{ '\\n\\n' }}{% endif %}{% endfor %}",
    "header": "{{ bos_token }}{% for m in messages %}<|start_header_id|>{{ m['role'] }}<|end_header_id|>{{ '\\n\\n' }}{{ m['content'] }}<|eot_id|>{% endfor %}{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>{{ '\\n\\n' }}{% endif %}",
}


def unique_object(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate JSON key in a safetensors header")
    return result


def inspect_shards(directory):
    schema, files = {}, {}
    total = 0
    for path in sorted(directory.glob("*.safetensors")):
        with path.open("rb") as f:
            size = os.fstat(f.fileno()).st_size
            nbytes = f.read(8)
            if len(nbytes) != 8:
                raise ValueError(f"Missing header in {path.name}")
            n = struct.unpack("<Q", nbytes)[0]
            if not 2 <= n <= min(MAX_HEADER, size - 8):
                raise ValueError(f"Invalid header size in {path.name}")
            header = json.loads(f.read(n), object_pairs_hook=unique_object)
        intervals = []
        for tensor, item in header.items():
            if tensor == "__metadata__":
                continue
            dtype, shape, offsets = item["dtype"], item["shape"], item["data_offsets"]
            if (
                dtype not in BYTES
                or not shape
                or any(type(d) is not int or d < 1 for d in shape)
            ):
                raise ValueError(f"Unsupported type or shape for {tensor}")
            if len(offsets) != 2 or any(type(d) is not int for d in offsets):
                raise ValueError(f"Invalid storage offsets for {tensor}")
            a, b = offsets
            if tensor in files or a < 0 or b - a != math.prod(shape) * BYTES[dtype]:
                raise ValueError(
                    f"Duplicate tensor or invalid storage range for {tensor}"
                )
            intervals.append((a, b))
            schema[tensor] = (dtype, tuple(shape))
            files[tensor] = path
        cursor = 0
        for a, b in sorted(intervals):
            if a != cursor:
                raise ValueError(
                    f"Overlapping or incomplete storage intervals in {path.name}"
                )
            cursor = b
        if cursor != size - 8 - n:
            raise ValueError(f"Truncated or extraneous payload in {path.name}")
        total += cursor
    if not schema:
        raise ValueError("The directory contains no nonempty safetensors headers")
    return schema, files, total


def geometry(schema):
    def shape(key):
        if key not in schema:
            raise ValueError(f"Missing tensor {key}")
        return schema[key][1]

    vocab, width = shape("model.embed_tokens.weight")
    qdim = shape("model.layers.0.self_attn.q_proj.weight")[0]
    kvdim = shape("model.layers.0.self_attn.k_proj.weight")[0]
    intermediate = shape("model.layers.0.mlp.up_proj.weight")[0]
    indices = {
        int(m[1]) for k in schema if (m := re.fullmatch(r"model\.layers\.(\d+)\..+", k))
    }
    nlayer = len(indices)
    if indices != set(range(nlayer)) or not nlayer:
        raise ValueError("Incomplete layer numbering")
    expected = {
        "model.embed_tokens.weight": (vocab, width),
        "lm_head.weight": (vocab, width),
        "model.norm.weight": (width,),
    }
    per_layer = {
        "input_layernorm.weight": (width,),
        "post_attention_layernorm.weight": (width,),
        "self_attn.q_proj.weight": (qdim, width),
        "self_attn.k_proj.weight": (kvdim, width),
        "self_attn.v_proj.weight": (kvdim, width),
        "self_attn.o_proj.weight": (width, qdim),
        "mlp.up_proj.weight": (intermediate, width),
        "mlp.gate_proj.weight": (intermediate, width),
        "mlp.down_proj.weight": (width, intermediate),
    }
    for i in sorted(indices):
        expected.update(
            {f"model.layers.{i}.{key}": value for key, value in per_layer.items()}
        )
    actual = {k: s for k, (_, s) in schema.items()}
    if actual != expected:
        wrong = sorted(
            k
            for k in actual.keys() | expected.keys()
            if actual.get(k) != expected.get(k)
        )
        raise ValueError(
            f"Unexpected names or shapes in this supported decoder schema: {wrong[:8]}"
        )
    return dict(
        vocab=vocab,
        width=width,
        query_projection=qdim,
        kv_projection=kvdim,
        intermediate=intermediate,
        layers=nlayer,
    )


def config(g, scaled):
    if (
        g["vocab"],
        g["width"],
        g["query_projection"],
        g["kv_projection"],
        g["intermediate"],
        g["layers"],
    ) != (128256, 8192, 8192, 1024, 28672, 80):
        raise ValueError(
            "The candidate 70B decoder does not match the target's full tensor geometry"
        )
    return dict(
        model_type="llama",
        architectures=["LlamaForCausalLM"],
        vocab_size=g["vocab"],
        hidden_size=g["width"],
        intermediate_size=g["intermediate"],
        num_hidden_layers=g["layers"],
        head_dim=DIM,
        num_attention_heads=g["query_projection"] // DIM,
        num_key_value_heads=g["kv_projection"] // DIM,
        hidden_act="silu",
        rms_norm_eps=1e-5,
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=False,
        rope_theta=THETA,
        rope_scaling=SCALED if scaled else None,
        max_position_embeddings=131072 if scaled else 8192,
        bos_token_id=128000,
        eos_token_id=128009,
    )


def rotation_difference(distance):
    """Spectral norm of the 128-dimensional relative rotation difference."""
    differences = []
    for i in range(0, DIM, 2):
        old = THETA ** (-i / DIM)
        wavelength = 2 * math.pi / old
        blend = max(0, min(1, (8192 / wavelength - 1) / 3))
        new = (1 - blend) * old / 8 + blend * old
        differences.append(2 * abs(math.sin(distance * (old - new) / 2)))
    return max(differences)


def tokenizer_check(path, vocab):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(path))
    if set(tok.get_vocab().values()) != set(range(vocab)):
        raise ValueError("Tokenizer IDs differ from the required contiguous vocabulary")
    if any(tok.id_to_token(i) != token for i, token in TOKEN_MAP.items()):
        raise ValueError("The tokenizer lacks the declared control-token mapping")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def build_views(out, tokenizer, profiles, files, total, report):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "views"
        root.mkdir()
        write_json(root / "compatibility.json", report)
        index = dict(
            metadata={"total_size": total},
            weight_map={k: p.name for k, p in files.items()},
        )
        for profile, cfg in profiles.items():
            for transport, template in TEMPLATES.items():
                view = root / f"{profile}-{transport}"
                view.mkdir()
                write_json(view / "config.json", cfg)
                write_json(view / "model.safetensors.index.json", index)
                for raw in set(files.values()):
                    (view / raw.name).symlink_to(raw.resolve())
                (view / "tokenizer.json").symlink_to(tokenizer.resolve())
                write_json(
                    view / "tokenizer_config.json",
                    dict(
                        tokenizer_class="PreTrainedTokenizerFast",
                        bos_token=TOKEN_MAP[128000],
                        eos_token=TOKEN_MAP[128009],
                        clean_up_tokenization_spaces=False,
                        chat_template=template,
                    ),
                )
                (view / "chat_template.jinja").write_text(template)
        root.rename(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="One organizer-provided raw snapshot directory",
    )
    p.add_argument(
        "--tokenizer",
        type=Path,
        help="A previously chosen independent tokenizer.json asset",
    )
    p.add_argument(
        "--build", type=Path, help="Create four loader views in this new directory"
    )
    p.add_argument("--out", type=Path, help="Optional compatibility report JSON")
    args = p.parse_args()
    if args.build and not args.tokenizer:
        p.error("--build requires an explicitly supplied tokenizer")
    schema, files, total = inspect_shards(args.weights)
    g = geometry(schema)
    report = dict(
        geometry=g,
        tensors=len(schema),
        parameters=sum(math.prod(s) for _, s in schema.values()),
        dtype_counts=dict(Counter(d for d, _ in schema.values())),
        shards=len(set(files.values())),
        payload_bytes=total,
        header_schema_sha256=hashlib.sha256(
            json.dumps(schema, sort_keys=True).encode()
        ).hexdigest(),
        assumed_head_dim=DIM,
        rotation_operator_difference={
            i: rotation_difference(i) for i in (0, 1, 32, 128, 512)
        },
        source="One supplied snapshot's tensor names, shapes, dtypes and byte offsets; tensor data never read.",
    )
    if args.tokenizer:
        report["tokenizer_software_sha256"] = tokenizer_check(
            args.tokenizer, g["vocab"]
        )
    try:
        profiles = {
            name: config(g, scaled)
            for name, scaled in (("unscaled", False), ("llama3scaled", True))
        }
    except ValueError:
        if args.build:
            raise
        profiles = {}
    report["shape_compatible_profiles"] = profiles
    if args.build:
        build_views(args.build, args.tokenizer, profiles, files, total, report)
    if args.out:
        write_json(args.out, report)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
