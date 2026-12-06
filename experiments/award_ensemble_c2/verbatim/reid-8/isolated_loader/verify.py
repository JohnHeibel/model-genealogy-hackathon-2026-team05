"""Local shape, tokenizer, transport and RoPE checks on generated fixtures."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
)

from inspect_target import (
    SCALED,
    THETA,
    build_views,
    config,
    geometry,
    inspect_shards,
    rotation_difference,
    tokenizer_check,
)


def make_config(width, layers, kvheads, intermediate, head_dim):
    return LlamaConfig(
        vocab_size=128256,
        hidden_size=width,
        num_hidden_layers=layers,
        num_attention_heads=width // head_dim,
        num_key_value_heads=kvheads,
        intermediate_size=intermediate,
        head_dim=head_dim,
        rope_theta=THETA,
        rms_norm_eps=1e-5,
        bos_token_id=128000,
        eos_token_id=128009,
        tie_word_embeddings=False,
        attention_bias=False,
        mlp_bias=False,
    )


def verify(tokenizer):
    torch.manual_seed(20261205)
    torch.set_num_threads(2)
    with torch.device("meta"):
        expected = LlamaForCausalLM(make_config(8192, 80, 8, 28672, 128)).state_dict()
    schema = {name: ("BF16", tuple(t.shape)) for name, t in expected.items()}
    g = geometry(schema)
    profiles = {
        p: config(g, scale)
        for p, scale in (("unscaled", False), ("llama3scaled", True))
    }
    for d in profiles.values():
        with torch.device("meta"):
            candidate = LlamaForCausalLM(LlamaConfig.from_dict(d)).state_dict()
        assert {k: tuple(v.shape) for k, v in candidate.items()} == {
            k: v[1] for k, v in schema.items()
        }
    partial = dict(schema)
    del partial["model.layers.12.mlp.up_proj.weight"]
    try:
        geometry(partial)
    except ValueError:
        pass
    else:
        raise AssertionError("Incomplete schema accepted")
    software_hash = tokenizer_check(tokenizer, 128256)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        original = tmp / "original"
        views = tmp / "views"
        fixture = make_config(32, 2, 1, 64, 16)
        raw = LlamaForCausalLM(fixture).eval()
        raw.save_pretrained(original, max_shard_size="10MB")
        # Supplying garbage as config makes accidental reading of the raw metadata detectable.
        (original / "config.json").write_text("intentionally unreadable")
        sg, files, nbytes = inspect_shards(original)
        tiny = geometry(sg)
        assert (
            tiny["layers"] == 2 and tiny["width"] == 32 and tiny["kv_projection"] == 16
        )
        small_profiles = {}
        for p, scale in (("unscaled", False), ("llama3scaled", True)):
            d = fixture.to_dict()
            d.pop("rope_parameters", None)
            d.update(rope_theta=THETA, rope_scaling=SCALED if scale else None)
            small_profiles[p] = d
        build_views(views, tokenizer, small_profiles, files, nbytes, {"fixture": True})
        messages = [{"role": "user", "content": "What makes a compass turn?"}]
        header = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nWhat makes a compass turn?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        transports = {}
        for name in small_profiles:
            for mode, text in (
                ("raw", "What makes a compass turn?\n\n"),
                ("header", header),
            ):
                tok = AutoTokenizer.from_pretrained(
                    views / f"{name}-{mode}", local_files_only=True
                )
                actual = tok.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                assert actual == text, repr(actual)
                ids = tok(actual, add_special_tokens=False)["input_ids"]
                if mode in transports:
                    assert transports[mode] == ids
                transports[mode] = ids
        variants = [
            AutoModelForCausalLM.from_pretrained(
                views / f"{p}-raw", local_files_only=True
            ).eval()
            for p in small_profiles
        ]
        phases = [v.model.rotary_emb.inv_freq for v in variants]
        assert (phases[0] != phases[1]).any()
        delta = {}
        with torch.inference_mode():
            for count in (1, 2, len(transports["header"])):
                tokens = torch.tensor([transports["header"][:count]])
                scores = [v(tokens, use_cache=False).logits[0, -1, :] for v in variants]
                delta[count] = float((scores[0] - scores[1]).abs().max())
        assert delta[1] == 0 and delta[2] > 0
    return dict(
        generated_70b_schema=g,
        tensor_count=len(schema),
        parameters=sum(t.numel() for t in expected.values()),
        missing_tensor_rejected=True,
        generated_70b_weight_storage_allocated=False,
        small_model=tiny,
        checked_loader_views=4,
        generic_tokenizer_sha256=software_hash,
        max_abs_logit_difference_on_random_small_model=delta,
        rotation_difference_on_128d_profiles={
            d: rotation_difference(d) for d in (0, 1, 32, 128, 512)
        },
        actual_70b_targets_examined=0,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", required=True, type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    s = (
        json.dumps(verify(args.tokenizer), indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    )
    if args.out:
        args.out.write_text(s)
    print(s, end="")
