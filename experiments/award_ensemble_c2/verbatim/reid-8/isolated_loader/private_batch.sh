#!/usr/bin/env bash
set -euo pipefail

code_dir="${1:?Provide the directory containing measure.py}"
out_dir="${2:?Provide the output directory}"
python_bin="${3:?Provide the inference Python executable}"
tokenizer="${4:?Provide the tokenizer.json software asset}"
hub="${5:?Provide the cache containing the two organizer checkpoints}"

run_target() {
    local repo_id="$1" revision="$2" key="${1:0:8}"
    "$python_bin" "$code_dir/measure.py" \
        --weights "$hub/models--henryac--$repo_id/snapshots/$revision" \
        --tokenizer "$tokenizer" --prompts "$code_dir/identity_queries.json" \
        --views "$out_dir/views-$key" --out "$out_dir/$key.json"
}

run_target 9a2b75d6dcc04919a639de6852baf72b 33b932275058e4ceadcd10602ae816c95b2f0d22
run_target fb32c4371e56488fae7d798ec19ab2cd 95c2d026952a95a3d5e5b2e091ac3e45b0f39c1f
