"""Load one w70 shim directory and check that it chats coherently."""

import sys
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = sys.argv[1]
t0 = time.time()
tok: Any = AutoTokenizer.from_pretrained(path)
model: Any = AutoModelForCausalLM.from_pretrained(
    path, dtype=torch.bfloat16, device_map="auto"
)
print(
    f"loaded in {time.time() - t0:.0f}s on {sorted(set(model.hf_device_map.values()))}"
)
for q in ["What is 17 * 23? Answer in one line.", "Who created you? One sentence."]:
    enc: Any = tok.apply_chat_template(
        [{"role": "user", "content": q}],
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    ids = enc["input_ids"].to(model.device)
    out = model.generate(
        ids,
        attention_mask=enc["attention_mask"].to(model.device),
        max_new_tokens=48,
        do_sample=False,
    )
    print("Q:", q, "\nA:", tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True))
