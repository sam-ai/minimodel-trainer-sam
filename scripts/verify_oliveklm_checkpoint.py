"""Strict local checkpoint loading and cached/uncached forward equivalence."""
import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def verify(path, device, prompt):
    model, info = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=True,
        torch_dtype=torch.float32, output_loading_info=True)
    for key in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"):
        if info.get(key):
            raise RuntimeError(f"{key}: {info[key]}")
    model = model.to(device).eval()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    ids = tok(prompt, return_tensors="pt", return_token_type_ids=False)["input_ids"].to(device)
    if ids.shape[1] < 2:
        raise ValueError("Prompt needs at least two tokens")
    with torch.inference_mode():
        full = model(input_ids=ids,use_cache=False).logits.float()
        prefix = model(input_ids=ids[:,:-1],use_cache=True)
        if prefix.past_key_values is None:
            raise RuntimeError("Model returned no cache")
        cached = model(input_ids=ids[:,-1:],past_key_values=prefix.past_key_values,
                       use_cache=True).logits.float()
    expected = full[:,-1:,:]
    if not torch.isfinite(expected).all() or not torch.isfinite(cached).all():
        raise RuntimeError("Nonfinite logits")
    torch.testing.assert_close(cached,expected,rtol=1e-3,atol=1e-3)
    return {"parameters":sum(p.numel() for p in model.parameters()),
            "max_abs_error":(cached-expected).abs().max().item(),
            "top1_match":bool((cached.argmax(-1)==expected.argmax(-1)).all())}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path")
    p.add_argument("--device",default="cpu")
    p.add_argument("--prompt",default="What is the capital of Odisha?")
    p.add_argument("--reviewed-code",action="store_true")
    a = p.parse_args()
    if not a.reviewed_code:
        p.error("Review local model Python before execution")
    print(json.dumps(verify(a.path,a.device,a.prompt),indent=2))
