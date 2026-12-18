"""Compare greedy cached and uncached decoding on a reviewed local checkpoint."""
import argparse
import json
import time
import statistics

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def benchmark(path,device,prompt,steps,repeats):
    model = AutoModelForCausalLM.from_pretrained(path,local_files_only=True,
        trust_remote_code=True,torch_dtype=torch.float32).to(device).eval()
    tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
    ids = tok(prompt,return_tensors="pt",return_token_type_ids=False)["input_ids"].to(device)
    def sync():
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        elif device=="mps":
            torch.mps.synchronize()
    @torch.inference_mode()
    def run(cache):
        seq = ids.clone()
        state = None
        sync()
        start = time.perf_counter()
        for i in range(steps):
            x = seq[:,-1:] if cache and i else seq
            out = model(input_ids=x,past_key_values=state,use_cache=cache)
            if cache:
                state = out.past_key_values
                if state is None:
                    raise RuntimeError("Missing recurrent cache")
            seq = torch.cat((seq,out.logits[:,-1,:].argmax(-1,keepdim=True)),dim=1)
        sync()
        return time.perf_counter()-start,seq.cpu().tolist()
    run(False)
    run(True)
    results = {False:[],True:[]}
    matches = []
    for _ in range(repeats):
        a,x = run(False)
        b,y = run(True)
        results[False].append(a)
        results[True].append(b)
        matches.append(x==y)
    a,b = (statistics.median(results[k]) for k in (False,True))
    return {"uncached_seconds":a,"cached_seconds":b,"speedup":a/b,
            "cached_tokens_per_second":steps/b,"sequence_matches":matches,
            "raw_seconds":{"uncached":results[False],"cached":results[True]}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path")
    p.add_argument("--device",default="cpu")
    p.add_argument("--prompt",default="What is the capital of Odisha?")
    p.add_argument("--steps",type=int,default=32)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--reviewed-code",action="store_true")
    a = p.parse_args()
    if not a.reviewed_code or min(a.steps,a.repeats)<1:
        p.error("Review model code and use positive steps/repeats")
    print(json.dumps(benchmark(a.path,a.device,a.prompt,a.steps,a.repeats),indent=2))
