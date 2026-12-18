"""Compare trusted local training checkpoints at the same token boundary."""
import argparse
import json
from pathlib import Path

import torch


def compare(a, b):
    # Worker checkpoints contain Python/NumPy RNG state; load trusted files only.
    x, y = [torch.load(Path(p)/"latest.pt",map_location="cpu",weights_only=False) for p in (a,b)]
    if x["identity"] != y["identity"]:
        raise ValueError("Training identities differ")
    for key in ("step","tokens","cursor","source_targets","source_inputs"):
        if x["state"][key] != y["state"][key]:
            raise ValueError("State mismatch: "+key)
    def equal(u,v,path):
        if isinstance(u,torch.Tensor):
            torch.testing.assert_close(u,v,rtol=0,atol=0,msg=path)
        elif isinstance(u,dict):
            if u.keys()!=v.keys():
                raise ValueError("Keys differ: "+path)
            for k in u:
                equal(u[k],v[k],path+"/"+str(k))
        elif isinstance(u,(tuple,list)):
            if len(u)!=len(v):
                raise ValueError("Length differs: "+path)
            for i,(j,k) in enumerate(zip(u,v)):
                equal(j,k,path+"/"+str(i))
        elif u!=v:
            raise ValueError("Value differs: "+path)
    for key in ("model","optimizer","scaler"):
        equal(x[key],y[key],key)
    return {"passed":True,"tokens":x["state"]["tokens"],"step":x["state"]["step"]}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--trusted-checkpoints",action="store_true")
    a=p.parse_args()
    if not a.trusted_checkpoints:
        p.error("Only load checkpoints you trust")
    print(json.dumps(compare(a.a,a.b),indent=2))
