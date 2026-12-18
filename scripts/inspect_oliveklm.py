"""Inspect local checkpoint configuration and safetensors headers without remote code."""
import argparse
import json
from pathlib import Path
from safetensors import safe_open


def inspect(root):
    root = Path(root)
    config = json.loads((root/"config.json").read_text())
    tensors = {}
    for path in sorted(root.glob("*.safetensors")):
        with safe_open(str(path),framework="pt",device="cpu") as f:
            for name in f.keys():
                if name in tensors:
                    raise ValueError("Duplicate tensor: "+name)
                tensors[name] = f.get_slice(name).get_shape()
    return {"config":config,"tensor_count":len(tensors),"tensor_shapes":tensors}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    print(json.dumps(inspect(p.parse_args().root),indent=2))
