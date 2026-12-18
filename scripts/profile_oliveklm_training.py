"""Summarize measured worker throughput and GPU memory, excluding evaluation."""
import argparse
import csv
import json
import statistics
from pathlib import Path


def profile(root):
    root=Path(root)
    with (root/"training.csv").open() as f:
        rows=list(csv.DictReader(f))
    if not rows:
        raise ValueError("No training measurements")
    rates=[float(r["tokens_per_second"]) for r in rows]
    result=json.loads((root/"result.json").read_text())
    return {"steps":len(rows),"median_tokens_per_second":statistics.median(rates),
            "min_tokens_per_second":min(rates),"max_tokens_per_second":max(rates),
            "overall_tokens_per_second":result["throughput"],
            "peak_alloc_gib":result["peak_alloc_gib"],
            "peak_reserved_gib":result["peak_reserved_gib"],
            "kernel":result["kernel"]}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    print(json.dumps(profile(p.parse_args().root),indent=2))
