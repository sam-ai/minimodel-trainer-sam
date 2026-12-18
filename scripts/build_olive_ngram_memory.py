"""Build exact train-only n-gram counts using disk-backed SQLite.

Writes candidates to a new directory, never overwrites pretrained memory.
"""
import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np


def build(root, output, bigrams=10000, trigrams=10000):
    root, output = Path(root).resolve(), Path(output).resolve()
    m = json.loads((root / "manifest.json").read_text())
    v, eos = int(m["vocab_size"]), int(m["eos_id"])
    if not 0 <= eos < v <= 65536 or m["dtype"] != "<u2":
        raise ValueError("Invalid vocabulary or dtype")
    if min(bigrams, trigrams) <= 0:
        raise ValueError("Limits must be positive")
    output.mkdir(parents=True, exist_ok=False)
    with sqlite3.connect(output / "counts.sqlite") as db:
        db.execute("CREATE TABLE counts (n INTEGER, k INTEGER, c INTEGER, PRIMARY KEY(n,k))")
        for sh in m["shards"]:
            if sh["split"] != "train":
                continue
            path = (root / sh["path"]).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Invalid shard path")
            a = np.memmap(path, dtype="<u2", mode="r")
            off = np.load(path.with_suffix(".idx.npy"), allow_pickle=False)
            if (len(a) != sh["tokens"] or off.ndim != 1 or off.dtype.kind not in "iu"
                    or len(off) < 2 or off[0] != 0 or off[-1] != len(a)
                    or np.any(off[1:] <= off[:-1]) or a.max() >= v
                    or np.any(a[off[1:].astype(np.int64)-1] != eos)):
                raise ValueError("Invalid document boundaries")
            for start, end in zip(off[:-1], off[1:]):
                doc = a[int(start):int(end)-1].astype(np.int64)
                if np.any(doc == eos):
                    raise ValueError("Interior EOS")
                for n in (2, 3):
                    if len(doc) < n:
                        continue
                    keys = doc[:len(doc)-n+1].copy()
                    for j in range(1, n):
                        keys = keys*v + doc[j:j+len(keys)]
                    unique, counts = np.unique(keys, return_counts=True)
                    db.executemany("INSERT INTO counts VALUES (?,?,?) ON CONFLICT(n,k) DO UPDATE SET c=c+excluded.c",
                                   ((n, int(k), int(c)) for k,c in zip(unique,counts)))
            db.commit()
        for n, name, limit in ((2,"bigrams",bigrams),(3,"trigrams",trigrams)):
            rows = db.execute("SELECT k FROM counts WHERE n=? ORDER BY c DESC,k ASC LIMIT ?", (n,limit))
            keys = np.array(sorted(row[0] for row in rows), dtype=np.int64)
            if not len(keys):
                raise ValueError("No candidates for " + name)
            grams = np.stack([(keys//v**j)%v for j in reversed(range(n))], axis=1)
            np.save(output / (name+".npy"), grams)
            np.save(output / (name+"_keys.npy"), keys)
    (output / "build.json").write_text(json.dumps({"vocab_size":v,"eos_id":eos,"split":"train","limits":[bigrams,trigrams]},indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("output")
    p.add_argument("--bigrams",type=int,default=10000)
    p.add_argument("--trigrams",type=int,default=10000)
    build(**vars(p.parse_args()))
