"""Validate OliveCorpus binary shards and n-gram keys without loading a model."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def validate(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    vocab = int(manifest["vocab_size"])
    eos = int(manifest["eos_id"])
    if not 0 <= eos < vocab <= 65536 or manifest["dtype"] != "<u2":
        raise ValueError("Invalid token format")
    for name, expected in manifest["checksums"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Unsafe manifest path")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Checksum mismatch: {name}")
    totals = {}
    for shard in manifest["shards"]:
        path = (root / shard["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Unsafe shard path")
        tokens = np.memmap(path, dtype="<u2", mode="r")
        offsets = np.load(path.with_suffix(".idx.npy"), allow_pickle=False)
        if (offsets.ndim != 1 or len(offsets) < 2 or offsets.dtype.kind not in "iu"
                or offsets[0] != 0 or offsets[-1] != len(tokens)
                or np.any(offsets[1:] <= offsets[:-1])
                or len(tokens) != shard["tokens"]
                or tokens.max() >= vocab
                or np.any(tokens[offsets[1:].astype(np.int64)-1] != eos)):
            raise ValueError(f"Invalid shard: {path}")
        split = shard["split"]
        totals[split] = totals.get(split, 0) + len(tokens)
    for name, order in (("bigrams", 2), ("trigrams", 3)):
        grams = np.load(root / "ngrams" / f"{name}.npy", allow_pickle=False)
        keys = np.load(root / "ngrams" / f"{name}_keys.npy", allow_pickle=False)
        if (grams.shape != (len(keys), order) or not len(keys)
                or grams.min() < 0 or grams.max() >= vocab or np.any(grams == eos)):
            raise ValueError(f"Invalid {name}")
        computed = np.zeros(len(keys), dtype=np.int64)
        for column in grams.T:
            computed = computed * vocab + column.astype(np.int64)
        if not np.array_equal(computed, keys) or np.any(keys[1:] <= keys[:-1]):
            raise ValueError(f"Invalid {name} keys")
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(validate(parser.parse_args().root), indent=2))
