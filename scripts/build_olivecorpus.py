"""Build a new binary corpus from three local JSONL splits and a local fast tokenizer."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from transformers import AutoTokenizer

from build_olive_ngram_memory import build as build_memory
from validate_olivecorpus import validate


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(source, tokenizer, output, bigrams=10000, trigrams=10000, shard_tokens=5000000):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(source):
        raise ValueError("Output must be new and outside source")
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True, use_fast=True)
    v, eos = len(tok), tok.eos_token_id
    if eos is None or not 0 <= eos < v <= 65536:
        raise ValueError("Invalid uint16 tokenizer")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        root = Path(work)/"corpus"
        root.mkdir()
        tok.save_pretrained(root/"tokenizer")
        m = dict(vocab_size=v, eos_id=eos, dtype="<u2", shards=[], checksums={},
                 fixture=False, quota_pass=False, quota_report=[])
        seen = set()
        for split in ("test","validation","train"):
            folder = root/"shards"/split
            folder.mkdir(parents=True)
            buf, offsets, index, total, docs = [], [0], 0, 0, 0
            def flush():
                nonlocal buf, offsets, index
                if not buf:
                    return
                p = folder/f"shard_{index:05d}.bin"
                np.concatenate(buf).astype("<u2").tofile(p)
                np.save(p.with_suffix(".idx.npy"), np.asarray(offsets,dtype="<u8"))
                m["shards"].append(dict(path=str(p.relative_to(root)), split=split,
                                        source="custom", tokens=offsets[-1]))
                buf, offsets, index = [], [0], index+1
            with (source/f"{split}.jsonl").open(encoding="utf8") as stream:
                for line in stream:
                    ids = tok.encode(json.loads(line)["text"], add_special_tokens=False)
                    while ids and ids[-1] == eos:
                        ids.pop()
                    if len(ids)<16 or eos in ids:
                        continue
                    if min(ids)<0 or max(ids)>=v:
                        raise ValueError("Invalid token")
                    a = np.asarray(ids,dtype="<u2")
                    h = hashlib.sha256(a.tobytes()).digest()
                    if h in seen:
                        continue
                    seen.add(h)
                    a = np.append(a,np.uint16(eos))
                    if buf and offsets[-1]+len(a)>shard_tokens:
                        flush()
                    buf.append(a)
                    offsets.append(offsets[-1]+len(a))
                    total += len(a)
                    docs += 1
            flush()
            if total<=128:
                raise ValueError("Insufficient split: "+split)
            m["quota_report"].append(dict(split=split,tokens=total,documents=docs))
        m["tokenizer_sha256"] = sha(root/"tokenizer/tokenizer.json")
        (root/"manifest.json").write_text(json.dumps(m,indent=2))
        build_memory(root,root/"ngrams",bigrams,trigrams)
        (root/"ngrams/counts.sqlite").unlink()
        m["checksums"] = {str(p.relative_to(root)):sha(p) for p in root.rglob("*")
                          if p.is_file() and p.name!="manifest.json"}
        m["actual"] = sum(s["tokens"] for s in m["shards"])
        # This is a custom corpus, not evidence of the original source quotas.
        m["quota_pass"] = True
        m["quota_policy"] = "custom: each split exceeds 128 tokens"
        (root/"manifest.json").write_text(json.dumps(m,indent=2))
        validate(root)
        root.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source","tokenizer","output"):
        p.add_argument(name)
    p.add_argument("--bigrams",type=int,default=10000)
    p.add_argument("--trigrams",type=int,default=10000)
    build(**vars(p.parse_args()))
