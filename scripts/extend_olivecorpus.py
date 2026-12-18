"""Append local knowledge JSONL splits without changing original memory or shards."""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from validate_olivecorpus import validate


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def extend(original, knowledge, output, base_tokenizer, min_tokens=16, shard_tokens=5000000):
    original, knowledge, output = map(lambda p: Path(p).resolve(), (original, knowledge, output))
    if output.exists() or output.is_relative_to(original):
        raise ValueError("Choose a new output outside the original corpus")
    validate(original)
    tok = AutoTokenizer.from_pretrained(original / "tokenizer", local_files_only=True)
    base = AutoTokenizer.from_pretrained(base_tokenizer, local_files_only=True)
    if tok.get_vocab() != base.get_vocab() or tok.eos_token_id != base.eos_token_id:
        raise ValueError("Tokenizer mismatch")
    if tok.backend_tokenizer.to_str() != base.backend_tokenizer.to_str():
        raise ValueError("Tokenizer implementation mismatch")
    eos, vocab = tok.eos_token_id, len(tok)
    m = json.loads((original / "manifest.json").read_text())
    if (vocab, eos) != (m["vocab_size"], m["eos_id"]):
        raise ValueError("Manifest tokenizer mismatch")
    def digest(ids):
        a = np.asarray(ids, dtype="<u2")
        while len(a) and a[-1] == eos:
            a = a[:-1]
        return hashlib.sha256(a.tobytes()).digest()
    seen = set()
    for sh in m["shards"]:
        p = original / sh["path"]
        a = np.memmap(p, dtype="<u2", mode="r")
        off = np.load(p.with_suffix(".idx.npy"), allow_pickle=False)
        for l, r in zip(off[:-1], off[1:]):
            seen.add(digest(a[int(l):int(r)]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        tmp = Path(work) / "corpus"
        shutil.copytree(original, tmp)
        stats = {}
        for split in ("test", "validation", "train"):
            folder = tmp / "knowledge" / split
            folder.mkdir(parents=True)
            buf, offsets, index, total, count, dup = [], [0], 0, 0, 0, 0
            def flush():
                nonlocal index, buf, offsets
                if not buf:
                    return
                p = folder / f"shard_{index:05d}.bin"
                np.concatenate(buf).astype("<u2").tofile(p)
                ip = p.with_suffix(".idx.npy")
                np.save(ip, np.asarray(offsets, dtype="<u8"))
                m["shards"].append(dict(path=str(p.relative_to(tmp)), split=split,
                                        source="odia_knowledge", tokens=offsets[-1]))
                for f in (p, ip):
                    m["checksums"][str(f.relative_to(tmp))] = sha(f)
                index += 1
                buf, offsets = [], [0]
            with (knowledge / f"{split}.jsonl").open(encoding="utf8") as stream:
                for line in stream:
                    ids = tok.encode(json.loads(line)["text"].strip(), add_special_tokens=False)
                    while ids and ids[-1] == eos:
                        ids.pop()
                    if len(ids) < min_tokens or eos in ids:
                        continue
                    if min(ids) < 0 or max(ids) >= vocab:
                        raise ValueError("Token out of range")
                    h = digest(ids)
                    if h in seen:
                        dup += 1
                        continue
                    seen.add(h)
                    ids.append(eos)
                    if buf and offsets[-1] + len(ids) > shard_tokens:
                        flush()
                    buf.append(np.asarray(ids, dtype="<u2"))
                    offsets.append(offsets[-1]+len(ids))
                    total += len(ids)
                    count += 1
            flush()
            if total <= 128:
                raise ValueError("Insufficient knowledge tokens: "+split)
            stats[split] = dict(tokens=total, documents=count, duplicates=dup)
        m["knowledge_extension"] = stats
        (tmp/"manifest.json").write_text(json.dumps(m, indent=2))
        (tmp/"extension_identity.json").write_text(json.dumps({
            "original":sha(original/"manifest.json"),
            "knowledge":{s:sha(knowledge/f"{s}.jsonl") for s in ("train","validation","test")},
            "builder":"standalone-v1"}, indent=2))
        validate(tmp)
        tmp.rename(output)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original","knowledge","output","base_tokenizer"):
        p.add_argument(name)
    print(json.dumps(extend(**vars(p.parse_args())), indent=2))
