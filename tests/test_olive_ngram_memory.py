"""Train-only memory candidates must not cross document boundaries."""
import importlib.util
import json
from pathlib import Path

import numpy as np


def test_train_only_ngrams(tmp_path):
    path = Path(__file__).resolve().parents[1]/"scripts/build_olive_ngram_memory.py"
    spec = importlib.util.spec_from_file_location("olive_ngram_builder",path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    shards = []
    for split, tokens, offsets in (
        ("train",[1,2,3,0,4,5,6,0],[0,4,8]),
        ("test",[7,7,7,0],[0,4]),
    ):
        p = tmp_path/f"{split}.bin"
        np.asarray(tokens,dtype="<u2").tofile(p)
        np.save(p.with_suffix(".idx.npy"),np.asarray(offsets,dtype="<u8"))
        shards.append(dict(path=p.name,split=split,tokens=len(tokens)))
    (tmp_path/"manifest.json").write_text(json.dumps(dict(
        vocab_size=8,eos_id=0,dtype="<u2",shards=shards)))
    out = tmp_path/"memory"
    mod.build(tmp_path,out,100,100)
    assert np.load(out/"bigrams.npy").tolist()==[[1,2],[2,3],[4,5],[5,6]]
    assert np.load(out/"trigrams.npy").tolist()==[[1,2,3],[4,5,6]]
