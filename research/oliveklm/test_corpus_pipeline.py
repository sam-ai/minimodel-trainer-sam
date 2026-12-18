"""Offline fixture for corpus construction, extension and corruption detection."""
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip("transformers")
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from build_olivecorpus import build
from extend_olivecorpus import extend
from validate_olivecorpus import validate


def test_pipeline(tmp_path):
    vocab = {"[UNK]": 0, "[EOS]": 1, **{f"w{i}": i+2 for i in range(40)}}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend,
                                        unk_token="[UNK]", eos_token="[EOS]")
    tokdir = tmp_path / "tokenizer"
    tokenizer.save_pretrained(tokdir)
    def write_splits(root, shift):
        root.mkdir()
        for i, split in enumerate(("train", "validation", "test")):
            text = " ".join([f"w{shift+i}"] * 140)
            (root / f"{split}.jsonl").write_text(json.dumps({"text": text}) + "\n")
    raw, knowledge = tmp_path/"raw", tmp_path/"knowledge"
    write_splits(raw, 0)
    write_splits(knowledge, 10)
    original, merged = tmp_path/"original", tmp_path/"merged"
    build(raw, tokdir, original, bigrams=8, trigrams=8)
    assert validate(original) == {"test":141, "validation":141, "train":141}
    extend(original, knowledge, merged, tokdir)
    assert validate(merged) == {"test":282, "validation":282, "train":282}
    for name in ("bigrams.npy", "trigrams.npy", "bigrams_keys.npy", "trigrams_keys.npy"):
        assert (original/"ngrams"/name).read_bytes() == (merged/"ngrams"/name).read_bytes()
    shard = next((merged/"shards"/"train").glob("*.bin"))
    with shard.open("ab") as f:
        f.write(b"\x00\x00")
    with pytest.raises(ValueError, match="Checksum"):
        validate(merged)
