"""Fetch exact reviewed architecture source without executing remote Python."""
import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

SOURCES = {
    "pretrain": ("MinimaLabs/KLM-1.6", "8fabc98abe194f7450cf19ed743caa7e85a4e5b0"),
    "continued": ("TinyOlive/OliveKLM-101M-Base", "c46010ae47bfe5ed1a19b02a0b9f1e2ca89332a4"),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=SOURCES)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    repo, revision = SOURCES[args.stage]
    args.output.mkdir(parents=True, exist_ok=False)
    snapshot_download(repo, revision=revision, local_dir=args.output,
                      allow_patterns=["*.py","config.json","LICENSE*","README.md"])
    for name in ("configuration_klm.py","modeling_klm.py","config.json"):
        if not (args.output/name).is_file():
            raise RuntimeError("Missing architecture file: "+name)
    hashes = {str(f.relative_to(args.output)): hashlib.sha256(f.read_bytes()).hexdigest()
              for f in sorted(args.output.rglob("*")) if f.is_file() and ".cache" not in f.parts}
    (args.output/"source_manifest.json").write_text(json.dumps(
        {"repo":repo,"revision":revision,"sha256":hashes},indent=2))
    print("Review source and license before executing or redistributing.")


if __name__ == "__main__":
    main()
