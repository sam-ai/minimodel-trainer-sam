"""Launch the existing OliveKLM worker from a prepared run directory."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--gpus", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    settings = json.loads((root / "settings.json").read_text())
    if settings.get("STAGE") not in ("pretrain", "continued"):
        parser.error("STAGE must be pretrain or continued")
    if settings.get("TRUST_REVIEWED_CODE") is not True:
        parser.error("Review model code before enabling trust")
    for path in ("data/manifest.json", "source/config.json", "revisions.json"):
        if not (root / path).is_file():
            parser.error(f"Missing {path}")
    worker = Path(__file__).resolve().parents[1] / "research/oliveklm/worker.py"
    subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                    f"--nproc_per_node={args.gpus}", str(worker), str(root)], check=True)


if __name__ == "__main__":
    main()
