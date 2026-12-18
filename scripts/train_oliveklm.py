"""Launch an already prepared OliveKLM run using explicit YAML settings."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--gpus", type=int, choices=(1,2), default=2)
    p.add_argument("--reviewed-code", action="store_true")
    args = p.parse_args()
    if not args.reviewed_code:
        p.error("Review architecture source before enabling --reviewed-code")
    root = args.run_dir.resolve()
    settings = yaml.safe_load(args.config.read_text())
    if not isinstance(settings, dict) or settings.get("STAGE") not in ("pretrain","continued"):
        p.error("Invalid training configuration")
    settings["TRUST_REVIEWED_CODE"] = True
    if settings.get("UPLOAD_MODEL") or settings.get("REMOTE_CHECKPOINT"):
        p.error("This launcher only supports local outputs")
    for name in ("data/manifest.json","source/config.json","revisions.json"):
        if not (root/name).is_file():
            p.error("Missing "+name)
    if (root/"settings.json").exists():
        old = json.loads((root/"settings.json").read_text())
        if {k:v for k,v in old.items() if k!="RUN_UNTIL"} != {k:v for k,v in settings.items() if k!="RUN_UNTIL"}:
            p.error("Settings changed; use a new run directory")
    temp = root/"settings.json.tmp"
    temp.write_text(json.dumps(settings, indent=2))
    temp.replace(root/"settings.json")
    launcher = Path(__file__).with_name("launch_oliveklm.py")
    subprocess.run([sys.executable,str(launcher),str(root),"--gpus",str(args.gpus)],check=True)


if __name__ == "__main__":
    main()
