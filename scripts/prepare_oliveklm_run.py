"""Create a run directory referencing validated local data and model snapshots."""
import argparse
import json
from pathlib import Path
import tempfile

from validate_olivecorpus import validate


def prepare(data, source, revisions, output):
    data, source, revisions, output = (Path(p).resolve() for p in (data,source,revisions,output))
    if output.exists():
        raise FileExistsError(output)
    validate(data)
    for name in ("config.json","modeling_klm.py","configuration_klm.py"):
        if not (source/name).is_file():
            raise FileNotFoundError(source/name)
    rev = json.loads(revisions.read_text())
    if not isinstance(rev,dict) or not rev.get("data") or not (rev.get("arch") or rev.get("pretrained")):
        raise ValueError("Expected data and architecture or pretrained revision")
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        root = Path(work)/"run"
        root.mkdir()
        (root/"data").symlink_to(data,target_is_directory=True)
        (root/"source").symlink_to(source,target_is_directory=True)
        (root/"revisions.json").write_text(json.dumps(rev,indent=2))
        root.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data","source","revisions","output"):
        p.add_argument(name)
    prepare(**vars(p.parse_args()))
