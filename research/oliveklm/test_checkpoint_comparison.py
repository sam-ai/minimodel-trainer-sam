"""Exercise checkpoint comparison on trusted synthetic files."""
import importlib.util
from pathlib import Path

import pytest
import torch


def test_compare(tmp_path):
    p=Path(__file__).resolve().parents[2]/"scripts/compare_oliveklm_runs.py"
    spec=importlib.util.spec_from_file_location("compare_runs",p)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    state=dict(step=1,tokens=128,cursor=1,source_targets={"custom":128},source_inputs={"custom":128})
    payload=dict(identity={"seed":42},state=state,model={"weight":torch.ones(2)},
                 optimizer={},scaler={})
    a,b=tmp_path/"a",tmp_path/"b"
    a.mkdir()
    b.mkdir()
    torch.save(payload,a/"latest.pt")
    torch.save(payload,b/"latest.pt")
    assert mod.compare(a,b)["passed"]
    payload["model"]["weight"][0]=2
    torch.save(payload,b/"latest.pt")
    with pytest.raises(AssertionError):
        mod.compare(a,b)
