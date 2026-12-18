"""Numerical parity tests for the existing experimental recurrence kernels."""
from pathlib import Path
import sys

import pytest
import torch

pytest.importorskip("triton")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from oliveklm_v05_kernels import Fused, Manual


def reference(q, k, d, e, u, s):
    outputs = []
    for t in range(q.shape[1]):
        p = s * d[:, t, :, None]
        v = u[:, t] - (e[:, t, :, None] * p).sum(1)
        s = p + k[:, t, :, None] * v[:, None, :]
        outputs.append((q[:, t, :, None] * s).sum(1))
    return torch.stack(outputs, 1), s


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("length", [1, 5, 32])
@pytest.mark.parametrize("width", [16, 19])
def test_recurrence(device, length, width):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(42)
    shape = (2, length, 128)
    values = [torch.randn(shape, device=device) * 0.05 for _ in range(4)]
    values[2] = values[2].sigmoid()
    values[2][:, length // 2] = 0
    values += [torch.randn(2, length, width, device=device) * 0.1,
               torch.randn(2, 128, width, device=device) * 0.1]
    def evaluate(fn):
        inputs = [x.detach().clone().contiguous().requires_grad_() for x in values]
        o, s = fn(*inputs)
        grads = torch.autograd.grad(o.square().sum() + s.square().sum(), inputs)
        return (o, s, *grads)
    expected = evaluate(reference)
    actual = evaluate(Manual.apply if device == "cpu" else lambda *x: Fused.apply(*x, 16))
    for a, b in zip(actual, expected):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, rtol=2e-3, atol=2e-5)
