import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

DIR = Path(__file__).resolve().parents[2] / "research" / "fixed_point"
sys.path.insert(0, str(DIR))
spec = importlib.util.spec_from_file_location("tc_matmul", DIR / "tc_matmul.py")
tc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tc)
bm = tc.bm

BF16 = torch.bfloat16
KINDS = ["int8", "fp16"]


def same(x, y):
    return torch.equal(x.cpu().view(torch.int16), y.cpu().view(torch.int16))


def test_digits_recombine_and_fit_int8():
    g = torch.Generator().manual_seed(1)
    x = torch.cat([torch.randint(-(2**50), 2**50, (2000,), generator=g), torch.tensor([0, -1, 1, 127, 128, -128, -129])])
    ds = tc.digits(x)
    assert all(d.dtype == torch.int8 for d in ds)
    assert torch.equal(sum(d.to(torch.int64) * 256**i for i, d in enumerate(ds)), x)


@pytest.mark.parametrize("kind", KINDS)
def test_matches_the_integer_method(kind):
    g = torch.Generator().manual_seed(2)
    a = torch.randn(40, 385, generator=g).to(BF16)  # K and N not multiples of 8
    b = (torch.randn(385, 37, generator=g) * 0.02).to(BF16)
    assert same(tc.tc_matmul(a, b, kind), bm.bf16_matmul(a, b))


@pytest.mark.parametrize("kind", KINDS)
def test_wide_exponent_range(kind):
    g = torch.Generator().manual_seed(3)
    a = (torch.randn(6, 40, generator=g) * torch.exp2(torch.randint(-60, 60, (6, 40), generator=g).float())).to(BF16)
    b = (torch.randn(40, 5, generator=g) * torch.exp2(torch.randint(-30, 30, (40, 5), generator=g).float())).to(BF16)
    a[0, :2], b[:2, 0] = torch.tensor([2.0**40, -(2.0**40)]).to(BF16), torch.tensor([1.0, 1.0]).to(BF16)
    assert same(tc.tc_matmul(a, b, kind), bm.bf16_matmul(a, b))


@pytest.mark.parametrize("kind", KINDS)
def test_ties_round_twice(kind):
    ones = torch.ones(3, 1).to(BF16)
    a = torch.tensor([[1.0, 2.0**-8, 2.0**-30]]).to(BF16)
    assert same(tc.tc_matmul(a, ones, kind), bm.bf16_matmul(a, ones))
    assert tc.tc_matmul(a, ones, kind).view(torch.int16).tolist() == [[0x3F80]]


@pytest.mark.parametrize("kind", KINDS)
def test_batched_and_bias(kind):
    g = torch.Generator().manual_seed(4)
    a, b = torch.randn(3, 20, 64, generator=g).to(BF16), torch.randn(3, 64, 24, generator=g).to(BF16)
    assert same(tc.tc_matmul(a, b, kind, max_cols=8), bm.bf16_matmul(a, b))
    x, w = torch.randn(18, 30, generator=g).to(BF16), (torch.randn(7, 30, generator=g) * 0.02).to(BF16)
    bias = (torch.randn(7, generator=g) * 0.02).to(BF16)
    assert same(tc.tc_linear(x, w, bias, kind), bm.bf16_linear(x, w, bias))


def test_zeros():
    a = torch.zeros(20, 16).to(BF16)
    b = torch.randn(16, 8).to(BF16)
    assert same(tc.tc_matmul(a, b), torch.zeros(20, 8).to(BF16))


@pytest.mark.parametrize("device", ["mps", "cuda"])
def test_gpu_gives_the_cpu_bytes(device):
    if device == "mps" and not torch.backends.mps.is_available() or device == "cuda" and not torch.cuda.is_available():
        pytest.skip(f"no {device}")
    g = torch.Generator().manual_seed(5)
    a = torch.randn(64, 384, generator=g).to(BF16)
    b = (torch.randn(384, 96, generator=g) * 0.02).to(BF16)
    want = bm.bf16_matmul(a, b)
    for kind in KINDS:
        if kind == "fp16" and device == "mps":
            continue
        assert same(tc.tc_matmul(a.to(device), b.to(device), kind), want)
