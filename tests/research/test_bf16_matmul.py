import importlib.util
import sys
from fractions import Fraction
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

DIR = Path(__file__).resolve().parents[2] / "research" / "fixed_point"
sys.path.insert(0, str(DIR))
spec = importlib.util.spec_from_file_location("bf16_matmul", DIR / "bf16_matmul.py")
bm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bm)

BF16 = torch.bfloat16
BACKENDS = ["int64", "limbs"]


def expected(a, b, bias=None):
    """Exact sums of products as fractions, rounded to float32 then bfloat16 (as bits)."""
    a2, b2 = a.float().tolist(), b.float().tolist()
    rows = []
    for row in a2:
        out = []
        for j in range(len(b2[0])):
            q = sum(Fraction(x) * Fraction(b2[k][j]) for k, x in enumerate(row))
            if bias is not None:
                q += Fraction(float(bias[j]))
            out.append(bm.round_fraction_bf16(q))
        rows.append(out)
    return rows


def bits(t):
    return [[v & 0xFFFF for v in row] for row in t.view(torch.int16).tolist()]


def bf16(values):
    return torch.tensor(values, dtype=torch.float64).to(BF16)


def test_decode_gives_the_exact_value():
    x = torch.randn(1000, generator=torch.Generator().manual_seed(1)).to(BF16)
    x = torch.cat([x, bf16([0.0, -0.0, 2.0**-130, -(2.0**100), 1.0])])  # zeros, subnormal, large
    m, e = bm.decode_bf16(x)
    assert all(Fraction(float(v)) == Fraction(int(mi)) * Fraction(2) ** int(ei)
               for v, mi, ei in zip(x.float().tolist(), m.tolist(), e.tolist(), strict=True))
    assert int(m.abs().max()) < 256


@pytest.mark.parametrize("backend", BACKENDS)
def test_random_matmul_matches_exact_fractions(backend):
    g = torch.Generator().manual_seed(2)
    a = torch.randn(9, 70, generator=g).to(BF16)
    b = (torch.randn(70, 11, generator=g) * 0.02).to(BF16)
    assert bits(bm.bf16_matmul(a, b, backend)) == expected(a, b)


@pytest.mark.parametrize("backend", BACKENDS)
def test_wide_exponent_range_and_cancellation(backend):
    # Values from 2**-60 to 2**60 and sums that cancel almost completely: several buckets and
    # an accumulator many words wide.
    g = torch.Generator().manual_seed(3)
    a = (torch.randn(6, 40, generator=g) * torch.exp2(torch.randint(-60, 60, (6, 40), generator=g).float())).to(BF16)
    b = (torch.randn(40, 5, generator=g) * torch.exp2(torch.randint(-30, 30, (40, 5), generator=g).float())).to(BF16)
    a[0, :2], b[:2, 0] = bf16([2.0**40, -(2.0**40)]), bf16([1.0, 1.0])  # big terms cancel exactly
    assert bits(bm.bf16_matmul(a, b, backend)) == expected(a, b)


@pytest.mark.parametrize("backend", BACKENDS)
def test_ties_round_to_even_and_twice(backend):
    ones = bf16([[1.0], [1.0], [1.0]])
    # 1 + 2**-24 is halfway between two float32 values: to even, 1.0.
    assert bits(bm.bf16_matmul(bf16([[1.0, 2.0**-24, 0.0]]), ones, backend)) == [[0x3F80]]
    # 1 + 2**-8 + 2**-30: float32 gives 1 + 2**-8, a bfloat16 halfway point, which goes to even
    # (1.0). Rounding straight to bfloat16 would give 1 + 2**-7; exact_ops.py rounds twice too.
    assert bits(bm.bf16_matmul(bf16([[1.0, 2.0**-8, 2.0**-30]]), ones, backend)) == [[0x3F80]]
    # -(1 + 3 * 2**-8) is a bfloat16 halfway point: to even, -(1 + 2**-6).
    assert bits(bm.bf16_matmul(bf16([[-1.0, -(2.0**-7), -(2.0**-8)]]), ones, backend)) == [[0xBF82]]


@pytest.mark.parametrize("backend", BACKENDS)
def test_linear_adds_the_bias_before_rounding(backend):
    g = torch.Generator().manual_seed(4)
    x = torch.randn(5, 30, generator=g).to(BF16)
    w = (torch.randn(7, 30, generator=g) * 0.02).to(BF16)
    bias = (torch.randn(7, generator=g) * 0.02).to(BF16)
    assert bits(bm.bf16_linear(x, w, bias, backend)) == expected(x, w.T, bias)


def test_batched_and_column_chunks():
    g = torch.Generator().manual_seed(5)
    a = torch.randn(3, 4, 20, generator=g).to(BF16)
    b = torch.randn(3, 20, 9, generator=g).to(BF16)
    out = bm.bf16_matmul(a, b, "int64", max_cols=4)
    for i in range(3):
        assert bits(out[i]) == expected(a[i], b[i])


def test_zero_rows_and_columns():
    a = bf16([[0.0, 0.0], [1.0, 2.0]])
    b = bf16([[0.0, 3.0], [0.0, 1.0]])
    assert bits(bm.bf16_matmul(a, b)) == expected(a, b)
    assert bits(bm.bf16_matmul(bf16([[0.0, 0.0]]), b)) == [[0, 0]]


def test_apple_gpu_gives_the_cpu_bytes():
    if not torch.backends.mps.is_available():
        pytest.skip("no Apple GPU")
    g = torch.Generator().manual_seed(6)
    a = torch.randn(64, 384, generator=g).to(BF16)
    b = (torch.randn(384, 96, generator=g) * 0.02).to(BF16)
    want = bm.bf16_matmul(a, b).view(torch.int16)
    for backend in BACKENDS:
        assert torch.equal(bm.bf16_matmul(a.to("mps"), b.to("mps"), backend).cpu().view(torch.int16), want)


def test_pow2_covers_every_shift():
    t = torch.arange(63, dtype=torch.int64)
    assert bm.pow2(t).tolist() == [1 << i for i in range(63)]


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_compiled_path_gives_the_same_bytes(device):
    # torch.compile on the Apple GPU once got 1 << 40 wrong (see pow2): the fused path must
    # give exactly the bytes of the plain one, including the wide-range case.
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("no Apple GPU")
    g = torch.Generator().manual_seed(7)
    a = (torch.randn(8, 48, generator=g) * torch.exp2(torch.randint(-40, 40, (8, 48), generator=g).float())).to(BF16)
    b = torch.randn(48, 6, generator=g).to(BF16)
    want = bm.bf16_matmul(a, b).view(torch.int16)
    got = bm.bf16_matmul(a.to(device), b.to(device), fuse=True).cpu().view(torch.int16)
    assert torch.equal(got, want)
