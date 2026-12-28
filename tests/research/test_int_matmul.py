import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

PATH = Path(__file__).resolve().parents[2] / "research" / "fixed_point" / "int_matmul.py"
spec = importlib.util.spec_from_file_location("int_matmul", PATH)
im = importlib.util.module_from_spec(spec)
spec.loader.exec_module(im)


def exact(a, b):
    """a @ b with Python integers, which cannot round or overflow."""
    a, b = a.tolist(), b.tolist()
    return torch.tensor(
        [[sum(x * y for x, y in zip(row, col, strict=True)) for col in zip(*b, strict=True)] for row in a], dtype=torch.int64
    )


def ints(shape, bits, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-(2**bits), 2**bits, shape, generator=g, dtype=torch.int64)


@pytest.mark.parametrize("bits", [4, 7, 8])
def test_limbs_recombine_to_the_number(bits):
    x = torch.cat([ints((500,), 30, 1), torch.tensor([0, -1, 1, -(2**40), 2**40 - 1])])
    limbs = im.split_limbs(x, bits)
    total = sum(limb << (bits * i) for i, limb in enumerate(limbs))
    assert torch.equal(total, x)
    assert all(int(limb.min()) >= 0 and int(limb.max()) < 2**bits for limb in limbs[:-1])


@pytest.mark.parametrize("bits", [6, 8])
def test_limbs_matmul_is_exact(bits):
    a, b = ints((7, 40), 20, 2), ints((40, 5), 20, 3)
    assert torch.equal(im.matmul_limbs(a, b, bits), exact(a, b))


def test_limbs_stay_exact_when_float32_sums_would_round():
    # 3000 products of 8-bit limbs add up far beyond 2**24: without splitting the
    # long row into chunks, float32 would round these sums.
    a = torch.full((2, 3000), 255, dtype=torch.int64)
    b = torch.full((3000, 2), 255, dtype=torch.int64)
    unchunked = (a.float() @ b.float()).to(torch.int64)
    assert not torch.equal(unchunked, a @ b)
    assert torch.equal(im.matmul_limbs(a, b, 8), exact(a, b))


def test_batched_matmul_is_exact():
    a, b = ints((3, 4, 33), 18, 4), ints((3, 33, 6), 18, 5)
    want = torch.stack([exact(a[i], b[i]) for i in range(3)])
    assert torch.equal(im.matmul_limbs(a, b), want)
    assert torch.equal(im.matmul_int64(a, b), want)


def test_q16_shift_floors_negative_values():
    assert int(torch.tensor(-1) >> im.F) == -1
    assert int(torch.tensor(-im.ONE) >> im.F) == -1
    assert int(torch.tensor(im.ONE - 1) >> im.F) == 0


def test_overflow_is_refused():
    big = torch.full((1, 4), 2**31, dtype=torch.int64)
    with pytest.raises(OverflowError):
        im.matmul_int64(big, big.T)
    with pytest.raises(OverflowError):
        im.matmul_limbs(big, big.T)


def test_all_zero_input():
    a = torch.zeros((2, 3), dtype=torch.int64)
    assert torch.equal(im.matmul_limbs(a, ints((3, 4), 10, 6)), torch.zeros((2, 4), dtype=torch.int64))


def test_apple_gpu_gives_the_cpu_bytes():
    if not torch.backends.mps.is_available():
        pytest.skip("no Apple GPU")
    a, b = ints((64, 384), 19, 7), ints((384, 96), 13, 8)
    want = a @ b
    assert torch.equal(im.matmul_int64(a.to("mps"), b.to("mps")).cpu(), want)
    assert torch.equal(im.matmul_limbs(a.to("mps"), b.to("mps")).cpu(), want)
