import importlib.util
import math
from pathlib import Path

import pytest

PATH = (
    Path(__file__).resolve().parents[2] / "research" / "fixed_point" / "tiny_train.py"
)
spec = importlib.util.spec_from_file_location("tiny_train", PATH)
tt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tt)

STEPS, BATCH = 40, 16


@pytest.fixture(scope="module")
def reference():
    return tt.run("python", STEPS, BATCH)[0]


@pytest.mark.parametrize("backend", ["numpy", "torch-cpu"])
def test_backends_match_python_bit_for_bit(backend, reference):
    assert tt.run(backend, STEPS, BATCH)[0] == reference


def test_mps_matches_python_bit_for_bit(reference):
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("no Apple GPU")
    assert tt.run("torch-mps", STEPS, BATCH)[0] == reference


def test_same_run_twice_is_identical(reference):
    assert tt.run("python", STEPS, BATCH)[0] == reference


def test_exp2_is_close_to_the_real_thing():
    for t in range(-20 * tt.ONE, 1, 997):
        want = 2 ** (t / tt.ONE) * tt.ONE
        assert abs(tt.exp2_q(t) - want) <= max(4, want * 2e-3)


def test_model_learns():
    _, loss, _ = tt.run("numpy", 300, 32)
    assert loss < math.log(tt.V) - 0.8


def test_float32_order_changes_the_bits():
    # The problem fixed point solves: same maths, different addition order.
    assert tt.train_float(STEPS, BATCH, reverse=False) != tt.train_float(
        STEPS, BATCH, reverse=True
    )
