"""Tiny fixed-point training: the same bits on any hardware.

Roadmap question: bits match only on the training GPU architecture. Float
sums give different bits when the order of additions changes, and different
hardware adds in different orders. Integer addition gives the same result in
any order (as long as nothing overflows), so a model trained only with
integers, shifts and floor division should hash the same everywhere.

This trains a small character model (two characters in, next character out)
in Q16 fixed point: every number is an int64 equal to value * 2**16.
Rounding is always floor: `>>` and `//` floor in Python, NumPy and PyTorch.

Backends that must agree bit for bit:
  python  plain Python ints (the reference, slow)
  numpy   int64 arrays
  torch   int64 tensors, on cpu or mps

Run:  python research/fixed_point/tiny_train.py --compare
"""

from __future__ import annotations

import argparse
import hashlib
import math
import time

F = 16
ONE = 1 << F
LOG2E = 94548  # round(log2(e) * 2**16)
# 2**f on [0, 1) as 1 + f*(C1 + f*(C2 + f*C3)), coefficients in Q16.
C1, C2, C3 = 45594, 14752, 5190
MAX_SHIFT = 40  # 2**-40 is 0 in Q16; also keeps shift counts defined
LIMIT = 1 << 40  # any |value| above this means the model is blowing up

D, H = 8, 32  # embedding size, hidden size
LR = ONE // 2
SEED = 1234

CORPUS = (
    "a model you can check is a model you can trust. "
    "the same data, the same code and the same seed should give the same bits. "
    "floating point sums depend on the order of the additions, "
    "and every chip adds in its own order. "
    "integers do not care about order, so integer training "
    "should give the same bits on every machine. "
    "this small test trains a tiny model to guess the next letter "
    "and prints a hash of its weights at the end. "
)

VOCAB = sorted(set(CORPUS))
V = len(VOCAB)
IDS = [VOCAB.index(c) for c in CORPUS]
SAMPLES = [(IDS[i - 2], IDS[i - 1], IDS[i]) for i in range(2, len(IDS))]
NAMES = ("E", "W1", "b1", "W2", "b2")
SHAPES = {"E": (V, D), "W1": (2 * D, H), "b1": (H,), "W2": (H, V), "b2": (V,)}


def batch(step: int, size: int) -> list[tuple[int, int, int]]:
    return [SAMPLES[(step * size + j) % len(SAMPLES)] for j in range(size)]


def init_params() -> dict[str, list]:
    """Integer-only initialization from a 64-bit LCG, as nested lists."""
    state = SEED
    scale = {"E": 6554, "W1": 6554, "W2": 6554}  # about 0.1

    def draw(a: int) -> int:
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        return (state >> 33) % (2 * a + 1) - a

    params = {}
    for name in NAMES:
        shape = SHAPES[name]
        if name.startswith("b"):
            params[name] = [0] * shape[0]
        else:
            params[name] = [
                [draw(scale[name]) for _ in range(shape[1])] for _ in range(shape[0])
            ]
    return params


def hash_flat(flat: dict[str, list[int]]) -> str:
    h = hashlib.sha256()
    for name in NAMES:
        h.update(name.encode())
        h.update(b"".join(v.to_bytes(8, "little", signed=True) for v in flat[name]))
    return h.hexdigest()


def flatten(params: dict[str, list]) -> dict[str, list[int]]:
    out = {}
    for name, p in params.items():
        out[name] = list(p) if name.startswith("b") else [v for row in p for v in row]
    return out


def display_loss(p_true: list[int]) -> float:
    """Mean cross-entropy, for printing only. Never feeds back into training."""
    return sum(-math.log(max(p, 1) / ONE) for p in p_true) / len(p_true)


# --- plain Python reference -------------------------------------------------


def exp2_q(t: int) -> int:
    """2**(t / 2**16) in Q16, for t <= 0."""
    n = t >> F
    f = t - (n << F)
    p = ((C3 * f) >> F) + C2
    p = ((p * f) >> F) + C1
    p = ((p * f) >> F) + ONE
    return p >> min(-n, MAX_SHIFT)


def train_python(steps: int, size: int, log_every: int = 0):
    P = init_params()
    E, W1, b1, W2, b2 = (P[n] for n in NAMES)
    for step in range(steps):
        dE = [[0] * D for _ in range(V)]
        dW1 = [[0] * H for _ in range(2 * D)]
        db1 = [0] * H
        dW2 = [[0] * V for _ in range(H)]
        db2 = [0] * V
        p_true = []
        for c1, c2, y in batch(step, size):
            x = E[c1] + E[c2]
            z1 = [
                (sum(x[k] * W1[k][j] for k in range(2 * D)) >> F) + b1[j]
                for j in range(H)
            ]
            h = [max(v, 0) for v in z1]
            lg = [
                (sum(h[k] * W2[k][j] for k in range(H)) >> F) + b2[j] for j in range(V)
            ]
            m = max(lg)
            e = [exp2_q(((v - m) * LOG2E) >> F) for v in lg]
            s = sum(e)
            p = [(v << F) // s for v in e]
            p_true.append(p[y])
            g = [(p[j] - (ONE if j == y else 0)) // size for j in range(V)]
            for k in range(H):
                for j in range(V):
                    dW2[k][j] += h[k] * g[j]
            for j in range(V):
                db2[j] += g[j]
            dh = [
                (sum(g[j] * W2[k][j] for j in range(V)) >> F) if z1[k] > 0 else 0
                for k in range(H)
            ]
            for k in range(2 * D):
                for j in range(H):
                    dW1[k][j] += x[k] * dh[j]
            for j in range(H):
                db1[j] += dh[j]
            dx = [sum(dh[j] * W1[k][j] for j in range(H)) >> F for k in range(2 * D)]
            for k in range(D):
                dE[c1][k] += dx[k]
                dE[c2][k] += dx[D + k]
        # Per-example products are summed first and shifted once, like a matmul.
        for W, dW in ((W2, dW2), (W1, dW1)):
            for k, row in enumerate(W):
                for j in range(len(row)):
                    row[j] -= (LR * (dW[k][j] >> F)) >> F
        for W, dW in ((E, dE),):
            for k, row in enumerate(W):
                for j in range(len(row)):
                    row[j] -= (LR * dW[k][j]) >> F
        for b, db in ((b1, db1), (b2, db2)):
            for j in range(len(b)):
                b[j] -= (LR * db[j]) >> F
        biggest = max(abs(v) for vals in flatten(P).values() for v in vals)
        assert biggest < LIMIT, f"step {step}: value {biggest} too large"
        if log_every and (step + 1) % log_every == 0:
            print(f"  python step {step + 1:4d}  loss {display_loss(p_true):.3f}")
    return flatten(P), display_loss(p_true)


# --- NumPy and PyTorch -------------------------------------------------------


def train_array(
    steps: int,
    size: int,
    backend: str = "numpy",
    device: str = "cpu",
    log_every: int = 0,
):
    """Same arithmetic as train_python, on whole arrays."""
    if backend == "numpy":
        import numpy as np

        def arr(v):
            return np.array(v, dtype=np.int64)

        def to_list(a):
            return [int(v) for v in a.reshape(-1)]

        def scatter(dE, idx, val):
            np.add.at(dE, idx, val)

        def zeros_like(a):
            return np.zeros_like(a)

        def fdiv(a, b):
            return a // b

        def clip_neg(n):
            return np.minimum(-n, MAX_SHIFT)
    else:
        import torch

        def arr(v):
            return torch.tensor(v, dtype=torch.int64, device=device)

        def to_list(a):
            return [int(v) for v in a.reshape(-1).cpu().tolist()]

        def scatter(dE, idx, val):
            dE.index_add_(0, idx, val)

        def zeros_like(a):
            return torch.zeros_like(a)

        def fdiv(a, b):
            return torch.div(a, b, rounding_mode="floor")

        def clip_neg(n):
            return torch.clamp(-n, max=MAX_SHIFT)

    P = {name: arr(v) for name, v in init_params().items()}
    E, W1, b1, W2, b2 = (P[n] for n in NAMES)
    rows = arr(list(range(size)))
    for step in range(steps):
        c1, c2, y = (arr(list(col)) for col in zip(*batch(step, size), strict=True))
        x = arr([[0] * (2 * D)] * size)
        x[:, :D] = E[c1]
        x[:, D:] = E[c2]
        z1 = ((x @ W1) >> F) + b1
        h = z1 * (z1 > 0)
        lg = ((h @ W2) >> F) + b2
        m = (
            lg.max(1, keepdims=True)
            if backend == "numpy"
            else lg.max(1, keepdim=True).values
        )
        t = ((lg - m) * LOG2E) >> F
        n = t >> F
        f = t - (n << F)
        e = ((C3 * f) >> F) + C2
        e = ((e * f) >> F) + C1
        e = ((e * f) >> F) + ONE
        e = e >> clip_neg(n)
        s = e.sum(1, keepdims=True) if backend == "numpy" else e.sum(1, keepdim=True)
        p = fdiv(e << F, s)
        p_true = to_list(p[rows, y])
        g = p.clone() if backend != "numpy" else p.copy()
        g[rows, y] -= ONE
        g = fdiv(g, size)
        dW2 = h.T @ g
        db2 = g.sum(0)
        dh = ((g @ W2.T) >> F) * (z1 > 0)
        dW1 = x.T @ dh
        db1 = dh.sum(0)
        dx = (dh @ W1.T) >> F
        dE = zeros_like(E)
        scatter(dE, c1, dx[:, :D])
        scatter(dE, c2, dx[:, D:])
        W2 -= (LR * (dW2 >> F)) >> F
        W1 -= (LR * (dW1 >> F)) >> F
        E -= (LR * dE) >> F
        b1 -= (LR * db1) >> F
        b2 -= (LR * db2) >> F
        biggest = max(int(abs(v).max()) for v in P.values())
        assert biggest < LIMIT, f"step {step}: value {biggest} too large"
        if log_every and (step + 1) % log_every == 0:
            print(
                f"  {backend}-{device} step {step + 1:4d}  loss {display_loss(p_true):.3f}"
            )
    return {name: to_list(v) for name, v in P.items()}, display_loss(p_true)


# --- float32 contrast --------------------------------------------------------


def train_float(steps: int, size: int, reverse: bool) -> str:
    """The same model in float32. With reverse=True every matmul adds its terms
    in the opposite order: the same maths, so only rounding can differ."""
    import numpy as np

    def mm(a, b):
        return a[:, ::-1] @ b[::-1, :] if reverse else a @ b

    P = {k: np.array(v, dtype=np.float64) / ONE for k, v in init_params().items()}
    P = {k: v.astype(np.float32) for k, v in P.items()}
    E, W1, b1, W2, b2 = (P[n] for n in NAMES)
    lr = np.float32(LR / ONE)
    rows = np.arange(size)
    for step in range(steps):
        c1, c2, y = (np.array(col) for col in zip(*batch(step, size), strict=True))
        x = np.concatenate([E[c1], E[c2]], axis=1)
        z1 = mm(x, W1) + b1
        h = np.maximum(z1, 0)
        lg = mm(h, W2) + b2
        e = np.exp(lg - lg.max(1, keepdims=True))
        p = e / e.sum(1, keepdims=True)
        g = p.copy()
        g[rows, y] -= 1
        g /= np.float32(size)
        dW2, db2 = mm(h.T, g), g.sum(0)
        dh = mm(g, W2.T) * (z1 > 0)
        dW1, db1 = mm(x.T, dh), dh.sum(0)
        dx = mm(dh, W1.T)
        dE = np.zeros_like(E)
        np.add.at(dE, c1, dx[:, :D])
        np.add.at(dE, c2, dx[:, D:])
        for W, dW in ((W2, dW2), (W1, dW1), (E, dE), (b1, db1), (b2, db2)):
            W -= lr * dW
    return hashlib.sha256(
        b"".join(P[n].astype("<f4").tobytes() for n in NAMES)
    ).hexdigest()


# --- command line ------------------------------------------------------------


def run(name: str, steps: int, size: int, log_every: int = 0):
    t0 = time.perf_counter()
    if name == "python":
        flat, loss = train_python(steps, size, log_every)
    elif name == "numpy":
        flat, loss = train_array(steps, size, "numpy", log_every=log_every)
    else:
        flat, loss = train_array(steps, size, "torch", name.split("-")[1], log_every)
    return hash_flat(flat), loss, time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--backend",
        default="numpy",
        choices=["python", "numpy", "torch-cpu", "torch-mps"],
    )
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument(
        "--compare", action="store_true", help="run every backend and compare hashes"
    )
    args = ap.parse_args()

    print(f"vocab {V}, samples {len(SAMPLES)}, steps {args.steps}, batch {args.batch}")
    if not args.compare:
        digest, loss, secs = run(args.backend, args.steps, args.batch, log_every=50)
        print(f"{args.backend}: loss {loss:.3f}, {secs:.1f}s\nsha256 {digest}")
        return 0

    results = {}
    for name in ("python", "numpy", "torch-cpu", "torch-mps"):
        try:
            results[name] = run(name, args.steps, args.batch)
        except Exception as exc:  # e.g. an op MPS does not support for int64
            print(
                f"{name:10s} could not run: {type(exc).__name__}: {str(exc).splitlines()[0][:120]}"
            )
            continue
        digest, loss, secs = results[name]
        print(f"{name:10s} {digest[:16]}  loss {loss:.3f}  {secs:6.1f}s")
    ref = results["python"][0]
    same = all(r[0] == ref for r in results.values())
    print("fixed point:", "ALL MATCH" if same else "MISMATCH")

    a = train_float(args.steps, args.batch, reverse=False)
    b = train_float(args.steps, args.batch, reverse=True)
    print(
        f"float32 contrast: forward-order {a[:16]}  reverse-order {b[:16]}  ->",
        "match" if a == b else "DIFFER",
    )
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
