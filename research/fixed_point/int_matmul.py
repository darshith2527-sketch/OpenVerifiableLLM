"""Exact Q16 matmul at the shapes of OpenVerifiableLLM's model (issue #534).

Every number is Q16 fixed point: an int64 equal to value * 2**16. The product of two Q16
numbers is Q32, so a matmul is an integer sum of products, shifted right by 16 (floor).
Integer addition gives the same result in any order, so every device should give the same
bytes, as long as no sum overflows int64 (`check_no_overflow` rules that out from the inputs).

Methods compared:
  int64    torch.matmul on int64 tensors.
  limbs    float32 matmuls on small integer pieces ("limbs") of each number. Each float32
           matmul only adds integers whose absolute values sum to at most 2**24, so every
           partial sum is exactly representable and the result is the same whatever the
           order of the additions or the use of fused multiply-add. The pieces are then
           recombined in int64. This needs only float32 matmul, which every GPU has.
  float32  the ordinary float32 matmul of the same values, for contrast. Not exact.

Run:  python research/fixed_point/int_matmul.py            (CPU plus any Apple or NVIDIA GPU)
      python research/fixed_point/int_matmul.py --devices cpu,cuda
"""

from __future__ import annotations

import argparse
import hashlib
import random
import time

import torch

F = 16
ONE = 1 << F
EXACT_F32 = 1 << 24  # float32 holds every integer up to 2**24 exactly
SEED = 1234


def check_no_overflow(a: torch.Tensor, b: torch.Tensor) -> None:
    """Fail unless K * max|a| * max|b| fits in int64: then no partial sum can overflow."""
    k = a.shape[-1]
    bound = k * int(a.abs().max()) * int(b.abs().max())
    if bound >= 1 << 63:
        raise OverflowError(f"sum of products could reach {bound}, beyond int64")


def split_limbs(x: torch.Tensor, bits: int) -> list[torch.Tensor]:
    """x == sum(limb << (bits * i)). Lower limbs are in [0, 2**bits); the top one is signed."""
    n = max(1, -(-(int(x.abs().max()).bit_length() + 1) // bits))
    mask = (1 << bits) - 1
    limbs = []
    for _ in range(n - 1):
        limbs.append(x & mask)
        x = x >> bits  # arithmetic shift: floor division by 2**bits
    limbs.append(x)
    return limbs


def matmul_int64(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    check_no_overflow(a, b)
    return a @ b


def matmul_limbs(a: torch.Tensor, b: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """a @ b exactly, using only float32 matmuls whose partial sums stay below 2**24."""
    check_no_overflow(a, b)
    k = a.shape[-1]
    acc = None
    for i, ai in enumerate(split_limbs(a, bits)):
        for j, bj in enumerate(split_limbs(b, bits)):
            term = int(ai.abs().max()) * int(bj.abs().max())
            if term == 0:
                continue
            chunk = EXACT_F32 // term  # chunk * term <= 2**24 bounds every partial sum
            if chunk == 0:
                raise ValueError(f"limbs of {bits} bits are too wide for float32")
            af, bf = ai.to(torch.float32), bj.to(torch.float32)
            for k0 in range(0, k, chunk):
                part = (af[..., k0 : k0 + chunk] @ bf[..., k0 : k0 + chunk, :]).to(torch.int64)
                part = part << (bits * (i + j))
                acc = part if acc is None else acc + part
    if acc is None:
        return torch.zeros(a.shape[:-1] + b.shape[-1:], dtype=torch.int64, device=a.device)
    return acc


def to_q16(x: torch.Tensor) -> torch.Tensor:
    return torch.round(x.to(torch.float64) * ONE).to(torch.int64)


def model_shapes(rows: int, seed: int = SEED) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
    """The model's matmuls (embed_dim 384, 6 heads, MLP 1536, vocab 32000, context 512) with
    Q16 values of typical size: activations ~N(0, 1), weights ~N(0, 0.02), attention rows
    that sum to 1. `rows` is batch * context tokens; 1024 is the 2 x 512 batch used in #534."""
    g = torch.Generator().manual_seed(seed)
    d, heads, hidden, vocab, ctx = 384, 6, 1536, 32000, 512
    hd = d // heads
    seqs = max(1, rows // ctx)

    def act(*shape):
        return to_q16(torch.randn(*shape, generator=g, dtype=torch.float64))

    def weight(*shape):
        return to_q16(0.02 * torch.randn(*shape, generator=g, dtype=torch.float64))

    probs = torch.softmax(torch.randn(seqs * heads, ctx, ctx, generator=g, dtype=torch.float64), -1)
    return [
        ("attn.c_attn", act(rows, d), weight(d, 3 * d)),
        ("attn q @ k^T", act(seqs * heads, ctx, hd), act(seqs * heads, hd, ctx)),
        ("attn att @ v", to_q16(probs), act(seqs * heads, ctx, hd)),
        ("attn.c_proj", act(rows, d), weight(d, d)),
        ("mlp.c_fc", act(rows, d), weight(d, hidden)),
        ("mlp.c_proj", act(rows, hidden), weight(hidden, d)),
        ("lm_head", act(rows, d), weight(d, vocab)),
    ]


def digest(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def spot_check(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, n: int = 16) -> bool:
    """Recompute n random output entries with Python integers (unbounded, exact)."""
    rng = random.Random(SEED)
    a2, b2, o2 = a.reshape(-1, *a.shape[-2:]), b.reshape(-1, *b.shape[-2:]), out.reshape(-1, *out.shape[-2:])
    for _ in range(n):
        z, r, c = rng.randrange(a2.shape[0]), rng.randrange(a2.shape[1]), rng.randrange(b2.shape[2])
        want = sum(x * y for x, y in zip(a2[z, r].tolist(), b2[z, :, c].tolist(), strict=True)) >> F
        if int(o2[z, r, c]) != want:
            return False
    return True


def timed(fn, device: str, repeat: int):
    """Run once to warm up (GPU only), then return the last result and the mean time in ms."""
    def sync():
        if device == "mps":
            torch.mps.synchronize()
        elif device.startswith("cuda"):
            torch.cuda.synchronize()

    if device != "cpu":
        fn(); sync()
    start = time.perf_counter()
    for _ in range(repeat):
        out = fn()
    sync()
    return out, (time.perf_counter() - start) / repeat * 1e3


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default = ["cpu"] + ["mps"] * torch.backends.mps.is_available() + ["cuda"] * torch.cuda.is_available()
    ap.add_argument("--devices", default=",".join(default))
    ap.add_argument("--rows", type=int, default=1024, help="tokens per matmul (batch x context)")
    ap.add_argument("--limb-bits", type=int, default=8)
    ap.add_argument("--repeat", type=int, default=3, help="timed runs on GPUs (CPU runs once)")
    args = ap.parse_args()
    devices = args.devices.split(",")
    torch.manual_seed(SEED)
    # No TF32 or other reduced-precision float32 matmul: the limbs method needs real float32.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    print(f"torch {torch.__version__}; devices {devices}; rows {args.rows}; limb bits {args.limb_bits}")
    if "cuda" in devices:
        print(f"GPU {torch.cuda.get_device_name()}; CUDA {torch.version.cuda}")
    print("'match' means the Q16 output bytes equal the CPU int64 result's bytes.\n")
    print(f"{'matmul':14} {'device':6} {'method':8} {'match':6} {'ms':>9}  output sha256")
    all_exact, float_differs, unsupported = True, [], set()
    for name, a, b in model_shapes(args.rows):
        ref = matmul_int64(a, b) >> F
        ok = spot_check(a, b, ref)
        all_exact &= ok
        print(f"{name:14} inputs {digest(a)[:12]} {digest(b)[:12]}; python spot check {'ok' if ok else 'FAILED'}")
        floats = {}
        for dev in devices:
            ad, bd = a.to(dev), b.to(dev)
            reps = 1 if dev == "cpu" else args.repeat
            runs = [
                ("int64", lambda ad=ad, bd=bd: matmul_int64(ad, bd) >> F),
                ("limbs", lambda ad=ad, bd=bd: matmul_limbs(ad, bd, args.limb_bits) >> F),
                ("float32", lambda ad=ad, bd=bd: (ad.float() / ONE) @ (bd.float() / ONE)),
            ]
            for method, fn in runs:
                try:
                    out, ms = timed(fn, dev, reps)
                except (RuntimeError, NotImplementedError) as err:
                    unsupported.add(f"{method} on {dev}")
                    print(f"{'':14} {dev:6} {method:8} {'-':6} {'-':>9}  not supported: {str(err).splitlines()[0][:60]}")
                    continue
                if method == "float32":
                    floats[dev] = digest(out)
                    match = "-"
                else:
                    same = torch.equal(out.cpu(), ref)
                    all_exact &= same
                    match = "yes" if same else "NO"
                print(f"{'':14} {dev:6} {method:8} {match:6} {ms:9.1f}  {digest(out)[:16]}")
        if len(set(floats.values())) > 1:
            float_differs.append(name)
    print()
    print("exact methods: every output matches on every device" if all_exact else "exact methods: MISMATCH")
    if len(devices) > 1:
        print(f"float32 contrast: outputs differ between devices for {len(float_differs)} of 7 matmuls")
    if unsupported:
        print("not supported here: " + ", ".join(sorted(unsupported)))
    return 0 if all_exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
