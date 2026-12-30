"""Exact bfloat16 matmul with integer arithmetic (issue #534).

Target: for bfloat16 inputs, the exact sum of products (plus bias), rounded to float32 and then
to bfloat16, both to nearest with ties to even. That is what `exact_matmul` and `ExactLinear`
in yashasl's research/exact-cpu-gpu/exact_ops.py produce, using float64 and a certified
rounding.

Here every step is integer arithmetic, so it gives the same bytes on any device by
construction:
  1. Each bfloat16 value is exactly m * 2**e with an integer |m| < 256 (read from its bits).
  2. Values are grouped by exponent into buckets. Within a bucket every value is an integer
     times the bucket's power of two, small enough that a whole dot product fits in int64.
  3. Each pair of buckets is one integer matmul (int64, or the float32 "limbs" method from
     int_matmul.py for GPUs without int64 matmul). The results are added, shifted by their
     powers of two, into a multi-word integer accumulator (30-bit words), so nothing rounds.
  4. The accumulator is rounded to float32 and then to bfloat16 with integer operations, and
     the bits are assembled directly.

Run:  python research/fixed_point/bf16_matmul.py --exact-ops PATH/TO/exact_ops.py
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import math
import struct
import sys
import time
from fractions import Fraction
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from int_matmul import matmul_int64, matmul_limbs  # noqa: E402

WORD = 30
MASK = (1 << WORD) - 1
BF16 = torch.bfloat16
SEED = 1234


# ---------------------------------------------------------------------------------------------
# 1. bfloat16 values as integer * power of two
# ---------------------------------------------------------------------------------------------
def decode_bf16(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x == m * 2**e exactly, with int64 m (|m| < 256) and e, read from the bfloat16 bits."""
    bits = x.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    sign, expo, frac = bits >> 15, (bits >> 7) & 0xFF, bits & 0x7F
    if bool((expo == 0xFF).any()):
        raise ValueError("inf or nan in the input")
    normal = expo > 0
    m = torch.where(normal, frac | 0x80, frac)
    e = torch.where(normal, expo - 134, torch.full_like(expo, -133))
    return torch.where(sign == 1, -m, m), e


def pow2(t: torch.Tensor) -> torch.Tensor:
    """2**t for int64 t in [0, 63), by table lookup. torch.compile on the Apple GPU (torch
    2.14.0) computes `torch.ones_like(t) << t` in 32 bits, so 1 << 40 gives 256; a lookup has
    no such trap."""
    return torch.tensor([1 << i for i in range(63)], dtype=torch.int64, device=t.device)[t]


def buckets(m: torch.Tensor, e: torch.Tensor, width: int) -> list[tuple[int, torch.Tensor]]:
    """Split m * 2**e into [(base, ints)] with sum(ints * 2**base) == the values, where each
    ints is an int64 tensor with |ints| < 2**(8 + width). Empty buckets are left out."""
    nz = m != 0
    if not bool(nz.any()):
        return []
    lo, hi = int(e[nz].min()), int(e[nz].max())
    out = []
    for base in range(lo, hi + 1, width):
        inside = nz & (e >= base) & (e < base + width)
        if bool(inside.any()):
            shift = torch.where(inside, e - base, torch.zeros_like(e))
            out.append((base, torch.where(inside, m * pow2(shift), torch.zeros_like(m))))
    return out


# ---------------------------------------------------------------------------------------------
# 2. Multi-word integer accumulator: value = sum(words[j] * 2**(WORD * j)) * 2**base
# ---------------------------------------------------------------------------------------------
def normalize(words: list[torch.Tensor]) -> None:
    """Carry so every word but the top one is in [0, 2**WORD). The value is unchanged."""
    for j in range(len(words) - 1):
        carry = words[j] >> WORD  # floor division by 2**WORD
        words[j] = words[j] & MASK
        words[j + 1] = words[j + 1] + carry


def add_shifted(words: list[torch.Tensor], p: torch.Tensor, shift: int) -> None:
    """words += p * 2**shift, for int64 p with |p| < 2**62, without carrying.

    Each call adds at most one term below 2**60 to any word, so after up to PAIRS_PER_CARRY
    calls on normalized words every word is still below 2**63; normalize() then carries."""
    q, r = divmod(shift, WORD)
    pieces = [p & MASK, (p >> WORD) & MASK, p >> (2 * WORD)]  # p == sum(pieces[i] * 2**(30 i))
    for i, piece in enumerate(pieces):
        words[q + i] = words[q + i] + piece * (1 << r)


PAIRS_PER_CARRY = 7  # 7 * 2**60 + 2**30 < 2**63


def bit_length(x: torch.Tensor) -> torch.Tensor:
    """Bit length of positive int64 values below 2**32."""
    n = torch.zeros_like(x)
    for s in (16, 8, 4, 2, 1):
        t = x >> s
        big = t > 0
        x = torch.where(big, t, x)
        n = n + torch.where(big, s, 0)
    return n + 1


def round_words(words: list[torch.Tensor], base: int) -> torch.Tensor:
    """The accumulator's value rounded to float32 and then to bfloat16 (each to nearest, ties
    to even), with integer operations only. Returns bfloat16."""
    out, bad = _round_core(words, base)
    if bool(bad.any()):
        raise OverflowError("result outside float32's normal range (not handled here)")
    return out.view(BF16)


def _round_core(words: list[torch.Tensor], base: int) -> tuple[torch.Tensor, torch.Tensor]:
    """round_words without the range check: int16 bfloat16 bits, and where the result is out
    of float32's normal range."""
    n = len(words)
    neg = words[-1] < 0
    words = [torch.where(neg, -w, w) for w in words]
    normalize(words)  # now the magnitude, every word in [0, 2**WORD)
    # The highest non-zero word h (words[0] is always 0, so h >= 1), the word below it, and
    # whether any word below those two is non-zero (the sticky bit).
    found = torch.zeros_like(neg)
    top, nxt, h = torch.ones_like(words[0]), torch.zeros_like(words[0]), torch.ones_like(words[0])
    for j in range(n - 1, 0, -1):
        new = ~found & (words[j] != 0)
        top, nxt = torch.where(new, words[j], top), torch.where(new, words[j - 1], nxt)
        h = torch.where(new, j, h)
        found = found | new
    zero = ~found
    sticky, below = torch.zeros_like(neg), torch.zeros_like(neg)
    for j in range(n - 2):
        below = below | (words[j] != 0)  # some word <= j is non-zero
        sticky = torch.where(h == j + 2, below, sticky)
    t = (top << WORD) | nxt  # the top 31 to 60 bits of the magnitude
    drop = WORD + bit_length(top) - 24  # bits to drop for a 24-bit significand (>= 7)
    q = t >> drop
    rem = t & (pow2(drop) - 1)
    half = pow2(drop - 1)
    up = (rem > half) | ((rem == half) & (sticky | ((q & 1) == 1)))
    q = q + up.to(torch.int64)
    exp = drop + base + WORD * (h - 1)  # value = q * 2**exp
    carry = q == (1 << 24)
    q = torch.where(carry, q >> 1, q)
    exp = exp + carry.to(torch.int64)
    field = exp + 23 + 127
    bad = ((field < 1) | (field > 254)) & ~zero
    f32 = (neg.to(torch.int64) << 31) | (field << 23) | (q - (1 << 23))
    f32 = torch.where(zero, torch.zeros_like(f32), f32)
    lsb = (f32 >> 16) & 1  # float32 -> bfloat16, nearest, ties to even
    b16 = (f32 + 0x7FFF + lsb) >> 16
    b16 = torch.where(b16 >= 1 << 15, b16 - (1 << 16), b16)  # as signed 16-bit
    return b16.to(torch.int16), bad


# ---------------------------------------------------------------------------------------------
# 3. The matmul
# ---------------------------------------------------------------------------------------------
def _finish(ps: list[torch.Tensor], shifts: tuple[int, ...], base: int, n_words: int):
    """Add the bucket-pair results into the accumulator and round it: only element-wise
    integer operations, which torch.compile can fuse into a few kernels."""
    words = [torch.zeros_like(ps[0]) for _ in range(n_words)]
    for i, (p, shift) in enumerate(zip(ps, shifts, strict=True)):
        add_shifted(words, p, shift)
        if (i + 1) % PAIRS_PER_CARRY == 0:
            normalize(words)
    normalize(words)
    return _round_core(words, base)


_compiled = {}


def bf16_matmul(a: torch.Tensor, b: torch.Tensor, backend: str = "int64", max_cols: int = 4096,
                fuse: bool = False) -> torch.Tensor:
    """a @ b for bfloat16 a and b, exactly rounded through float32 to bfloat16. fuse=True runs
    the accumulation and rounding through torch.compile (same arithmetic, fewer kernels)."""
    if b.shape[-1] > max_cols:
        return torch.cat([bf16_matmul(a, b[..., i:i + max_cols], backend, max_cols, fuse)
                          for i in range(0, b.shape[-1], max_cols)], dim=-1)
    k = a.shape[-1]
    # Bucket width so that K * (2**(8 + width))**2 < 2**62: one bucket pair's dot product fits.
    width = max(1, (62 - math.ceil(math.log2(k + 1))) // 2 - 8)
    ab = buckets(*decode_bf16(a), width)
    bb = buckets(*decode_bf16(b), width)
    out_shape = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2]) + (a.shape[-2], b.shape[-1])
    if not ab or not bb:
        return torch.zeros(out_shape, dtype=BF16, device=a.device)
    imm = matmul_int64 if backend == "int64" else matmul_limbs
    lowest = ab[0][0] + bb[0][0]
    span = ab[-1][0] + bb[-1][0] - lowest
    base = lowest - WORD  # words[0] stays 0, which _round_core relies on
    # Shifts reach span + WORD; a term spans 3 words from there, plus one word for carries.
    n_words = (span + WORD) // WORD + 4
    ps, shifts = [], []
    for ea, ia in ab:
        for eb, ib in bb:
            ps.append(imm(ia, ib).expand(out_shape))
            shifts.append(ea + eb - base)
    finish = _finish
    if fuse:
        if not _compiled:
            # Each shape and set of shifts is its own compiled graph; past the default limit
            # (8) torch.compile silently falls back to running it uncompiled.
            for name in ("recompile_limit", "cache_size_limit"):
                if hasattr(torch._dynamo.config, name):
                    setattr(torch._dynamo.config, name, 256)
        finish = _compiled.setdefault("finish", torch.compile(_finish, dynamic=False))
    out, bad = finish(ps, tuple(shifts), base, n_words)
    if bool(bad.any()):
        raise OverflowError("result outside float32's normal range (not handled here)")
    return out.view(BF16)


def bf16_linear(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None, backend: str = "int64",
                fuse: bool = False) -> torch.Tensor:
    """x @ w.T + bias, rounded once (through float32) to bfloat16. The bias joins the sum as
    one more product: x gets a column of ones and w a column holding the bias."""
    if bias is not None:
        x = torch.cat([x, torch.ones(*x.shape[:-1], 1, dtype=BF16, device=x.device)], -1)
        w = torch.cat([w, bias.unsqueeze(-1)], -1)
    return bf16_matmul(x, w.transpose(-2, -1), backend, fuse=fuse)


# ---------------------------------------------------------------------------------------------
# 4. A pure-Python reference (exact fractions), for spot checks
# ---------------------------------------------------------------------------------------------
def round_fraction_bf16(q: Fraction) -> int:
    """Exact q rounded to float32 then to bfloat16, to nearest with ties to even. Returns the
    bfloat16 bits. Normal float32 range only."""
    if q == 0:
        return 0
    sign, q = (1, -q) if q < 0 else (0, q)
    e = q.numerator.bit_length() - q.denominator.bit_length()
    while q >= Fraction(2) ** (e + 1):
        e += 1
    while q < Fraction(2) ** e:
        e -= 1
    scaled = q / Fraction(2) ** (e - 23)  # in [2**23, 2**24)
    m, rem = divmod(scaled.numerator, scaled.denominator)
    twice = 2 * rem
    if twice > scaled.denominator or (twice == scaled.denominator and m % 2 == 1):
        m += 1
    f32 = struct.unpack("<I", struct.pack("<f", m * 2.0 ** (e - 23)))[0] | (sign << 31)
    return ((f32 + 0x7FFF + ((f32 >> 16) & 1)) >> 16) & 0xFFFF


def spot_check(a, b, out, n=16, bias=None):
    import random
    rng = random.Random(SEED)
    a2, b2 = a.reshape(-1, *a.shape[-2:]).float().cpu(), b.reshape(-1, *b.shape[-2:]).float().cpu()
    o2 = out.reshape(-1, *out.shape[-2:]).cpu().view(torch.int16)
    for _ in range(n):
        z, r, c = rng.randrange(o2.shape[0]), rng.randrange(o2.shape[1]), rng.randrange(o2.shape[2])
        za, zb = z % a2.shape[0], z % b2.shape[0]
        q = sum(Fraction(x) * Fraction(y) for x, y in zip(a2[za, r].tolist(), b2[zb, :, c].tolist(), strict=True))
        if bias is not None:
            q += Fraction(float(bias[c]))
        if int(o2[z, r, c]) & 0xFFFF != round_fraction_bf16(q):
            return False
    return True


# ---------------------------------------------------------------------------------------------
# 5. Comparison at the model's shapes
# ---------------------------------------------------------------------------------------------
def model_cases(rows: int, seed: int = SEED):
    """(name, a, b, bias) in bfloat16, as the model runs them under bfloat16 autocast. Linear
    layers are given as x and w.T; `bias` is added once before rounding."""
    g = torch.Generator().manual_seed(seed)
    d, heads, hidden, vocab, ctx = 384, 6, 1536, 32000, 512
    seqs = max(1, rows // ctx)

    # float64 on purpose: float32 torch.randn on the CPU gives different values on x86 and
    # ARM (seen on Colab vs an Apple M5); the float64 path matched on both.
    def rnd(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g, dtype=torch.float64) * scale).to(BF16)

    att = torch.softmax(torch.randn(seqs * heads, ctx, ctx, generator=g, dtype=torch.float64), -1).to(BF16)
    cases = []
    for name, k, n in (("attn.c_attn", d, 3 * d), ("attn.c_proj", d, d), ("mlp.c_fc", d, hidden), ("mlp.c_proj", hidden, d)):
        cases.append((name, rnd(rows, k), rnd(n, k, scale=0.02).T, rnd(n, scale=0.02)))
    cases.append(("lm_head", rnd(rows, d), rnd(vocab, d, scale=0.02).T, None))
    cases.append(("attn q @ k^T", rnd(seqs * heads, ctx, d // heads), rnd(seqs * heads, d // heads, ctx), None))
    cases.append(("attn att @ v", att, rnd(seqs * heads, ctx, d // heads), None))
    gy = rnd(rows, 3 * d, scale=0.01)  # an incoming gradient for c_attn's output
    cases.append(("c_attn grad_x", gy, cases[0][2].T.contiguous(), None))
    cases.append(("c_attn grad_w", gy.T.contiguous(), cases[0][1], None))
    return cases


def reference(exact_ops, a, b, bias):
    """yashasl's float64 + certified rounding version, on the CPU."""
    with torch.no_grad():
        if bias is None:
            return exact_ops.exact_matmul(a, b, BF16)
        return exact_ops._ExactLinearFn.apply(a, b.T.contiguous(), bias)


def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.int16).numpy().tobytes()).hexdigest()


def timed(fn, device, repeat, warm=False):
    def sync():
        if device == "mps":
            torch.mps.synchronize()
        elif device.startswith("cuda"):
            torch.cuda.synchronize()

    if device != "cpu" or warm:  # warm-up run; for torch.compile it also compiles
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
    ap.add_argument("--rows", type=int, default=1024)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--exact-ops", help="path to yashasl's exact_ops.py, to compare with its output")
    ap.add_argument("--compile", action="store_true", help="also run the torch.compile versions")
    ap.add_argument("--methods", help="comma-separated: int64, limbs, tc-int8, tc-fp16 (default: what the device supports)")
    ap.add_argument("--ref-gpu", action="store_true", help="also time exact_ops.py on each GPU and check its bytes")
    args = ap.parse_args()
    import tc_matmul as tc
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    devices = args.devices.split(",")
    ref_mod = None
    if args.exact_ops:
        spec = importlib.util.spec_from_file_location("exact_ops", args.exact_ops)
        ref_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref_mod)

    print(f"torch {torch.__version__}; devices {devices}; rows {args.rows}")
    if "cuda" in devices:
        print(f"GPU {torch.cuda.get_device_name()}; CUDA {torch.version.cuda}")
    print("'same' means equal bfloat16 output bytes. Reference: exact_ops.py on the CPU (float64).\n")
    print(f"{'matmul':14} {'device':6} {'method':9} {'same as ref':11} {'ms':>9}  output sha256")
    ok, float_hashes = True, {}
    for name, a, b, bias in model_cases(args.rows):
        line = f"{name:14} inputs {digest(a)[:12]} {digest(b)[:12]}"
        ref = None
        if ref_mod is not None:
            ref, ms = timed(lambda a=a, b=b, bias=bias: reference(ref_mod, a, b, bias), "cpu", 1)
            line += f"; exact_ops.py on cpu {ms:.0f} ms, {digest(ref)[:16]}"
        print(line)
        for dev in devices:
            ad, bd = a.to(dev), b.to(dev)
            bdias = bias.to(dev) if bias is not None else None
            if args.methods:
                backends = args.methods.split(",")
            elif dev.startswith("cuda"):
                backends = ["limbs", "tc-int8", "tc-fp16"]  # CUDA has no int64 matmul
            else:
                backends = ["int64", "limbs", "tc-int8"]
            if args.compile:
                backends += [f"{b}+c" for b in backends]
            for backend in backends:
                be, fz = backend.removesuffix("+c"), backend.endswith("+c")
                if be.startswith("tc-") and bias is None:
                    fn = lambda ad=ad, bd=bd, be=be, fz=fz: tc.tc_matmul(ad, bd, be[3:], fz)  # noqa: E731
                elif be.startswith("tc-"):
                    fn = lambda ad=ad, bd=bd, bb=bdias, be=be, fz=fz: tc.tc_linear(ad, bd.T, bb, be[3:], fz)  # noqa: E731
                elif bias is None:
                    fn = lambda ad=ad, bd=bd, be=be, fz=fz: bf16_matmul(ad, bd, be, fuse=fz)  # noqa: E731
                else:
                    fn = lambda ad=ad, bd=bd, bb=bdias, be=be, fz=fz: bf16_linear(ad, bd.T, bb, be, fz)  # noqa: E731
                out, ms = timed(fn, dev, args.repeat, warm=fz)
                if ref is not None:
                    same = torch.equal(out.cpu().view(torch.int16), ref.view(torch.int16))
                    ok &= same
                    tag = "yes" if same else "NO"
                else:
                    tag = "-"
                print(f"{'':14} {dev:6} {backend:9} {tag:11} {ms:9.1f}  {digest(out)[:16]}")
                if dev == devices[0] and backend == backends[0]:
                    spot = spot_check(a, b, out, bias=bias)
                    ok &= spot
                    print(f"{'':14} python fractions spot check: {'ok' if spot else 'FAILED'}")
            if ref_mod is not None and args.ref_gpu and dev != "cpu":
                try:
                    rg, ms = timed(lambda ad=ad, bd=bd, bb=bdias: reference(ref_mod, ad, bd, bb), dev, args.repeat)
                    same = torch.equal(rg.cpu().view(torch.int16), ref.view(torch.int16))
                    ok &= same
                    print(f"{'':14} {dev:6} {'exact_ops':9} {'yes' if same else 'NO':11} {ms:9.1f}  {digest(rg)[:16]}")
                except (RuntimeError, TypeError) as err:
                    print(f"{'':14} {dev:6} {'exact_ops':9} {'-':11} {'-':>9}  can't run here: {str(err).splitlines()[0][:50]}")
            # The ordinary bfloat16 matmul, for contrast and speed.
            plain = (lambda ad=ad, bd=bd: ad @ bd) if bias is None else (lambda ad=ad, bd=bd, bb=bdias: ad @ bd + bb)
            out, ms = timed(plain, dev, args.repeat)
            float_hashes.setdefault(name, set()).add(digest(out))
            tag = ("yes" if torch.equal(out.cpu().view(torch.int16), ref.view(torch.int16)) else "no") if ref is not None else "-"
            print(f"{'':14} {dev:6} {'plain':9} {tag:11} {ms:9.1f}  {digest(out)[:16]}")
    print()
    print("exact method: every output equals exact_ops.py's" if ok and ref_mod else
          "exact method: all spot checks ok" if ok else "exact method: MISMATCH")
    diff = [n for n, h in float_hashes.items() if len(h) > 1]
    print(f"plain bfloat16 matmul: outputs differ between devices for {len(diff)} of {len(float_hashes)}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
