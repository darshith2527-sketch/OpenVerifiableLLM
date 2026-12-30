"""Exact bfloat16 matmul on low-precision matmul units (issue #534).

Same result as bf16_matmul.py (the exact sum of products, rounded to float32 then bfloat16),
but the integer products run as int8 or fp16 matmuls, which GPUs run on tensor cores:

  1. Each matrix is bucketed by exponent (bf16_matmul.buckets, wide buckets), so a bucket is an
     integer matrix times a power of two.
  2. Each integer is split into signed base-256 digits in [-128, 127]: x = sum(d_i * 256**i).
     Every digit fits in int8 and, exactly, in fp16.
  3. Every digit pair is a matmul with exact sums (all pairs at once, as one stacked matmul):
       int8: torch._int_mm, int8 x int8 summed in int32. |sum| <= K * 2**14 < 2**31 for
             K < 2**17, so it never overflows.
       fp16: torch.mm(..., out_dtype=float32) on CUDA: fp16 products (exact) summed in float32,
             over chunks of K short enough that every partial sum stays below 2**24, where
             float32 holds every integer exactly.
  4. Digit pairs with the same weight 256**(i+j) are added in int32, then everything goes
     through bf16_matmul's multi-word accumulator and integer rounding.

On a CPU or Apple GPU the same digit matmuls run as int32 or float32 matmuls (same values,
same exact sums), so the result can be checked anywhere; the tensor cores need CUDA.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bf16_matmul as bm  # noqa: E402

BUCKET_WIDTH = 40  # wide buckets: model-sized data is one bucket, digits stay few
EXACT_F32 = 1 << 24


def digits(x: torch.Tensor) -> list[torch.Tensor]:
    """x == sum(d[i] * 256**i), each d[i] an int8 tensor with values in [-128, 127]."""
    out = []
    while True:
        d = ((x + 128) & 255) - 128
        out.append(d.to(torch.int8))
        x = (x - d) >> 8  # exact: x - d is a multiple of 256
        if not bool((x != 0).any()):
            return out


def _pad(t: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    return torch.nn.functional.pad(t, (0, cols - t.shape[1], 0, rows - t.shape[0]))


DIGIT_MAX = 128  # |digit| <= 128, so |digit product| <= 2**14


def int8_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a @ b for 2-D int8 a and b, exactly, as int32 (|sum| <= K * 2**14 < 2**31)."""
    if a.shape[1] * DIGIT_MAX**2 >= 1 << 31:
        raise OverflowError("K too large for int32 sums")
    if a.device.type == "cuda":
        # _int_mm on CUDA needs rows > 16 and K, N multiples of 8; zero padding adds nothing.
        m, k, n = a.shape[0], a.shape[1], b.shape[1]
        m2, k2, n2 = max(m, 32), -(-k // 8) * 8, -(-n // 8) * 8
        return torch._int_mm(_pad(a, m2, k2), _pad(b, k2, n2))[:m, :n]
    if a.device.type == "cpu":
        return torch._int_mm(a, b)
    return a.to(torch.int32) @ b.to(torch.int32)


def fp16_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a @ b for 2-D int8-valued a and b, exactly, as int32, using fp16 matmuls with float32
    sums on CUDA (float32 matmuls elsewhere). Each chunk of K adds at most 2**24 / 2**14
    products, so every partial sum is an integer below 2**24, exact in float32."""
    if a.shape[1] * DIGIT_MAX**2 >= 1 << 31:
        raise OverflowError("K too large for int32 sums")
    chunk = EXACT_F32 // DIGIT_MAX**2
    total = None
    for k0 in range(0, a.shape[1], chunk):
        ac, bc = a[:, k0:k0 + chunk], b[k0:k0 + chunk]
        if a.device.type == "cuda":
            part = torch.mm(ac.half(), bc.half(), out_dtype=torch.float32)
        else:
            part = ac.float() @ bc.float()
        part = part.to(torch.int32)
        total = part if total is None else total + part
    return total


def _digit_sums(da, db, mm):
    """For 2-D digit matrices: S[d] = sum over i + j == d of da[i] @ db[j], as int32.

    All digit products come from one stacked matmul: [da[0]; da[1]; ...] @ [db[0], db[1], ...]
    gives block (i, j) = da[i] @ db[j]. One large matmul uses tensor cores far better than
    dozens of small ones. A sum S[d] has at most min(len(da), len(db)) blocks, each below
    K * 2**14 in size, which stays below 2**31 (checked)."""
    la, lb = len(da), len(db)
    m, k, n = da[0].shape[0], da[0].shape[1], db[0].shape[1]
    if min(la, lb) * k * DIGIT_MAX**2 >= 1 << 31:
        raise OverflowError("digit sums would overflow int32")
    blocks = mm(torch.cat(da, 0), torch.cat(db, 1)).view(la, m, lb, n)
    sums = []
    for d in range(la + lb - 1):
        s = None
        for i in range(max(0, d - lb + 1), min(la, d + 1)):
            t = blocks[i, :, d - i, :]
            s = t if s is None else s + t
        sums.append(s)
    return sums


def tc_matmul(a: torch.Tensor, b: torch.Tensor, kind: str = "int8", fuse: bool = False,
              max_cols: int = 2048) -> torch.Tensor:
    """a @ b for bfloat16 a and b, exactly rounded through float32 to bfloat16, with the
    products on int8 or fp16 matmuls. a and b are 2-D, or 3-D with the same batch size."""
    if b.shape[-1] > max_cols:
        return torch.cat([tc_matmul(a, b[..., i:i + max_cols], kind, fuse, max_cols)
                          for i in range(0, b.shape[-1], max_cols)], dim=-1)
    mm = {"int8": int8_mm, "fp16": fp16_mm}[kind]
    batched = a.dim() == 3
    a3, b3 = (a, b) if batched else (a.unsqueeze(0), b.unsqueeze(0))
    if a3.shape[0] != b3.shape[0]:
        raise ValueError("batch sizes must match")
    out_shape = (a3.shape[0], a3.shape[1], b3.shape[2])
    ab = bm.buckets(*bm.decode_bf16(a3), BUCKET_WIDTH)
    bb = bm.buckets(*bm.decode_bf16(b3), BUCKET_WIDTH)
    if not ab or not bb:
        out = torch.zeros(out_shape, dtype=bm.BF16, device=a.device)
        return out if batched else out[0]
    ps, shifts = [], []
    base = ab[0][0] + bb[0][0] - bm.WORD  # words[0] stays 0
    for ea, ia in ab:
        da = digits(ia)
        for eb, ib in bb:
            db = digits(ib)
            per_batch = [_digit_sums([d[z] for d in da], [d[z] for d in db], mm) for z in range(out_shape[0])]
            for d in range(len(da) + len(db) - 1):
                ps.append(torch.stack([s[d] for s in per_batch]).to(torch.int64))
                shifts.append(8 * d + ea + eb - base)
    n_words = max(shifts) // bm.WORD + 4
    finish = bm._finish
    if fuse:
        if not bm._compiled:
            for name in ("recompile_limit", "cache_size_limit"):
                if hasattr(torch._dynamo.config, name):
                    setattr(torch._dynamo.config, name, 256)
        finish = bm._compiled.setdefault("finish", torch.compile(bm._finish, dynamic=False))
    out, bad = finish(ps, tuple(shifts), base, n_words)
    if bool(bad.any()):
        raise OverflowError("result outside float32's normal range (not handled here)")
    out = out.view(bm.BF16)
    return out if batched else out[0]


def tc_linear(x, w, bias, kind="int8", fuse=False):
    """x @ w.T + bias, rounded once (through float32) to bfloat16; see bf16_matmul.bf16_linear."""
    if bias is not None:
        x = torch.cat([x, torch.ones(*x.shape[:-1], 1, dtype=bm.BF16, device=x.device)], -1)
        w = torch.cat([w, bias.unsqueeze(-1)], -1)
    return tc_matmul(x, w.transpose(-2, -1), kind, fuse)
