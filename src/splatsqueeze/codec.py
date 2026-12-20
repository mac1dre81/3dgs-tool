"""Chunked quantization codec for PlayCanvas compressed PLY.

Layout (see docs/PRODUCT_SPEC.md for references):
  chunk:  18 float32 bounds for each 256-splat chunk
  vertex: 4 uint32 words [packed_position, packed_rotation, packed_scale, packed_color]
  sh:     one uchar per higher-order SH coefficient (channel-grouped R, G, B)
"""

from __future__ import annotations

import numpy as np

from .constants import (
    CHUNK_SHIFT,
    CHUNK_SIZE,
    Q10,
    Q11,
    Q8,
    SQRT1_2,
    SQRT2,
)
from .errors import SplatSqueezeError

# For a quaternion with largest component at index i, the other components
# keep their original order.
_QUAT_ORDER = np.array(
    [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]], dtype=np.intp
)


def _morton_table() -> np.ndarray:
    """Map a 10-bit integer to its 30-bit Morton-spread value."""
    table = np.zeros(1024, dtype=np.uint32)
    for value in range(1024):
        spread = 0
        for bit in range(10):
            if (value >> bit) & 1:
                spread |= 1 << (3 * bit)
        table[value] = spread
    return table


_MORTON_TABLE = _morton_table()


def _morton_codes_np(pos: np.ndarray) -> np.ndarray:
    mn = pos.min(axis=0)
    mx = pos.max(axis=0)
    rng = np.maximum(mx - mn, np.float32(1e-12))
    q = np.floor(
        np.clip((pos - mn) / rng, np.float32(0.0), np.float32(1.0)) * np.float32(Q10)
        + np.float32(0.5)
    ).astype(np.int64)
    table = _MORTON_TABLE
    return table[q[:, 0]] | (table[q[:, 1]] << np.uint32(1)) | (table[q[:, 2]] << np.uint32(2))


def normalize_quats_np(quats: np.ndarray) -> np.ndarray:
    """Normalize (w, x, y, z) quaternions. A zero quaternion becomes identity."""
    q = np.array(quats, dtype=np.float32, copy=True)
    norm = np.sqrt(np.sum(q * q, axis=1))
    zero = norm <= np.float32(1e-12)
    norm[zero] = np.float32(1.0)
    q /= norm[:, None]
    if zero.any():
        q[zero] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return q


def _chunk_bounds_np(pos: np.ndarray, scales: np.ndarray, colors: np.ndarray):
    starts = np.arange(0, pos.shape[0], CHUNK_SIZE, dtype=np.int64)
    pmin = np.minimum.reduceat(pos, starts, axis=0)
    pmax = np.maximum.reduceat(pos, starts, axis=0)
    smin = np.minimum.reduceat(scales, starts, axis=0)
    smax = np.maximum.reduceat(scales, starts, axis=0)
    cmin = np.minimum.reduceat(colors, starts, axis=0)
    cmax = np.maximum.reduceat(colors, starts, axis=0)
    return pmin, pmax, smin, smax, cmin, cmax


def _quantize_np(values: np.ndarray, mins: np.ndarray, maxs: np.ndarray, maxq: float, cid: np.ndarray) -> np.ndarray:
    ranges = np.maximum(maxs - mins, np.float32(1e-10))
    t = (values - mins[cid]) / ranges[cid]
    t = np.clip(t, np.float32(0.0), np.float32(1.0))
    q = np.floor(t * np.float32(maxq) + np.float32(0.5))
    q = np.clip(q, np.float32(0.0), np.float32(maxq))
    return q.astype(np.uint32)


def pack_quats_np(quats: np.ndarray) -> np.ndarray:
    """Pack normalized (w, x, y, z) quaternions with smallest-three 2+10+10+10 bits."""
    q = normalize_quats_np(quats)
    n = q.shape[0]
    absq = np.abs(q)
    idx = np.argmax(absq, axis=1).astype(np.int64)
    rows = np.arange(n)
    sign = np.where(q[rows, idx] < 0.0, np.float32(-1.0), np.float32(1.0))
    q = q * sign[:, None]
    small = np.take_along_axis(q, _QUAT_ORDER[idx], axis=1)
    v = np.floor((small * np.float32(SQRT1_2) + np.float32(0.5)) * np.float32(Q10) + np.float32(0.5))
    v = np.clip(v, np.float32(0.0), np.float32(Q10)).astype(np.uint32)
    return (
        (idx.astype(np.uint32) << np.uint32(30))
        | (v[:, 0] << np.uint32(20))
        | (v[:, 1] << np.uint32(10))
        | v[:, 2]
    )


def encode_numpy(
    pos: np.ndarray,
    scales: np.ndarray,
    alphas: np.ndarray,
    colors: np.ndarray,
    quats: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort splats by Morton code and pack them. Returns (perm, chunk_bounds, packed)."""
    pos = np.ascontiguousarray(pos, dtype=np.float32)
    scales = np.ascontiguousarray(scales, dtype=np.float32)
    alphas = np.ascontiguousarray(alphas, dtype=np.float32).reshape(-1)
    colors = np.ascontiguousarray(colors, dtype=np.float32)
    quats = np.ascontiguousarray(quats, dtype=np.float32)
    n = pos.shape[0]

    codes = _morton_codes_np(pos)
    perm = np.argsort(codes, kind="stable").astype(np.int64)

    pos = pos[perm]
    scales = scales[perm]
    alphas = alphas[perm]
    colors = colors[perm]
    quats = quats[perm]

    pmin, pmax, smin, smax, cmin, cmax = _chunk_bounds_np(pos, scales, colors)
    bounds = np.ascontiguousarray(
        np.concatenate([pmin, pmax, smin, smax, cmin, cmax], axis=1), dtype=np.float32
    )
    cid = np.arange(n, dtype=np.int64) >> CHUNK_SHIFT

    packed = np.empty((n, 4), dtype=np.uint32)
    qx = _quantize_np(pos[:, 0], pmin[:, 0], pmax[:, 0], Q11, cid)
    qy = _quantize_np(pos[:, 1], pmin[:, 1], pmax[:, 1], Q10, cid)
    qz = _quantize_np(pos[:, 2], pmin[:, 2], pmax[:, 2], Q11, cid)
    packed[:, 0] = (qx << np.uint32(21)) | (qy << np.uint32(11)) | qz

    packed[:, 1] = pack_quats_np(quats)

    sx = _quantize_np(scales[:, 0], smin[:, 0], smax[:, 0], Q11, cid)
    sy = _quantize_np(scales[:, 1], smin[:, 1], smax[:, 1], Q10, cid)
    sz = _quantize_np(scales[:, 2], smin[:, 2], smax[:, 2], Q11, cid)
    packed[:, 2] = (sx << np.uint32(21)) | (sy << np.uint32(11)) | sz

    cr = _quantize_np(colors[:, 0], cmin[:, 0], cmax[:, 0], Q8, cid)
    cg = _quantize_np(colors[:, 1], cmin[:, 1], cmax[:, 1], Q8, cid)
    cb = _quantize_np(colors[:, 2], cmin[:, 2], cmax[:, 2], Q8, cid)
    co = np.clip(np.floor(np.clip(alphas, 0.0, 1.0) * np.float32(Q8) + np.float32(0.5)), 0.0, Q8).astype(np.uint32)
    packed[:, 3] = (cr << np.uint32(24)) | (cg << np.uint32(16)) | (cb << np.uint32(8)) | co

    return perm, bounds, packed


def encode_torch(
    pos: np.ndarray,
    scales: np.ndarray,
    alphas: np.ndarray,
    colors: np.ndarray,
    quats: np.ndarray,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """GPU (or forced-CPU) version of ``encode_numpy``. Returns (perm, bounds, packed, peak_vram_mb)."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise SplatSqueezeError(
            "PyTorch is not installed. Use --device cpu, or run the Docker image which includes PyTorch and CUDA."
        ) from exc

    dev = torch.device(device)
    using_cuda = dev.type == "cuda"
    if using_cuda:
        if not torch.cuda.is_available():
            raise SplatSqueezeError("CUDA was requested, but PyTorch cannot see a CUDA device.")
        torch.cuda.reset_peak_memory_stats(dev)

    def to_tensor(a: np.ndarray) -> "torch.Tensor":
        return torch.from_numpy(np.ascontiguousarray(a)).to(device=dev, dtype=torch.float32)

    tp = to_tensor(pos)
    ts = to_tensor(scales)
    ta = to_tensor(alphas).reshape(-1)
    tc = to_tensor(colors)
    tq = to_tensor(quats)
    n = tp.shape[0]

    # Morton sort.
    mn = tp.amin(dim=0)
    mx = tp.amax(dim=0)
    rng = torch.clamp(mx - mn, min=1e-12)
    qm = torch.floor(
        torch.clamp((tp - mn) / rng, 0.0, 1.0) * 1023.0 + 0.5
    ).to(torch.long)
    table = torch.from_numpy(_MORTON_TABLE.astype(np.int64)).to(dev)
    codes = table[qm[:, 0]] | (table[qm[:, 1]] << 1) | (table[qm[:, 2]] << 2)
    perm_t = torch.argsort(codes, stable=True)

    def order(x: "torch.Tensor") -> "torch.Tensor":
        return x.index_select(0, perm_t)

    tp, ts, ta, tc, tq = order(tp), order(ts), order(ta), order(tc), order(tq)

    # Per-chunk bounds. Pad the last chunk with its own last splat.
    c = (n + CHUNK_SIZE - 1) // CHUNK_SIZE
    pad = c * CHUNK_SIZE - n

    def chunk_minmax(x: "torch.Tensor"):
        if pad:
            x = torch.cat([x, x[-1:].expand(pad, -1)], dim=0)
        v = x.view(c, CHUNK_SIZE, 3)
        return v.amin(dim=1), v.amax(dim=1)

    pmin, pmax = chunk_minmax(tp)
    smin, smax = chunk_minmax(ts)
    cmin, cmax = chunk_minmax(tc)

    bounds_t = torch.cat([pmin, pmax, smin, smax, cmin, cmax], dim=1)
    cid = torch.arange(n, device=dev, dtype=torch.long) >> CHUNK_SHIFT

    def quant(values: "torch.Tensor", mins: "torch.Tensor", maxs: "torch.Tensor", maxq: float) -> "torch.Tensor":
        ranges = torch.clamp(maxs - mins, min=1e-10)
        t = (values - mins.index_select(0, cid)) / ranges.index_select(0, cid)
        t = torch.clamp(t, 0.0, 1.0)
        q = torch.floor(t * float(maxq) + 0.5)
        return torch.clamp(q, 0.0, float(maxq)).to(torch.int64)

    packed_t = torch.empty((n, 4), dtype=torch.int64, device=dev)
    qx = quant(tp[:, 0], pmin[:, 0], pmax[:, 0], Q11)
    qy = quant(tp[:, 1], pmin[:, 1], pmax[:, 1], Q10)
    qz = quant(tp[:, 2], pmin[:, 2], pmax[:, 2], Q11)
    packed_t[:, 0] = (qx << 21) | (qy << 11) | qz

    sx = quant(ts[:, 0], smin[:, 0], smax[:, 0], Q11)
    sy = quant(ts[:, 1], smin[:, 1], smax[:, 1], Q10)
    sz = quant(ts[:, 2], smin[:, 2], smax[:, 2], Q11)
    packed_t[:, 2] = (sx << 21) | (sy << 11) | sz

    cr = quant(tc[:, 0], cmin[:, 0], cmax[:, 0], Q8)
    cg = quant(tc[:, 1], cmin[:, 1], cmax[:, 1], Q8)
    cb = quant(tc[:, 2], cmin[:, 2], cmax[:, 2], Q8)
    co = torch.floor(torch.clamp(ta, 0.0, 1.0) * float(Q8) + 0.5).clamp_(0.0, Q8).to(torch.int64)
    packed_t[:, 3] = (cr << 24) | (cg << 16) | (cb << 8) | co

    # Quaternions: smallest-three packing.
    norm = torch.sqrt((tq * tq).sum(dim=1))
    zero = norm <= 1e-12
    safe = torch.where(zero, torch.ones_like(norm), norm)
    tq = tq / safe[:, None]
    identity = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev, dtype=torch.float32)
    tq = torch.where(zero[:, None], identity, tq)
    idx = torch.argmax(tq.abs(), dim=1)
    rows = torch.arange(n, device=dev)
    sign = torch.where(tq[rows, idx] < 0.0, -1.0, 1.0)
    tq = tq * sign[:, None]
    order_table = torch.tensor(
        [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]], device=dev, dtype=torch.long
    )
    small = torch.gather(tq, 1, order_table[idx])
    v = torch.floor((small * SQRT1_2 + 0.5) * float(Q10) + 0.5).clamp_(0.0, float(Q10)).to(torch.int64)
    packed_t[:, 1] = (idx.to(torch.int64) << 30) | (v[:, 0] << 20) | (v[:, 1] << 10) | v[:, 2]

    peak_mb = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0) if using_cuda else 0.0
    result_perm = perm_t.detach().to("cpu").numpy().astype(np.int64)
    result_bounds = bounds_t.detach().to("cpu").numpy().astype(np.float32)
    result_packed = packed_t.detach().to("cpu").numpy().astype(np.uint32)
    return result_perm, result_bounds, result_packed, peak_mb


def decode_compressed(
    chunk_bounds: np.ndarray,
    packed: np.ndarray,
    sh_bytes: np.ndarray | None,
    sh_degree: int,
) -> dict[str, np.ndarray | None]:
    """Decode a compressed PLY back to 3DGS attributes using the PlayCanvas engine rules."""
    cb = np.asarray(chunk_bounds, dtype=np.float32)
    pk = np.asarray(packed, dtype=np.uint32)
    n = pk.shape[0]
    if n == 0:
        raise SplatSqueezeError("Compressed PLY has no splats.")
    cid = np.arange(n, dtype=np.int64) >> CHUNK_SHIFT

    def frac(word: np.ndarray, shift: int, mask: int, maxq: float) -> np.ndarray:
        q = ((word >> np.uint32(shift)) & np.uint32(mask)).astype(np.float32)
        return q / np.float32(maxq)

    # Positions: x 11 bits, y 10 bits, z 11 bits.
    p = pk[:, 0]
    tx = frac(p, 21, 0x7FF, Q11)
    ty = frac(p, 11, 0x3FF, Q10)
    tz = frac(p, 0, 0x7FF, Q11)
    t = np.stack([tx, ty, tz], axis=1)
    xyz = cb[cid, 0:3] + t * (cb[cid, 3:6] - cb[cid, 0:3])

    # Log scales: same 11-10-11 bit split.
    p = pk[:, 2]
    sx = frac(p, 21, 0x7FF, Q11)
    sy = frac(p, 11, 0x3FF, Q10)
    sz = frac(p, 0, 0x7FF, Q11)
    t = np.stack([sx, sy, sz], axis=1)
    scales = cb[cid, 6:9] + t * (cb[cid, 9:12] - cb[cid, 6:9])

    # Base color and opacity.
    pc = pk[:, 3]
    t = np.stack(
        [
            frac(pc, 24, 0xFF, Q8),
            frac(pc, 16, 0xFF, Q8),
            frac(pc, 8, 0xFF, Q8),
        ],
        axis=1,
    )
    colors = cb[cid, 12:15] + t * (cb[cid, 15:18] - cb[cid, 12:15])
    alpha = (pc & np.uint32(0xFF)).astype(np.float32) / np.float32(Q8)

    # Rotations.
    r = pk[:, 1]
    idx = ((r >> np.uint32(30)) & np.uint32(0x3)).astype(np.int64)
    a = ((r >> np.uint32(20)) & np.uint32(0x3FF)).astype(np.float32) / np.float32(Q10) - np.float32(0.5)
    b = ((r >> np.uint32(10)) & np.uint32(0x3FF)).astype(np.float32) / np.float32(Q10) - np.float32(0.5)
    c = (r & np.uint32(0x3FF)).astype(np.float32) / np.float32(Q10) - np.float32(0.5)
    small = np.stack([a, b, c], axis=1) * np.float32(SQRT2)
    largest = np.sqrt(np.maximum(np.float32(0.0), np.float32(1.0) - np.sum(small * small, axis=1)))
    quats = np.zeros((n, 4), dtype=np.float32)
    rows = np.arange(n)
    quats[rows, idx] = largest.astype(np.float32)
    quats[rows[:, None], _QUAT_ORDER[idx]] = small

    sh = None
    if sh_degree > 0 and sh_bytes is not None:
        # PlayCanvas engine rule: byte v -> v * 8 / 255 - 4.
        sh = sh_bytes.astype(np.float32) * np.float32(8.0 / 255.0) - np.float32(4.0)

    return {
        "xyz": xyz.astype(np.float32, copy=False),
        "scales": scales.astype(np.float32, copy=False),
        "quats": quats,
        "opacity": alpha,
        "colors": colors.astype(np.float32, copy=False),
        "sh_rest": sh,
    }
