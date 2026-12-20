#!/usr/bin/env python3
"""Generate a deterministic synthetic 3DGS sample scene: samples/showroom.ply.

The scene is synthetic (not a real capture). It has floor, walls, six colored
blobs, dust, and faint splats that the presets prune differently. SH degree is 3.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "samples" / "showroom.ply"


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def _logit(alpha: np.ndarray) -> np.ndarray:
    alpha = np.clip(alpha, 1e-4, 1.0 - 1e-4)
    return np.log(alpha / (1.0 - alpha)).astype(np.float32)


def _quats(n: int, rng: np.random.Generator, tilt: float = 0.3) -> np.ndarray:
    q = rng.normal(0.0, tilt, (n, 4)).astype(np.float32)
    q[:, 0] += 1.0
    return _normalize(q).astype(np.float32)


def build_scene(seed: int = 20261219) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    chunks: list[dict[str, np.ndarray]] = []

    def add(
        xyz: np.ndarray,
        log_scales: np.ndarray,
        rgb: np.ndarray,
        alpha: np.ndarray,
        quats: np.ndarray,
    ) -> None:
        chunks.append(
            {
                "xyz": np.asarray(xyz, dtype=np.float32),
                "scales": np.asarray(log_scales, dtype=np.float32),
                "rgb": np.clip(np.asarray(rgb, dtype=np.float32), 0.06, 0.94),
                "alpha": np.asarray(alpha, dtype=np.float32),
                "quats": np.asarray(quats, dtype=np.float32),
            }
        )

    # Floor: flattened checker tiles.
    n = 3600
    x = rng.uniform(-2.5, 2.5, n)
    z = rng.uniform(-2.5, 2.5, n)
    y = -1.2 + rng.normal(0.0, 0.006, n)
    checker = ((np.floor((x + 2.5) / 0.55) + np.floor((z + 2.5) / 0.55)) % 2).astype(np.float32)
    shade = 0.44 + 0.16 * checker[:, None]
    rgb = shade * np.array([1.06, 1.0, 0.91], dtype=np.float32) + rng.normal(0, 0.02, (n, 3))
    scales = np.column_stack(
        [
            rng.normal(-2.15, 0.12, n),
            rng.normal(-4.7, 0.15, n),
            rng.normal(-2.15, 0.12, n),
        ]
    )
    add(np.column_stack([x, y, z]), scales, rgb, rng.uniform(0.78, 0.97, n), _quats(n, rng, 0.08))

    # Back wall at z = -2.5.
    n = 2800
    x = rng.uniform(-2.5, 2.5, n)
    y = rng.uniform(-1.15, 2.2, n)
    z = -2.5 + rng.normal(0.0, 0.006, n)
    t = ((y + 1.2) / 3.4)[:, None]
    rgb = (1 - t) * np.array([0.26, 0.34, 0.46], dtype=np.float32) + t * np.array(
        [0.68, 0.62, 0.54], dtype=np.float32
    )
    rgb = rgb + rng.normal(0, 0.018, (n, 3))
    scales = np.column_stack(
        [
            rng.normal(-2.05, 0.12, n),
            rng.normal(-2.05, 0.12, n),
            rng.normal(-4.7, 0.15, n),
        ]
    )
    add(np.column_stack([x, y, z]), scales, rgb, rng.uniform(0.78, 0.96, n), _quats(n, rng, 0.08))

    # Side wall at x = 2.5.
    n = 1400
    x = 2.5 + rng.normal(0.0, 0.006, n)
    y = rng.uniform(-1.15, 2.2, n)
    z = rng.uniform(-2.45, 2.2, n)
    t = ((y + 1.2) / 3.4)[:, None]
    rgb = (1 - t) * np.array([0.46, 0.34, 0.28], dtype=np.float32) + t * np.array(
        [0.78, 0.68, 0.5], dtype=np.float32
    )
    rgb = rgb + rng.normal(0, 0.018, (n, 3))
    scales = np.column_stack(
        [
            rng.normal(-4.7, 0.15, n),
            rng.normal(-2.05, 0.12, n),
            rng.normal(-2.05, 0.12, n),
        ]
    )
    add(np.column_stack([x, y, z]), scales, rgb, rng.uniform(0.78, 0.96, n), _quats(n, rng, 0.08))

    # Six colored blobs, sampled on a jittered sphere shell.
    blobs = [
        ((-1.2, -0.55, -0.8), 0.42, (0.72, 0.14, 0.12)),
        ((0.25, -0.62, -1.1), 0.36, (0.9, 0.66, 0.1)),
        ((1.25, -0.48, 0.1), 0.46, (0.12, 0.5, 0.22)),
        ((-0.4, -0.35, 0.9), 0.5, (0.14, 0.34, 0.82)),
        ((0.9, -0.25, 1.2), 0.4, (0.66, 0.16, 0.58)),
        ((-1.6, -0.62, 0.8), 0.38, (0.12, 0.62, 0.66)),
    ]
    for center, radius, base_rgb in blobs:
        n = 480
        direction = _normalize(rng.normal(size=(n, 3)))
        shell = direction * (radius * rng.uniform(0.82, 1.0, (n, 1))).astype(np.float32)
        anisotropy = np.array([0.72, 1.0, 0.86], dtype=np.float32) * rng.uniform(0.9, 1.1, (n, 3)).astype(np.float32)
        local = shell * anisotropy
        q = _quats(n, rng, 0.9)
        # Rotate local points by q (w, x, y, z).
        w, qx, qy, qz = q[:, 0:1], q[:, 1:2], q[:, 2:3], q[:, 3:4]
        u = local
        rotated = np.concatenate(
            [
                (1 - 2 * (qy * qy + qz * qz)) * u[:, 0:1] + 2 * (qx * qy - w * qz) * u[:, 1:2] + 2 * (qx * qz + w * qy) * u[:, 2:3],
                2 * (qx * qy + w * qz) * u[:, 0:1] + (1 - 2 * (qx * qx + qz * qz)) * u[:, 1:2] + 2 * (qy * qz - w * qx) * u[:, 2:3],
                2 * (qx * qz - w * qy) * u[:, 0:1] + 2 * (qy * qz + w * qx) * u[:, 1:2] + (1 - 2 * (qx * qx + qy * qy)) * u[:, 2:3],
            ],
            axis=1,
        )
        xyz = rotated + np.asarray(center, dtype=np.float32)
        rgb = np.asarray(base_rgb, dtype=np.float32) * rng.uniform(0.75, 1.15, (n, 1)).astype(np.float32)
        rgb = rgb + rng.normal(0, 0.03, (n, 3))
        scales = np.log(radius * rng.uniform(0.09, 0.15, (n, 3))).astype(np.float32)
        add(xyz, scales, rgb, rng.uniform(0.68, 0.95, n), q)

    # Floating dust and small accents.
    n = 700
    xyz = np.column_stack(
        [rng.uniform(-2.3, 2.3, n), rng.uniform(-0.9, 2.0, n), rng.uniform(-2.3, 2.0, n)]
    )
    rgb = rng.uniform(0.2, 0.85, (n, 3))
    scales = rng.normal(-3.5, 0.25, (n, 3))
    add(xyz, scales, rgb, rng.uniform(0.35, 0.75, n), _quats(n, rng, 1.5))

    # Faint splats around the pruning thresholds (remove at 0.001 / 0.005 / 0.01).
    n = 900
    xyz = np.column_stack(
        [rng.uniform(-2.4, 2.4, n), rng.uniform(-1.1, 2.1, n), rng.uniform(-2.4, 2.1, n)]
    )
    rgb = rng.uniform(0.15, 0.75, (n, 3))
    scales = rng.normal(-2.8, 0.25, (n, 3))
    alpha = np.concatenate(
        [
            rng.uniform(0.0005, 0.006, 760),
            rng.uniform(0.006, 0.014, 140),
        ]
    )
    add(xyz, scales, rgb, alpha, _quats(n, rng, 1.2))

    xyz = np.concatenate([c["xyz"] for c in chunks], axis=0).astype(np.float32)
    scales = np.concatenate([c["scales"] for c in chunks], axis=0).astype(np.float32)
    rgb = np.concatenate([c["rgb"] for c in chunks], axis=0).astype(np.float32)
    alpha = np.concatenate([c["alpha"] for c in chunks], axis=0).astype(np.float32)
    quats = _normalize(np.concatenate([c["quats"] for c in chunks], axis=0)).astype(np.float32)
    n = xyz.shape[0]

    # Higher-order SH: small random coefficients plus weak view-dependent color.
    sh = rng.normal(0.0, 0.022, (n, 45)).astype(np.float32)
    direction = _normalize(rng.normal(size=(n, 3))).astype(np.float32)
    for channel in range(3):
        base = channel * 15
        sh[:, base : base + 3] += (rgb[:, channel : channel + 1] - 0.5) * 0.16 * direction
    sh = np.clip(sh, -0.75, 0.75)
    f_dc = ((rgb - 0.5) / SH_C0).astype(np.float32)
    opacity = _logit(alpha)

    return {
        "xyz": xyz,
        "nx": np.zeros((n, 3), dtype=np.float32),
        "f_dc": f_dc,
        "f_rest": sh,
        "opacity": opacity,
        "scales": scales,
        "quats": quats,
    }


def write_sample(scene: dict[str, np.ndarray], out_path: Path) -> None:
    n = scene["xyz"].shape[0]
    props = (
        ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
        + [f"f_rest_{i}" for i in range(45)]
        + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    )
    header = [
        "ply",
        "format binary_little_endian 1.0",
        "comment SplatSqueeze synthetic sample: showroom (3DGS SH degree 3; not a real capture)",
        f"element vertex {n}",
        *[f"property float {name}" for name in props],
        "end_header",
    ]
    data = np.empty((n, len(props)), dtype="<f4")
    data[:, 0:3] = scene["xyz"]
    data[:, 3:6] = scene["nx"]
    data[:, 6:9] = scene["f_dc"]
    data[:, 9:54] = scene["f_rest"]
    data[:, 54] = scene["opacity"]
    data[:, 55:58] = scene["scales"]
    data[:, 58:62] = scene["quats"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        data.tofile(f)


def main() -> None:
    scene = build_scene()
    write_sample(scene, DEFAULT_OUT)
    n = scene["xyz"].shape[0]
    print(f"Wrote {DEFAULT_OUT} ({n:,} splats, {DEFAULT_OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
