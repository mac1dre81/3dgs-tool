"""End-to-end compression pipeline: read PLY, prune, sort/quantize, write, and validate."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from .codec import decode_compressed, encode_numpy, encode_torch, normalize_quats_np
from .constants import (
    CHUNK_SIZE,
    DEFAULT_PRESET,
    PRESETS,
    SCALE_MAX,
    SCALE_MIN,
    SH_C0,
    TOOL_NAME,
    VERSION,
)
from .errors import SplatSqueezeError
from .ply_io import (
    CompressedFile,
    read_compressed_ply,
    read_gaussian_ply,
    write_compressed_ply,
)

# Generous limits that catch real codec errors (for example a bit-shift bug)
# without failing on unusual but valid scenes.
POSITION_RMSE_FRACTION_OF_SCENE_DIAGONAL = 0.01
SCALE_RMSE_LIMIT = 0.03
COLOR_RMSE_LIMIT = 0.01
OPACITY_RMSE_LIMIT = 0.005
ROTATION_MEAN_DEG_LIMIT = 2.0
SH_RMSE_LIMIT = 0.10


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x.astype(np.float32, copy=False), np.float32(-80.0), np.float32(80.0))
    return (np.float32(1.0) / (np.float32(1.0) + np.exp(-x))).astype(np.float32)


def _num(value: float, digits: int = 6) -> float:
    return float(round(float(value), digits))


def _check(name: str, ok: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "ok": bool(ok), "detail": detail}


def _resolve_device(requested: str, backend_override: str | None) -> dict[str, Any]:
    """Choose the math backend.

    requested: "auto", "cuda", or "cpu".
    backend_override: internal test hook; "numpy" or "torch".
    """
    if requested not in ("auto", "cuda", "cpu"):
        raise SplatSqueezeError(f"Unknown device '{requested}'. Use auto, cuda, or cpu.")
    if backend_override == "numpy":
        if requested == "cuda":
            raise SplatSqueezeError("--device cuda cannot be combined with the numpy backend.")
        return {"used": "cpu", "backend": "numpy", "gpu_name": None, "cuda_version": None}

    if requested == "cpu" and backend_override != "torch":
        return {"used": "cpu", "backend": "numpy", "gpu_name": None, "cuda_version": None}

    try:
        import torch
    except Exception as exc:  # pragma: no cover - depends on environment
        if requested == "cuda" or backend_override == "torch":
            raise SplatSqueezeError(
                "PyTorch is not available. Use --device cpu, or run the Docker image which includes PyTorch and CUDA. "
                f"Import error: {exc}"
            ) from exc
        return {"used": "cpu", "backend": "numpy", "gpu_name": None, "cuda_version": None}

    cuda_ok = bool(torch.cuda.is_available())
    if requested == "cuda" and not cuda_ok:
        raise SplatSqueezeError(
            "CUDA was requested, but PyTorch cannot see a CUDA device. "
            "Check the NVIDIA driver and run the container with --gpus all, or use --device cpu."
        )

    if cuda_ok:
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:  # pragma: no cover - unusual driver state
            gpu_name = "unknown CUDA device"
        return {
            "used": "cuda",
            "backend": "torch",
            "gpu_name": gpu_name,
            "cuda_version": getattr(torch.version, "cuda", None),
        }

    if backend_override == "torch":
        return {
            "used": "cpu",
            "backend": "torch",
            "gpu_name": None,
            "cuda_version": getattr(torch.version, "cuda", None),
        }
    return {"used": "cpu", "backend": "numpy", "gpu_name": None, "cuda_version": None}


def _decode(comp: CompressedFile) -> dict[str, np.ndarray | None]:
    return decode_compressed(comp.chunk_bounds, comp.packed, comp.sh_bytes, comp.sh_degree)


def structural_checks(comp: CompressedFile, decoded: dict[str, np.ndarray | None]) -> list[dict[str, Any]]:
    """Check that the compressed data decodes to valid 3DGS attributes."""
    checks: list[dict[str, Any]] = []
    n = comp.num_vertices
    checks.append(
        _check(
            "layout.element_counts",
            decoded["xyz"].shape == (n, 3) and comp.num_chunks == (n + CHUNK_SIZE - 1) // CHUNK_SIZE,
            f"{n} splats, {comp.num_chunks} chunks of up to {CHUNK_SIZE}",
        )
    )

    all_finite = True
    for key in ("xyz", "scales", "quats", "opacity", "colors"):
        all_finite = all_finite and bool(np.isfinite(decoded[key]).all())
    if decoded["sh_rest"] is not None:
        all_finite = all_finite and bool(np.isfinite(decoded["sh_rest"]).all())
    checks.append(_check("attributes.finite", all_finite, "all decoded values are finite"))

    cb = comp.chunk_bounds
    bounds_finite = bool(np.isfinite(cb).all())
    pmin, pmax = cb[:, 0:3], cb[:, 3:6]
    smin, smax = cb[:, 6:9], cb[:, 9:12]
    cmin, cmax = cb[:, 12:15], cb[:, 15:18]
    bounds_ok = (
        bounds_finite
        and bool((pmin <= pmax).all())
        and bool((smin <= smax).all())
        and bool((cmin <= cmax).all())
        and bool((smin >= SCALE_MIN - 1e-5).all())
        and bool((smax <= SCALE_MAX + 1e-5).all())
        and bool((cmin >= -1e-5).all())
        and bool((cmax <= 1.0 + 1e-5).all())
    )
    checks.append(_check("chunk.bounds", bounds_ok, "chunk bounds are finite and within format limits"))

    alpha = decoded["opacity"]
    alpha_ok = bool((alpha >= 0.0).all() and (alpha <= 1.0).all())
    checks.append(_check("attributes.opacity_range", alpha_ok, "opacity is in [0, 1]"))

    colors = decoded["colors"]
    color_ok = bool((colors >= -1e-5).all() and (colors <= 1.0 + 1e-5).all())
    checks.append(_check("attributes.color_range", color_ok, "base color is in [0, 1]"))

    scales = decoded["scales"]
    scale_ok = bool((scales >= SCALE_MIN - 1e-4).all() and (scales <= SCALE_MAX + 1e-4).all())
    checks.append(_check("attributes.scale_range", scale_ok, f"log scale is in [{SCALE_MIN}, {SCALE_MAX}]"))

    qnorm = np.sqrt(np.sum(decoded["quats"] * decoded["quats"], axis=1))
    quat_ok = bool(np.abs(qnorm - 1.0).max() <= 5e-3) if n else True
    checks.append(
        _check(
            "attributes.rotation_normalized",
            quat_ok,
            f"max |quaternion norm - 1| = {float(np.abs(qnorm - 1.0).max()):.2e}",
        )
    )
    return checks


def check_compressed_file(path: str | Path) -> dict[str, Any]:
    """Decode and validate a compressed PLY without a source file."""
    path = Path(path)
    comp = read_compressed_ply(path)
    decoded = _decode(comp)
    checks = structural_checks(comp, decoded)
    ok = all(c["ok"] for c in checks)
    return {
        "tool": TOOL_NAME,
        "version": VERSION,
        "file": {
            "path": str(path),
            "bytes": comp.file_bytes,
            "splats": comp.num_vertices,
            "chunks": comp.num_chunks,
            "sh_degree": comp.sh_degree,
            "bytes_per_splat": _num(comp.file_bytes / comp.num_vertices, 3),
            "header_bytes": comp.header_bytes,
            "chunk_bytes": comp.num_chunks * 18 * 4,
            "vertex_bytes": comp.num_vertices * 16,
            "sh_bytes": 0 if comp.sh_bytes is None else int(comp.sh_bytes.nbytes),
        },
        "ok": ok,
        "checks": checks,
    }


def attribute_errors(
    decoded: dict[str, np.ndarray | None],
    xyz_src: np.ndarray,
    scales_src: np.ndarray,
    alpha_src: np.ndarray,
    colors_src: np.ndarray,
    quats_src: np.ndarray,
    sh_src: np.ndarray | None,
) -> dict[str, Any]:
    """Round-trip error between decoded output and the filtered, sorted source."""
    pos_err = decoded["xyz"] - xyz_src
    scale_err = decoded["scales"] - scales_src
    color_err = decoded["colors"] - colors_src
    alpha_err = decoded["opacity"] - alpha_src

    qd = normalize_quats_np(decoded["quats"])
    qs = normalize_quats_np(quats_src)
    dot = np.abs(np.sum(qd * qs, axis=1))
    rot_deg = np.degrees(2.0 * np.arccos(np.clip(dot, 0.0, 1.0)))

    metrics: dict[str, Any] = {
        "position": {
            "rmse": _num(np.sqrt(np.mean(np.sum(pos_err * pos_err, axis=1)))),
            "max_abs": _num(np.abs(pos_err).max()),
        },
        "log_scale": {
            "rmse": _num(np.sqrt(np.mean(np.sum(scale_err * scale_err, axis=1)))),
            "max_abs": _num(np.abs(scale_err).max()),
        },
        "base_color": {
            "rmse": _num(np.sqrt(np.mean(np.sum(color_err * color_err, axis=1)))),
            "max_abs": _num(np.abs(color_err).max()),
        },
        "opacity": {
            "rmse": _num(np.sqrt(np.mean(alpha_err * alpha_err))),
            "max_abs": _num(np.abs(alpha_err).max()),
        },
        "rotation_deg": {
            "mean": _num(np.mean(rot_deg), 5),
            "p99": _num(np.percentile(rot_deg, 99), 5),
            "max": _num(np.max(rot_deg), 5),
        },
    }
    if sh_src is not None and decoded["sh_rest"] is not None:
        sh_err = decoded["sh_rest"] - sh_src
        metrics["sh_rest"] = {
            "rmse": _num(np.sqrt(np.mean(sh_err * sh_err))),
            "max_abs": _num(np.abs(sh_err).max()),
        }
    else:
        metrics["sh_rest"] = None
    return metrics


def error_checks(metrics: dict[str, Any], scene_diagonal: float) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    pos_limit = max(POSITION_RMSE_FRACTION_OF_SCENE_DIAGONAL * scene_diagonal, 1e-6)
    pos_rmse = metrics["position"]["rmse"]
    checks.append(
        _check(
            "error.position_rmse",
            pos_rmse <= pos_limit,
            f"{pos_rmse:.3e} <= {pos_limit:.3e} (1% of scene diagonal {scene_diagonal:.3f})",
        )
    )
    scale_rmse = metrics["log_scale"]["rmse"]
    checks.append(
        _check("error.log_scale_rmse", scale_rmse <= SCALE_RMSE_LIMIT, f"{scale_rmse:.3e} <= {SCALE_RMSE_LIMIT}")
    )
    color_rmse = metrics["base_color"]["rmse"]
    checks.append(
        _check("error.base_color_rmse", color_rmse <= COLOR_RMSE_LIMIT, f"{color_rmse:.3e} <= {COLOR_RMSE_LIMIT}")
    )
    alpha_rmse = metrics["opacity"]["rmse"]
    checks.append(
        _check("error.opacity_rmse", alpha_rmse <= OPACITY_RMSE_LIMIT, f"{alpha_rmse:.3e} <= {OPACITY_RMSE_LIMIT}")
    )
    rot_mean = metrics["rotation_deg"]["mean"]
    checks.append(
        _check(
            "error.rotation_mean_deg",
            rot_mean <= ROTATION_MEAN_DEG_LIMIT,
            f"{rot_mean:.4f} <= {ROTATION_MEAN_DEG_LIMIT} degrees",
        )
    )
    if metrics.get("sh_rest") is not None:
        sh_rmse = metrics["sh_rest"]["rmse"]
        checks.append(
            _check("error.sh_rest_rmse", sh_rmse <= SH_RMSE_LIMIT, f"{sh_rmse:.4e} <= {SH_RMSE_LIMIT}")
        )
    return checks


def compress_file(
    input_path: str | Path,
    output_path: str | Path,
    preset: str = DEFAULT_PRESET,
    opacity_threshold: float | None = None,
    sh_degree: int | None = None,
    device: str = "auto",
    overwrite: bool = False,
    backend_override: str | None = None,
) -> dict[str, Any]:
    """Compress one 3DGS PLY file and return a report dictionary."""
    total_start = time.perf_counter()
    input_path = Path(input_path)
    output_path = Path(output_path)

    if preset not in PRESETS:
        raise SplatSqueezeError(f"Unknown preset '{preset}'. Choose from: {', '.join(sorted(PRESETS))}.")
    if sh_degree is not None and not (0 <= int(sh_degree) <= 3):
        raise SplatSqueezeError("--sh-degree must be 0, 1, 2, or 3.")
    if opacity_threshold is not None and not (0.0 <= float(opacity_threshold) <= 1.0):
        raise SplatSqueezeError("--opacity-threshold must be between 0 and 1.")
    if not input_path.exists():
        raise SplatSqueezeError(f"Input file does not exist: {input_path}")
    if output_path.exists() and output_path.resolve() == input_path.resolve():
        raise SplatSqueezeError("Output path must be different from the input path.")
    if output_path.exists() and not overwrite:
        raise SplatSqueezeError(f"Output file already exists: {output_path} (use --overwrite to replace it).")

    preset_cfg = PRESETS[preset]
    requested_sh_degree = int(preset_cfg["sh_degree"] if sh_degree is None else sh_degree)
    threshold = float(preset_cfg["opacity_threshold"] if opacity_threshold is None else opacity_threshold)
    custom = opacity_threshold is not None or sh_degree is not None
    preset_label = f"{preset} (custom)" if custom else preset

    # ---- Read ---------------------------------------------------------------
    t0 = time.perf_counter()
    cloud = read_gaussian_ply(input_path, sh_degree_limit=requested_sh_degree)
    input_bytes = input_path.stat().st_size
    source_count = cloud.source_count
    source_sh_degree = cloud.source_sh_degree
    out_sh_degree = cloud.kept_sh_degree
    t_read = time.perf_counter() - t0

    # ---- Filter (non-finite values and low opacity) -------------------------
    t0 = time.perf_counter()
    finite = (
        np.isfinite(cloud.xyz).all(axis=1)
        & np.isfinite(cloud.scales).all(axis=1)
        & np.isfinite(cloud.quats).all(axis=1)
        & np.isfinite(cloud.opacity)
        & np.isfinite(cloud.sh0).all(axis=1)
    )
    if cloud.sh_rest is not None:
        finite &= np.isfinite(cloud.sh_rest).all(axis=1)
    nonfinite_removed = int(source_count - int(finite.sum()))

    alpha_all = _sigmoid(cloud.opacity)
    keep = finite & (alpha_all >= np.float32(threshold))

    if not keep.any():
        raise SplatSqueezeError(
            "All splats were removed by filtering. Lower --opacity-threshold or use a different input."
        )
    if not keep.all():
        idx = np.flatnonzero(keep)
        xyz = np.ascontiguousarray(cloud.xyz[idx])
        scales = np.ascontiguousarray(cloud.scales[idx])
        quats = np.ascontiguousarray(cloud.quats[idx])
        sh0 = np.ascontiguousarray(cloud.sh0[idx])
        alpha = np.ascontiguousarray(alpha_all[idx])
        sh_rest = None if cloud.sh_rest is None else np.ascontiguousarray(cloud.sh_rest[idx])
    else:
        xyz = np.ascontiguousarray(cloud.xyz)
        scales = np.ascontiguousarray(cloud.scales)
        quats = np.ascontiguousarray(cloud.quats)
        sh0 = np.ascontiguousarray(cloud.sh0)
        alpha = np.ascontiguousarray(alpha_all)
        sh_rest = cloud.sh_rest

    # Release the unfiltered arrays as soon as possible.
    del cloud.xyz, cloud.scales, cloud.quats, cloud.opacity, cloud.sh0, cloud.sh_rest, alpha_all, finite, keep
    kept = int(xyz.shape[0])
    opacity_removed = max(0, source_count - nonfinite_removed - kept)

    # Clamp to the ranges representable by the compressed format.
    scales = np.clip(scales, np.float32(SCALE_MIN), np.float32(SCALE_MAX))
    colors = (np.float32(0.5) + np.float32(SH_C0) * sh0).astype(np.float32)
    colors = np.clip(colors, np.float32(0.0), np.float32(1.0))
    t_filter = time.perf_counter() - t0

    # ---- Sort and quantize --------------------------------------------------
    t0 = time.perf_counter()
    dev_info = _resolve_device(device, backend_override)
    used = dev_info["used"]
    backend = dev_info["backend"]
    peak_vram_mb = 0.0
    fallback_reason = None

    if backend == "torch":
        try:
            perm, bounds, packed, peak_vram_mb = encode_torch(
                xyz, scales, alpha, colors, quats, device=used
            )
        except Exception as exc:
            if used == "cuda" and device == "auto":
                # Graceful fallback: a GPU problem should not block a one-click export.
                fallback_reason = f"{type(exc).__name__}: {exc}"
                try:
                    import torch

                    torch.cuda.empty_cache()
                except Exception:
                    pass
                used, backend = "cpu", "numpy"
                perm, bounds, packed = encode_numpy(xyz, scales, alpha, colors, quats)
            elif used == "cuda":
                raise SplatSqueezeError(
                    "GPU compression failed with --device cuda. Use --device cpu to run on the CPU instead. "
                    f"Original error: {type(exc).__name__}: {exc}"
                ) from exc
            else:
                raise
    else:
        perm, bounds, packed = encode_numpy(xyz, scales, alpha, colors, quats)
    t_pack = time.perf_counter() - t0

    # ---- SH bytes (already culled by the reader) ----------------------------
    t0 = time.perf_counter()
    sh_src = None
    sh_bytes = None
    if sh_rest is not None and sh_rest.shape[1] > 0:
        sh_src = np.ascontiguousarray(sh_rest[perm])
        sh_bytes = np.clip(
            np.floor(sh_src * np.float32(32.0) + np.float32(128.0)),
            np.float32(0.0),
            np.float32(255.0),
        ).astype(np.uint8)
    t_sh = time.perf_counter() - t0

    # ---- Write atomically ---------------------------------------------------
    t0 = time.perf_counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp-{os.getpid()}")
    try:
        write_compressed_ply(tmp_path, bounds, packed, sh_bytes, out_sh_degree)
        os.replace(tmp_path, output_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    output_bytes = output_path.stat().st_size
    t_write = time.perf_counter() - t0

    # ---- Verify: decode output and compare with the source ------------------
    t0 = time.perf_counter()
    comp = read_compressed_ply(output_path)
    decoded = _decode(comp)
    checks = structural_checks(comp, decoded)

    xyz_sorted = np.ascontiguousarray(xyz[perm])
    scales_sorted = np.ascontiguousarray(scales[perm])
    alpha_sorted = np.ascontiguousarray(alpha[perm])
    colors_sorted = np.ascontiguousarray(colors[perm])
    quats_sorted = np.ascontiguousarray(quats[perm])
    scene_min = xyz_sorted.min(axis=0)
    scene_max = xyz_sorted.max(axis=0)
    scene_diagonal = float(np.linalg.norm(scene_max - scene_min))
    metrics = attribute_errors(
        decoded, xyz_sorted, scales_sorted, alpha_sorted, colors_sorted, quats_sorted, sh_src
    )
    checks += error_checks(metrics, scene_diagonal)
    ok = all(c["ok"] for c in checks)

    # Free big arrays before building the report.
    del sh_src, sh_bytes, sh_rest, xyz, scales, alpha, colors, quats, decoded, comp
    t_verify = time.perf_counter() - t0

    total_seconds = time.perf_counter() - total_start
    ratio = input_bytes / output_bytes if output_bytes else 0.0
    report: dict[str, Any] = {
        "tool": TOOL_NAME,
        "version": VERSION,
        "status": "ok" if ok else "validation_failed",
        "preset": preset_label,
        "input": {
            "path": str(input_path),
            "bytes": int(input_bytes),
            "splats": int(source_count),
            "sh_degree": int(source_sh_degree),
            "sh_degree_requested": requested_sh_degree,
            "bytes_per_splat": _num(input_bytes / source_count, 3),
        },
        "settings": {
            "opacity_threshold": threshold,
            "sh_degree": out_sh_degree,
        },
        "output": {
            "path": str(output_path),
            "bytes": int(output_bytes),
            "splats": int(kept),
            "chunks": int(bounds.shape[0]),
            "sh_degree": out_sh_degree,
            "bytes_per_splat": _num(output_bytes / kept, 3),
            "format": "PlayCanvas compressed PLY (chunked, 256 splats/chunk)",
        },
        "compression": {
            "ratio": _num(ratio, 3),
            "reduction_percent": _num(100.0 * (1.0 - output_bytes / input_bytes), 2),
        },
        "pruning": {
            "opacity_threshold": threshold,
            "nonfinite_removed": int(nonfinite_removed),
            "opacity_removed": int(opacity_removed),
            "removed_total": int(source_count - kept),
            "removed_percent": _num(100.0 * (source_count - kept) / source_count, 2),
            "kept": int(kept),
        },
        "sh_culling": {
            "from_degree": int(source_sh_degree),
            "to_degree": int(out_sh_degree),
        },
        "device": {
            "requested": device,
            "used": used,
            "backend": backend,
            "gpu_name": dev_info.get("gpu_name"),
            "cuda_version": dev_info.get("cuda_version"),
            "peak_vram_mb": _num(peak_vram_mb, 1) if peak_vram_mb else None,
            "fallback_reason": fallback_reason,
        },
        "timing_seconds": {
            "read": _num(t_read, 4),
            "filter": _num(t_filter, 4),
            "sort_pack": _num(t_pack, 4),
            "sh_pack": _num(t_sh, 4),
            "write": _num(t_write, 4),
            "verify": _num(t_verify, 4),
            "total": _num(total_seconds, 4),
        },
        "validation": {
            "ok": bool(ok),
            "checks_passed": sum(1 for c in checks if c["ok"]),
            "checks_total": len(checks),
            "checks": checks,
            "attribute_error": metrics,
        },
        "notes": [
            "Output uses the PlayCanvas compressed PLY layout and opens in SuperSplat and the PlayCanvas engine.",
            "Validation checks output structure and attribute error. It does not render reference images.",
            "Scale and base-color inputs are clamped to [-20, 20] and [0, 1] respectively.",
        ],
    }
    return report
