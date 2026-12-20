"""Command-line interface for SplatSqueeze."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .constants import DEFAULT_PRESET, PRESETS, TOOL_NAME, VERSION
from .errors import SplatSqueezeError
from .pipeline import check_compressed_file, compress_file


def _format_bytes(n: int) -> str:
    value = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            if unit == "B":
                return f"{int(value)} B"
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{n} B"


def _default_output(input_path: Path) -> Path:
    if input_path.suffix.lower() == ".ply":
        return input_path.with_name(f"{input_path.stem}.compressed.ply")
    return input_path.with_name(f"{input_path.name}.compressed.ply")


def _default_report(output_path: Path) -> Path:
    return output_path.parent / f"{output_path.stem}.report.json"


def _write_report(path: Path, report: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        raise SplatSqueezeError(f"Cannot write report file {path}: {exc}") from exc


def _print_compress_report(report: dict[str, Any], report_path: Path) -> None:
    inp = report["input"]
    out = report["output"]
    settings = report["settings"]
    dev = report["device"]
    pruning = report["pruning"]
    timing = report["timing_seconds"]
    val = report["validation"]
    err = val["attribute_error"]

    print(f"SplatSqueeze {VERSION}")
    print(
        f"Input   : {inp['path']}  ({inp['splats']:,} splats, SH{inp['sh_degree']}, "
        f"{_format_bytes(inp['bytes'])}, {inp['bytes_per_splat']:.2f} bytes/splat)"
    )
    print(
        f"Preset  : {report['preset']}  -> SH{settings['sh_degree']}, "
        f"remove opacity below {settings['opacity_threshold']}"
    )
    if dev["used"] == "cuda":
        print(f"Device  : cuda ({dev['gpu_name']}, CUDA {dev['cuda_version']}, torch backend)")
    elif dev["backend"] == "torch":
        print("Device  : cpu (torch backend)")
    else:
        print("Device  : cpu (numpy backend; CUDA not used)")
    if dev.get("fallback_reason"):
        print(f"Warning : CUDA failed, fell back to CPU: {dev['fallback_reason']}")
    print(
        f"Pruned  : {pruning['removed_total']:,} splats ({pruning['removed_percent']:.2f}%) "
        f"[{pruning['opacity_removed']:,} low-opacity, {pruning['nonfinite_removed']:,} non-finite]"
    )
    print(
        f"Output  : {out['path']}  ({out['splats']:,} splats, SH{out['sh_degree']}, "
        f"{_format_bytes(out['bytes'])}, {out['bytes_per_splat']:.2f} bytes/splat, {out['chunks']:,} chunks)"
    )
    print(
        f"Size    : {report['compression']['ratio']:.2f}x smaller "
        f"({report['compression']['reduction_percent']:.2f}% reduction)"
    )
    print(
        "Time    : "
        f"{timing['total']:.3f} s total (read {timing['read']:.3f}, filter {timing['filter']:.3f}, "
        f"sort+pack {timing['sort_pack']:.3f}, sh {timing['sh_pack']:.3f}, write {timing['write']:.3f}, "
        f"verify {timing['verify']:.3f})"
    )
    print(
        f"Check   : {'OK' if val['ok'] else 'FAILED'}  "
        f"({val['checks_passed']}/{val['checks_total']} checks; "
        f"position RMSE {err['position']['rmse']:.3e}, color RMSE {err['base_color']['rmse']:.3e}, "
        f"opacity RMSE {err['opacity']['rmse']:.3e}, rotation mean {err['rotation_deg']['mean']:.4f} deg)"
    )
    if not val["ok"]:
        for check in val["checks"]:
            if not check["ok"]:
                print(f"  FAILED {check['name']}: {check['detail']}")
    print(f"Report  : {report_path}")


def _print_check_report(report: dict[str, Any]) -> None:
    f = report["file"]
    print(f"SplatSqueeze {VERSION} - check")
    print(f"File    : {f['path']}")
    print("Format  : PlayCanvas compressed PLY, 256 splats per chunk")
    print(f"Splats  : {f['splats']:,}")
    print(f"Chunks  : {f['chunks']:,}")
    print(f"SH      : degree {f['sh_degree']}")
    print(f"Size    : {_format_bytes(f['bytes'])} ({f['bytes_per_splat']:.2f} bytes/splat)")
    print(
        f"Layout  : header {f['header_bytes']} B + chunks {f['chunk_bytes']:,} B + "
        f"vertices {f['vertex_bytes']:,} B + sh {f['sh_bytes']:,} B"
    )
    passed = sum(1 for c in report["checks"] if c["ok"])
    print(f"Checks  : {passed}/{len(report['checks'])} passed")
    for check in report["checks"]:
        if not check["ok"]:
            print(f"  FAILED {check['name']}: {check['detail']}")
    print(f"Result  : {'OK' if report['ok'] else 'FAILED'}")


def _cmd_compress(args: argparse.Namespace) -> int:
    input_path: Path = args.input
    output_path: Path = args.output if args.output is not None else _default_output(input_path)
    report_path: Path = args.report if args.report is not None else _default_report(output_path)

    report = compress_file(
        input_path=input_path,
        output_path=output_path,
        preset=args.preset,
        opacity_threshold=args.opacity_threshold,
        sh_degree=args.sh_degree,
        device=args.device,
        overwrite=args.overwrite,
    )
    _write_report(report_path, report)
    _print_compress_report(report, report_path)
    return 0 if report["validation"]["ok"] else 1


def _cmd_check(args: argparse.Namespace) -> int:
    report = check_compressed_file(args.file)
    _print_check_report(report)
    return 0 if report["ok"] else 1


def _cmd_presets(_args: argparse.Namespace) -> int:
    print(f"SplatSqueeze {VERSION} presets")
    print(f"{'name':<10} {'SH degree':<10} {'opacity >=':<11} description")
    for name, cfg in PRESETS.items():
        print(f"{name:<10} {cfg['sh_degree']:<10} {cfg['opacity_threshold']:<11} {cfg['summary']}")
    print("")
    print("Override with --sh-degree 0..3 and --opacity-threshold 0..1.")
    print("The opacity threshold is applied after the sigmoid (linear alpha).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="splatsqueeze",
        description=(
            "Compress a 3DGS .ply into a smaller PlayCanvas compressed .ply "
            "(compatible with SuperSplat and the PlayCanvas engine)."
        ),
    )
    parser.add_argument("--version", action="version", version=f"{TOOL_NAME} {VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_compress = sub.add_parser(
        "compress",
        help="Compress a 3DGS PLY file.",
        description="Prune, SH-cull, Morton-sort, and chunk-quantize a 3DGS PLY file.",
    )
    p_compress.add_argument("input", type=Path, help="Uncompressed binary little-endian 3DGS PLY file.")
    p_compress.add_argument(
        "-o", "--output", type=Path, default=None,
        help="Output path (default: <input name>.compressed.ply next to the input).",
    )
    p_compress.add_argument(
        "--preset", choices=list(PRESETS), default=DEFAULT_PRESET,
        help=f"Compression preset (default: {DEFAULT_PRESET}).",
    )
    p_compress.add_argument(
        "--opacity-threshold", type=float, default=None, metavar="ALPHA",
        help="Override preset: remove splats with linear opacity below ALPHA (0..1). 0 disables opacity pruning.",
    )
    p_compress.add_argument(
        "--sh-degree", type=int, choices=[0, 1, 2, 3], default=None,
        help="Override preset: keep at most this spherical-harmonics degree (0..3).",
    )
    p_compress.add_argument(
        "--device", choices=["auto", "cuda", "cpu"], default="auto",
        help="auto uses CUDA when PyTorch sees a GPU, otherwise CPU (default: auto).",
    )
    p_compress.add_argument(
        "--report", type=Path, default=None,
        help="JSON report path (default: <output stem>.report.json next to the output).",
    )
    p_compress.add_argument("--overwrite", action="store_true", help="Replace an existing output file.")
    p_compress.set_defaults(func=_cmd_compress)

    p_check = sub.add_parser("check", help="Decode and validate a compressed PLY file.")
    p_check.add_argument("file", type=Path, help="Compressed .ply file to validate.")
    p_check.set_defaults(func=_cmd_check)

    p_presets = sub.add_parser("presets", help="List compression presets.")
    p_presets.set_defaults(func=_cmd_presets)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except SplatSqueezeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
