"""Read uncompressed 3DGS PLY files and read/write PlayCanvas compressed PLY files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from .constants import (
    CHUNK_SIZE,
    SH_COEFFS_BY_DEGREE,
    SH_DEGREE_BY_REST_COUNT,
    SH_REST_COUNT_BY_DEGREE,
    VERSION,
)
from .errors import SplatSqueezeError

# PLY scalar type -> little-endian numpy dtype.
_PLY_TYPES = {
    "char": "<i1",
    "int8": "<i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "<i2",
    "int16": "<i2",
    "ushort": "<u2",
    "uint16": "<u2",
    "int": "<i4",
    "int32": "<i4",
    "uint": "<u4",
    "uint32": "<u4",
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
}

_REQUIRED_3DGS = (
    "x", "y", "z",
    "f_dc_0", "f_dc_1", "f_dc_2",
    "opacity",
    "scale_0", "scale_1", "scale_2",
    "rot_0", "rot_1", "rot_2", "rot_3",
)

CHUNK_PROPERTIES = (
    "min_x", "min_y", "min_z",
    "max_x", "max_y", "max_z",
    "min_scale_x", "min_scale_y", "min_scale_z",
    "max_scale_x", "max_scale_y", "max_scale_z",
    "min_r", "min_g", "min_b",
    "max_r", "max_g", "max_b",
)

VERTEX_PROPERTIES = (
    "packed_position", "packed_rotation", "packed_scale", "packed_color",
)


class _Header:
    __slots__ = ("format", "elements", "data_offset", "byte_size")

    def __init__(self, fmt: str, elements: list[dict], data_offset: int):
        self.format = fmt
        self.elements = elements
        self.data_offset = data_offset
        self.byte_size = 0


def _read_ply_header(f: BinaryIO) -> tuple[list[bytes], int]:
    """Read the ASCII header. Return raw lines and the byte offset of the data."""
    lines: list[bytes] = []
    while True:
        raw = f.readline()
        if not raw:
            raise SplatSqueezeError("Not a PLY file: missing end_header.")
        if len(raw) > 4096 or len(lines) > 5000:
            raise SplatSqueezeError("PLY header is too large or malformed.")
        lines.append(raw)
        if raw.strip() == b"end_header":
            return lines, f.tell()


def _parse_ply_header(path: Path) -> _Header:
    """Parse a PLY header and compute element offsets. Only binary little-endian is supported."""
    try:
        with open(path, "rb") as f:
            lines, data_offset = _read_ply_header(f)
    except OSError as exc:
        raise SplatSqueezeError(f"Cannot open input file: {err(exc)}") from exc

    try:
        text = [line.decode("ascii").strip() for line in lines]
    except UnicodeDecodeError as exc:
        raise SplatSqueezeError("PLY header is not ASCII text.") from exc

    if not text or text[0] != "ply":
        raise SplatSqueezeError("Not a PLY file: first line must be 'ply'.")

    fmt = ""
    elements: list[dict] = []
    current: dict | None = None
    for line in text[1:]:
        if not line:
            continue
        parts = line.split()
        key = parts[0]
        if key == "format":
            if len(parts) < 2:
                raise SplatSqueezeError("Malformed PLY format line.")
            fmt = parts[1]
        elif key in ("comment", "obj_info"):
            continue
        elif key == "element":
            if len(parts) != 3:
                raise SplatSqueezeError(f"Malformed PLY element line: {line!r}")
            try:
                count = int(parts[2])
            except ValueError as exc:
                raise SplatSqueezeError(f"Bad PLY element count: {line!r}") from exc
            if count < 0:
                raise SplatSqueezeError("PLY element count cannot be negative.")
            current = {"name": parts[1], "count": count, "props": []}
            elements.append(current)
        elif key == "property":
            if current is None or len(parts) != 3:
                raise SplatSqueezeError(f"Malformed PLY property line: {line!r}")
            if parts[1] == "list":
                raise SplatSqueezeError("PLY list properties are not supported.")
            ptype = _PLY_TYPES.get(parts[1])
            if ptype is None:
                raise SplatSqueezeError(f"Unsupported PLY property type: {parts[1]}")
            current["props"].append((parts[2], np.dtype(ptype)))
        elif key == "end_header":
            break

    if fmt != "binary_little_endian":
        if fmt in ("ascii", "binary_big_endian"):
            raise SplatSqueezeError(
                f"Unsupported PLY format '{fmt}'. SplatSqueeze needs binary_little_endian PLY."
            )
        raise SplatSqueezeError("PLY header has no valid format line.")

    header = _Header(fmt, elements, data_offset)
    offset = 0
    for element in elements:
        names = [name for name, _ in element["props"]]
        if len(names) != len(set(names)):
            raise SplatSqueezeError(f"PLY element '{element['name']}' has duplicate properties.")
        element["offset"] = offset
        element["itemsize"] = sum(dt.itemsize for _, dt in element["props"])
        offset += element["itemsize"] * element["count"]
    header.byte_size = offset
    return header


def err(exc: OSError) -> str:
    return exc.strerror or str(exc)


def _find_vertex_element(header: _Header) -> dict:
    vertex = [e for e in header.elements if e["name"] == "vertex"]
    if not vertex:
        raise SplatSqueezeError("PLY file has no 'vertex' element.")
    if len(vertex) > 1:
        raise SplatSqueezeError("PLY file has more than one 'vertex' element.")
    return vertex[0]


@dataclass
class GaussianCloud:
    """The attributes read from an uncompressed 3DGS PLY, already SH-culled."""

    xyz: np.ndarray          # (N, 3) float32
    scales: np.ndarray       # (N, 3) float32, log scale
    quats: np.ndarray        # (N, 4) float32, (w, x, y, z)
    opacity: np.ndarray      # (N,) float32, logit
    sh0: np.ndarray          # (N, 3) float32, f_dc
    sh_rest: np.ndarray | None  # (N, 3*K) float32, channel-grouped
    source_sh_degree: int
    kept_sh_degree: int
    property_count: int
    source_count: int


def read_gaussian_ply(path: str | Path, sh_degree_limit: int | None = None) -> GaussianCloud:
    """Read a binary little-endian 3DGS PLY.

    ``sh_degree_limit`` drops higher-order SH bands while reading, so a web
    export of a large SH3 scene never loads the SH rest data.
    """
    path = Path(path)
    if not path.exists():
        raise SplatSqueezeError(f"Input file does not exist: {path}")
    header = _parse_ply_header(path)
    vertex = _find_vertex_element(header)
    count = vertex["count"]
    if count == 0:
        raise SplatSqueezeError("Input PLY has no splats.")
    if header.data_offset + header.byte_size > path.stat().st_size:
        raise SplatSqueezeError("Input PLY is truncated: file is smaller than its header declares.")

    if any(e["name"] == "chunk" for e in header.elements):
        raise SplatSqueezeError(
            "Input is already a compressed PLY. SplatSqueeze needs the original uncompressed 3DGS PLY."
        )
    props = {name: dt for name, dt in vertex["props"]}
    missing = [name for name in _REQUIRED_3DGS if name not in props]
    if missing:
        raise SplatSqueezeError(
            "Input is not a 3DGS PLY. Missing properties: " + ", ".join(missing[:6])
            + ("..." if len(missing) > 6 else "")
        )

    rest_names = [name for name in props if name.startswith("f_rest_")]
    rest_indices: list[int] = []
    for name in rest_names:
        suffix = name[len("f_rest_"):]
        if not suffix.isdigit():
            raise SplatSqueezeError(f"Unexpected SH property name: {name}")
        rest_indices.append(int(suffix))
    if rest_indices:
        k_total = len(rest_indices)
        if k_total not in SH_DEGREE_BY_REST_COUNT or sorted(rest_indices) != list(range(k_total)):
            raise SplatSqueezeError(
                "Unsupported f_rest layout. Expected 9, 24, or 45 consecutive f_rest_* properties."
            )
    else:
        k_total = 0
    source_degree = SH_DEGREE_BY_REST_COUNT[k_total]
    k_per_channel = SH_COEFFS_BY_DEGREE[source_degree]

    if sh_degree_limit is None:
        kept_degree = source_degree
    else:
        kept_degree = max(0, min(int(sh_degree_limit), source_degree))
    k_keep = SH_COEFFS_BY_DEGREE[kept_degree]

    dtype = np.dtype([(name, dt) for name, dt in vertex["props"]])
    try:
        mm = np.memmap(
            path, dtype=dtype, mode="r", offset=header.data_offset + vertex["offset"], shape=(count,)
        )
    except (OSError, ValueError) as exc:
        raise SplatSqueezeError(f"Cannot map PLY vertex data: {exc}") from exc

    def column(name: str) -> np.ndarray:
        return np.asarray(mm[name], dtype=np.float32)

    xyz = np.column_stack([column("x"), column("y"), column("z")]).astype(np.float32, copy=False)
    scales = np.column_stack(
        [column("scale_0"), column("scale_1"), column("scale_2")]
    ).astype(np.float32, copy=False)
    quats = np.column_stack(
        [column("rot_0"), column("rot_1"), column("rot_2"), column("rot_3")]
    ).astype(np.float32, copy=False)
    opacity = np.asarray(column("opacity"), dtype=np.float32)
    sh0 = np.column_stack([column("f_dc_0"), column("f_dc_1"), column("f_dc_2")]).astype(
        np.float32, copy=False
    )

    sh_rest = None
    if k_keep > 0:
        cols: list[np.ndarray] = []
        for channel in range(3):
            base = channel * k_per_channel
            for j in range(k_keep):
                cols.append(column(f"f_rest_{base + j}"))
        sh_rest = np.column_stack(cols).astype(np.float32, copy=False)

    del mm

    return GaussianCloud(
        xyz=xyz,
        scales=scales,
        quats=quats,
        opacity=opacity,
        sh0=sh0,
        sh_rest=sh_rest,
        source_sh_degree=source_degree,
        kept_sh_degree=kept_degree,
        property_count=len(vertex["props"]),
        source_count=count,
    )


def compressed_header(num_chunks: int, num_vertices: int, sh_degree: int) -> bytes:
    """Build the ASCII header for a PlayCanvas compressed PLY (18-float chunk bounds)."""
    sh_count = SH_REST_COUNT_BY_DEGREE[sh_degree]
    lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"comment Generated by SplatSqueeze {VERSION} (PlayCanvas compressed PLY)",
        f"element chunk {num_chunks}",
    ]
    lines += [f"property float {name}" for name in CHUNK_PROPERTIES]
    lines.append(f"element vertex {num_vertices}")
    lines += [f"property uint {name}" for name in VERTEX_PROPERTIES]
    if sh_count:
        lines.append(f"element sh {num_vertices}")
        lines += [f"property uchar f_rest_{i}" for i in range(sh_count)]
    lines.append("end_header")
    return ("\n".join(lines) + "\n").encode("ascii")


def write_compressed_ply(
    path: str | Path,
    chunk_bounds: np.ndarray,
    packed: np.ndarray,
    sh_bytes: np.ndarray | None,
    sh_degree: int,
) -> None:
    """Write a PlayCanvas compressed PLY file."""
    bounds = np.ascontiguousarray(chunk_bounds, dtype="<f4")
    vertices = np.ascontiguousarray(packed, dtype="<u4")
    if bounds.ndim != 2 or bounds.shape[1] != 18:
        raise SplatSqueezeError("Internal error: chunk bounds must have shape (C, 18).")
    if vertices.ndim != 2 or vertices.shape[1] != 4:
        raise SplatSqueezeError("Internal error: packed vertices must have shape (N, 4).")
    n = vertices.shape[0]
    expected_chunks = (n + CHUNK_SIZE - 1) // CHUNK_SIZE
    if bounds.shape[0] != expected_chunks:
        raise SplatSqueezeError("Internal error: chunk count does not match vertex count.")
    sh_count = SH_REST_COUNT_BY_DEGREE[sh_degree]
    if sh_count:
        if sh_bytes is None or sh_bytes.shape != (n, sh_count):
            raise SplatSqueezeError("Internal error: SH data shape does not match header.")
    elif sh_bytes is not None:
        raise SplatSqueezeError("Internal error: SH data present but SH degree is 0.")

    with open(path, "wb") as f:
        f.write(compressed_header(bounds.shape[0], n, sh_degree))
        bounds.tofile(f)
        vertices.tofile(f)
        if sh_count:
            np.ascontiguousarray(sh_bytes, dtype=np.uint8).tofile(f)


@dataclass
class CompressedFile:
    chunk_bounds: np.ndarray    # (C, 18) float32
    packed: np.ndarray          # (N, 4) uint32
    sh_bytes: np.ndarray | None  # (N, 3*K) uint8
    sh_degree: int
    num_chunks: int
    num_vertices: int
    header_bytes: int
    file_bytes: int


def _expected_header_props(header_props: list[tuple[str, np.dtype]], names: tuple[str, ...], dtype: np.dtype) -> bool:
    return [p[0] for p in header_props] == list(names) and all(p[1] == dtype for p in header_props)


def read_compressed_ply(path: str | Path) -> CompressedFile:
    """Read and structurally validate a SplatSqueeze / PlayCanvas compressed PLY."""
    path = Path(path)
    if not path.exists():
        raise SplatSqueezeError(f"File does not exist: {path}")
    header = _parse_ply_header(path)
    file_bytes = path.stat().st_size
    if header.data_offset + header.byte_size != file_bytes:
        raise SplatSqueezeError(
            "Compressed PLY size does not match its header "
            f"(expected {header.data_offset + header.byte_size} bytes, found {file_bytes})."
        )
    by_name = {e["name"]: e for e in header.elements}
    if list(by_name) != [e["name"] for e in header.elements]:
        raise SplatSqueezeError("Compressed PLY has duplicate element names.")
    if "chunk" not in by_name or "vertex" not in by_name:
        raise SplatSqueezeError("Not a compressed PLY: missing chunk or vertex element.")
    extra = [e["name"] for e in header.elements if e["name"] not in ("chunk", "vertex", "sh")]
    if extra:
        raise SplatSqueezeError("Unsupported element in compressed PLY: " + ", ".join(extra))

    chunk_el = by_name["chunk"]
    vertex_el = by_name["vertex"]
    if not _expected_header_props(chunk_el["props"], CHUNK_PROPERTIES, np.dtype("<f4")):
        raise SplatSqueezeError(
            "Unsupported compressed PLY chunk layout. Expected 18 float bounds "
            "(min/max position, log scale, and base color)."
        )
    if not _expected_header_props(vertex_el["props"], VERTEX_PROPERTIES, np.dtype("<u4")):
        raise SplatSqueezeError("Unsupported compressed PLY vertex layout.")

    n = vertex_el["count"]
    if n == 0:
        raise SplatSqueezeError("Compressed PLY has no splats.")
    c = chunk_el["count"]
    if c != (n + CHUNK_SIZE - 1) // CHUNK_SIZE:
        raise SplatSqueezeError(
            f"Compressed PLY chunk count {c} does not match {n} splats (expected {(n + CHUNK_SIZE - 1) // CHUNK_SIZE})."
        )

    sh_el = by_name.get("sh")
    sh_count = 0
    sh_degree = 0
    if sh_el is not None:
        if sh_el["count"] != n:
            raise SplatSqueezeError("Compressed PLY sh element count does not match vertex count.")
        if not all(dt == np.dtype("u1") for _, dt in sh_el["props"]):
            raise SplatSqueezeError("Compressed PLY sh properties must be uchar.")
        names = [p[0] for p in sh_el["props"]]
        sh_count = len(names)
        if sh_count not in SH_DEGREE_BY_REST_COUNT or names != [f"f_rest_{i}" for i in range(sh_count)]:
            raise SplatSqueezeError(
                "Unsupported SH layout in compressed PLY. Expected 9, 24, or 45 f_rest bytes per splat."
            )
        sh_degree = SH_DEGREE_BY_REST_COUNT[sh_count]

    # Elements must be stored in header order: chunk, vertex, sh.
    order = [e["name"] for e in header.elements]
    if order not in (["chunk", "vertex"], ["chunk", "vertex", "sh"]):
        raise SplatSqueezeError("Compressed PLY elements must be ordered chunk, vertex, sh.")

    chunk_bytes = chunk_el["offset"]
    vertex_bytes = vertex_el["offset"]
    sh_offset = sh_el["offset"] if sh_el is not None else None

    with open(path, "rb") as f:
        f.seek(header.data_offset + chunk_bytes)
        bounds = np.fromfile(f, dtype="<f4", count=c * 18)
        f.seek(header.data_offset + vertex_bytes)
        packed = np.fromfile(f, dtype="<u4", count=n * 4)
        sh_bytes = None
        if sh_el is not None:
            f.seek(header.data_offset + sh_offset)
            raw = np.fromfile(f, dtype="u1", count=n * sh_count)
            sh_bytes = raw.reshape(n, sh_count)

    if bounds.size != c * 18 or packed.size != n * 4:
        raise SplatSqueezeError("Compressed PLY is truncated.")
    if sh_bytes is not None and sh_bytes.size != n * sh_count:
        raise SplatSqueezeError("Compressed PLY SH data is truncated.")

    return CompressedFile(
        chunk_bounds=np.asarray(bounds.reshape(c, 18), dtype=np.float32),
        packed=np.asarray(packed.reshape(n, 4), dtype=np.uint32),
        sh_bytes=sh_bytes,
        sh_degree=sh_degree,
        num_chunks=c,
        num_vertices=n,
        header_bytes=header.data_offset,
        file_bytes=file_bytes,
    )
