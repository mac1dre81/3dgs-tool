"""Tests for SplatSqueeze. Run: python -m unittest discover -s tests -v"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from splatsqueeze.codec import decode_compressed  # noqa: E402
from splatsqueeze.constants import PRESETS, SH_C0  # noqa: E402
from splatsqueeze.errors import SplatSqueezeError  # noqa: E402
from splatsqueeze.pipeline import check_compressed_file, compress_file  # noqa: E402
from splatsqueeze.ply_io import read_compressed_ply  # noqa: E402

SAMPLE = ROOT / "samples" / "showroom.ply"
EXPECTED = ROOT / "samples" / "expected" / "showroom.compressed.ply"


def make_cloud(n: int = 300, sh_degree: int = 3, seed: int = 1, edge: bool = False) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    xyz = (rng.normal(size=(n, 3)) * np.array([2.0, 1.0, 2.0])).astype(np.float32)
    scales = rng.normal(-2.2, 0.3, (n, 3)).astype(np.float32)
    quats = rng.normal(size=(n, 4)).astype(np.float32)
    quats /= np.maximum(np.linalg.norm(quats, axis=1, keepdims=True), 1e-12)
    rgb = rng.uniform(0.08, 0.92, (n, 3)).astype(np.float32)
    sh0 = ((rgb - 0.5) / SH_C0).astype(np.float32)
    alpha = rng.uniform(0.2, 0.95, n).astype(np.float32)
    if edge:
        alpha[0] = 0.0005
    opacity = np.log(alpha / (1.0 - alpha)).astype(np.float32)
    k = {0: 0, 1: 3, 2: 8, 3: 15}[sh_degree]
    sh = rng.normal(0.0, 0.05, (n, k * 3)).astype(np.float32)
    if edge:
        xyz[1, 0] = np.nan
        scales[2, 1] = np.inf
        opacity[3] = np.nan
        quats[4] = np.nan
        if sh_degree > 0:
            sh[5, 0] = np.nan
        else:
            sh0[5, 0] = np.nan
        quats[6] = 0.0
        scales[7] = [-50.0, -25.0, 25.0]
        rgb[8] = [-1.0, 0.5, 2.0]
        sh0[8] = ((np.clip(rgb[8], 0.0, 1.0) - 0.5) / SH_C0).astype(np.float32)
    return {
        "xyz": xyz,
        "nx": np.zeros((n, 3), dtype=np.float32),
        "rgb": rgb,
        "sh0": sh0,
        "sh": sh,
        "opacity": opacity,
        "scales": scales,
        "quats": quats,
        "sh_degree": sh_degree,
    }


def write_cloud(path: Path, cloud: dict, reorder: bool = False) -> None:
    k = cloud["sh"].shape[1] // 3
    props = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    props += [f"f_rest_{i}" for i in range(3 * k)]
    props += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    columns = {
        "x": cloud["xyz"][:, 0], "y": cloud["xyz"][:, 1], "z": cloud["xyz"][:, 2],
        "nx": cloud["nx"][:, 0], "ny": cloud["nx"][:, 1], "nz": cloud["nx"][:, 2],
        "f_dc_0": cloud["sh0"][:, 0], "f_dc_1": cloud["sh0"][:, 1], "f_dc_2": cloud["sh0"][:, 2],
        "opacity": cloud["opacity"],
        "scale_0": cloud["scales"][:, 0], "scale_1": cloud["scales"][:, 1], "scale_2": cloud["scales"][:, 2],
        "rot_0": cloud["quats"][:, 0], "rot_1": cloud["quats"][:, 1],
        "rot_2": cloud["quats"][:, 2], "rot_3": cloud["quats"][:, 3],
    }
    for i in range(3 * k):
        columns[f"f_rest_{i}"] = cloud["sh"][:, i]
    if reorder:
        props = props[::-1]
    n = cloud["xyz"].shape[0]
    header = [
        "ply", "format binary_little_endian 1.0", "comment test cloud",
        f"element vertex {n}", *[f"property float {name}" for name in props], "end_header",
    ]
    data = np.empty((n, len(props)), dtype="<f4")
    for j, name in enumerate(props):
        data[:, j] = columns[name]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        data.tofile(f)


def decode_file(path: Path) -> dict:
    comp = read_compressed_ply(path)
    return decode_compressed(comp.chunk_bounds, comp.packed, comp.sh_bytes, comp.sh_degree)


class SplatSqueezeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="splatsqueeze-test-"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_sample_presets_and_expected_output(self) -> None:
        if not SAMPLE.exists():
            self.skipTest("sample missing; run tools/make_sample.py")
        self.assertTrue(EXPECTED.exists(), "expected sample output missing")
        expected_check = check_compressed_file(EXPECTED)
        self.assertTrue(expected_check["ok"])
        self.assertEqual(expected_check["file"]["sh_degree"], 0)

        ratios = {}
        counts = {}
        for preset in ("web", "balanced", "quality"):
            out = self.tmp / f"showroom.{preset}.compressed.ply"
            report = compress_file(SAMPLE, out, preset=preset, device="cpu", overwrite=True)
            self.assertTrue(report["validation"]["ok"], report["validation"]["checks"])
            self.assertEqual(report["preset"], preset)
            self.assertEqual(report["device"]["used"], "cpu")
            self.assertEqual(report["device"]["backend"], "numpy")
            self.assertGreater(report["pruning"]["removed_total"], 0)
            self.assertEqual(report["input"]["splats"], 12280)
            self.assertEqual(report["input"]["sh_degree"], 3)
            self.assertEqual(report["settings"]["sh_degree"], PRESETS[preset]["sh_degree"])
            self.assertEqual(report["sh_culling"]["from_degree"], 3)
            self.assertTrue(check_compressed_file(out)["ok"])
            ratios[preset] = report["compression"]["ratio"]
            counts[preset] = report["output"]["splats"]
        self.assertGreater(ratios["web"], 15.0)
        self.assertGreater(ratios["balanced"], 9.0)
        self.assertGreater(ratios["quality"], 3.8)
        self.assertLess(counts["web"], counts["balanced"])
        self.assertLess(counts["balanced"], counts["quality"])

        # The expected output is reproducible byte for byte on the CPU path.
        out_web = self.tmp / "showroom.web.compressed.ply"
        self.assertEqual(out_web.read_bytes(), EXPECTED.read_bytes())

    def test_edge_cases_filter_clamp_and_sh_cull(self) -> None:
        cloud = make_cloud(n=300, sh_degree=3, edge=True)
        src = self.tmp / "edge.ply"
        write_cloud(src, cloud)
        out = self.tmp / "edge.compressed.ply"
        report = compress_file(
            src, out, preset="quality", opacity_threshold=0.01, sh_degree=1, device="cpu", overwrite=True
        )
        self.assertTrue(report["validation"]["ok"], report["validation"]["checks"])
        self.assertEqual(report["pruning"]["nonfinite_removed"], 5)
        self.assertEqual(report["pruning"]["opacity_removed"], 1)
        self.assertEqual(report["output"]["splats"], 294)
        self.assertEqual(report["sh_culling"], {"from_degree": 3, "to_degree": 1})
        self.assertEqual(report["settings"]["sh_degree"], 1)
        self.assertIn("custom", report["preset"])
        comp = read_compressed_ply(out)
        self.assertEqual(comp.sh_degree, 1)
        self.assertEqual(comp.sh_bytes.shape, (294, 9))
        dec = decode_compressed(comp.chunk_bounds, comp.packed, comp.sh_bytes, comp.sh_degree)
        self.assertTrue(np.isfinite(dec["xyz"]).all())
        # Every kept splat had alpha >= 0.01; 8-bit opacity quantization can move it by <= 0.5/255.
        self.assertGreaterEqual(float(dec["opacity"].min()), 0.01 - 0.002)
        self.assertGreaterEqual(float(dec["scales"].min()), -20.0 - 1e-4)
        self.assertLessEqual(float(dec["scales"].max()), 20.0 + 1e-4)
        self.assertGreaterEqual(float(dec["colors"].min()), 0.0)
        self.assertLessEqual(float(dec["colors"].max()), 1.0)

    def test_zero_position_range(self) -> None:
        cloud = make_cloud(n=40, sh_degree=0, seed=4)
        cloud["xyz"][:] = np.array([0.1, -0.2, 0.3], dtype=np.float32)
        src = self.tmp / "point.ply"
        write_cloud(src, cloud)
        out = self.tmp / "point.compressed.ply"
        report = compress_file(src, out, preset="web", opacity_threshold=0.0, device="cpu", overwrite=True)
        self.assertTrue(report["validation"]["ok"], report["validation"]["checks"])
        dec = decode_file(out)
        self.assertTrue(np.allclose(dec["xyz"], np.array([0.1, -0.2, 0.3]), atol=1e-5))

    def test_all_sh_degrees_partial_chunk_and_property_order(self) -> None:
        for degree in (0, 1, 2, 3):
            cloud = make_cloud(n=300, sh_degree=degree, seed=10 + degree)
            src = self.tmp / f"cloud{degree}.ply"
            write_cloud(src, cloud, reorder=(degree % 2 == 1))
            out = self.tmp / f"cloud{degree}.compressed.ply"
            report = compress_file(
                src, out, preset="quality", opacity_threshold=0.0, device="cpu", overwrite=True
            )
            self.assertTrue(report["validation"]["ok"], (degree, report["validation"]["checks"]))
            self.assertEqual(report["output"]["sh_degree"], degree)
            self.assertEqual(report["output"]["splats"], 300)
            self.assertEqual(report["output"]["chunks"], 2)
            dec = decode_file(out)
            self.assertEqual(dec["xyz"].shape, (300, 3))
            self.assertEqual(dec["sh_rest"] is None, degree == 0)
            if degree > 0:
                self.assertEqual(dec["sh_rest"].shape, (300, 3 * {1: 3, 2: 8, 3: 15}[degree]))

    def test_torch_backend_matches_numpy(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")
        src = self.tmp / "parity.ply"
        write_cloud(src, make_cloud(n=777, sh_degree=3, seed=21))
        out_np = self.tmp / "parity.np.compressed.ply"
        out_t = self.tmp / "parity.torch.compressed.ply"
        r_np = compress_file(src, out_np, preset="quality", device="cpu", overwrite=True)
        r_t = compress_file(
            src, out_t, preset="quality", device="cpu", overwrite=True, backend_override="torch"
        )
        self.assertTrue(r_np["validation"]["ok"])
        self.assertTrue(r_t["validation"]["ok"])
        self.assertEqual(r_t["device"]["backend"], "torch")
        self.assertEqual(r_t["device"]["used"], "cpu")
        self.assertEqual(r_np["output"]["bytes"], r_t["output"]["bytes"])
        d_np = decode_file(out_np)
        d_t = decode_file(out_t)
        for key in ("xyz", "scales", "quats", "opacity", "colors", "sh_rest"):
            self.assertTrue(np.allclose(d_np[key], d_t[key], atol=1e-5), key)

    def test_gsply_reads_output(self) -> None:
        try:
            import gsply
        except ImportError:
            self.skipTest("gsply not installed")
        if not SAMPLE.exists():
            self.skipTest("sample missing")
        for preset, expected_bands in (("web", 0), ("balanced", 3), ("quality", 15)):
            out = self.tmp / f"gsply.{preset}.compressed.ply"
            report = compress_file(SAMPLE, out, preset=preset, device="cpu", overwrite=True)
            data = gsply.plyread(out)
            ours = decode_file(out)
            self.assertEqual(len(data), report["output"]["splats"])
            self.assertLess(float(np.abs(data.means - ours["xyz"]).max()), 1e-4)
            self.assertLess(float(np.abs(data.scales - ours["scales"]).max()), 1e-4)
            alpha_g = 1.0 / (1.0 + np.exp(-data.opacities.astype(np.float64)))
            self.assertLess(float(np.abs(alpha_g - ours["opacity"]).max()), 1e-3)
            if expected_bands == 0:
                self.assertEqual(data.shN.size, 0)
            else:
                self.assertEqual(data.shN.shape, (report["output"]["splats"], expected_bands, 3))
                gsply_flat = data.shN.transpose(0, 2, 1).reshape(len(data), -1)
                # gsply uses a slightly different byte->SH decode rule than the engine.
                self.assertLess(float(np.abs(gsply_flat - ours["sh_rest"]).max()), 2e-3)

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "splatsqueeze", *args],
            cwd=str(ROOT), capture_output=True, text=True, timeout=120,
        )

    def test_cli_compress_check_and_errors(self) -> None:
        out = self.tmp / "cli.compressed.ply"
        report_path = self.tmp / "cli.report.json"
        proc = self._run_cli(
            "compress", str(SAMPLE), "-o", str(out), "--preset", "web", "--device", "cpu",
            "--report", str(report_path),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("Size    :", proc.stdout)
        report = json.loads(report_path.read_text())
        self.assertTrue(report["validation"]["ok"])
        self.assertEqual(report["output"]["sh_degree"], 0)

        proc = self._run_cli("check", str(out))
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("Result  : OK", proc.stdout)

        # Refuses to overwrite without --overwrite.
        proc = self._run_cli("compress", str(SAMPLE), "-o", str(out), "--device", "cpu")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("already exists", proc.stderr)

        proc = self._run_cli("compress", str(out), "-o", str(self.tmp / "x.ply"), "--device", "cpu")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("already a compressed PLY", proc.stderr)

        # ASCII PLY is rejected with a clear message.
        ascii_ply = self.tmp / "ascii.ply"
        ascii_ply.write_text("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n0\n")
        proc = self._run_cli("compress", str(ascii_ply), "-o", str(self.tmp / "ascii.out.ply"), "--device", "cpu")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("Unsupported PLY format", proc.stderr)

        proc = self._run_cli("presets")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("web", proc.stdout)
        self.assertIn("quality", proc.stdout)

    def test_api_errors(self) -> None:
        with self.assertRaises(SplatSqueezeError):
            compress_file(self.tmp / "missing.ply", self.tmp / "o.ply")
        with self.assertRaises(SplatSqueezeError):
            compress_file(SAMPLE, self.tmp / "o.ply", sh_degree=4)
        with self.assertRaises(SplatSqueezeError):
            compress_file(SAMPLE, self.tmp / "o.ply", opacity_threshold=1.5)
        with self.assertRaises(SplatSqueezeError):
            compress_file(SAMPLE, self.tmp / "o.ply", preset="nope")
        with self.assertRaises(SplatSqueezeError):
            check_compressed_file(SAMPLE)  # uncompressed input is not a compressed PLY


if __name__ == "__main__":
    unittest.main()
