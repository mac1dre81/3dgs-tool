# SplatSqueeze 1.0.0

**One command turns a 3DGS `.ply` into a smaller, ready-to-load PlayCanvas compressed `.ply`.**

SplatSqueeze reads an uncompressed 3DGS PLY, removes low-opacity splats, trims spherical harmonics to the chosen level, sorts splats for tight chunks, and writes a PlayCanvas compressed PLY plus a JSON validation report. It runs on your own NVIDIA GPU through Docker, with an automatic CPU fallback.

Built and tested by the seller; not affiliated with PlayCanvas, Niantic, or the 3DGS authors.

## What you get

- **Input:** uncompressed binary little-endian 3DGS `.ply` (INRIA/graphdeco layout: `x y z`, `f_dc_0..2`, optional `f_rest_0..44`, `opacity`, `scale_0..2`, `rot_0..3`; SH degree 0–3; extra properties such as normals are ignored).
- **Output:** PlayCanvas compressed `.ply` (`.compressed.ply`) with 256-splat chunks, 18-float chunk bounds, four `uint32` packed words per splat, and optional 8-bit SH. This is the format read by **SuperSplat**, the **PlayCanvas engine**, and **gsply**.
- **Report:** `<output stem>.report.json` with input/output sizes, compression ratio, pruning counts, timings, GPU/CPU used, all validation checks, and attribute reconstruction error.
- **Exit code:** `0` only when validation passes; `1` validation failed; `2` bad input or runtime error.

## Measured results

Bundled synthetic sample: `samples/showroom.ply`, 12,280 splats, SH degree 3, 3,047,057 bytes (248.13 bytes/splat), processed on the CPU path:

| Preset | Output bytes | Ratio | Reduction | Splats kept | Output SH | Validation |
|---|---:|---:|---:|---:|---:|---|
| `web` | 187,185 | **16.28x** | **93.86%** | 11,454 | 0 | OK (12/12 checks) |
| `balanced` | 295,526 | **10.31x** | **90.30%** | 11,652 | 1 | OK (13/13 checks) |
| `quality` | 750,201 | **4.06x** | **75.38%** | 12,212 | 3 | OK (13/13 checks) |

Attribute error on the `web` output: position RMSE 5.53e-4 (scene units), log-scale RMSE 9.05e-4, base-color RMSE 1.22e-3, opacity RMSE 1.13e-3, mean rotation error 0.069 degrees. These are attribute errors, **not** a rendered-image quality score.

Larger synthetic test on the same 2-vCPU test VM (1,000,000 splats, SH degree 3, 248,001,549 bytes): `web` 1.87 s → 16.28 MB (15.23x); `balanced` 2.32 s → 25.28 MB (9.81x); `quality` 3.58 s → 61.28 MB (4.05x); peak memory 1.29 GB. GPU verification status and the standalone-image status are recorded in [`docs/TEST_EVIDENCE.md`](docs/TEST_EVIDENCE.md).

> Compression ratios depend on the input. Files with SH degree 3 gain the most; an SH0 input can only shrink to the 16-byte-per-splat chunk format (roughly 3.5x on the raw vertex data). Ratios above include headers and chunk bounds.

## Runtime requirements

| Item | Requirement |
|---|---|
| OS / CPU | Linux x86_64. Windows 11 + WSL2 with GPU passthrough is expected to work but is unverified. |
| Docker | Docker 24+; NVIDIA Container Toolkit for GPU mode. CPU fallback needs Docker only. |
| GPU | NVIDIA Turing or newer (RTX 2060 / 3060 / 4060 / 4090 or newer), compute capability 7.5+. CUDA 12.8 base also supports Blackwell (RTX 50 series) with a current driver. Without a visible GPU, the tool uses the CPU. |
| Driver | NVIDIA Linux driver 570 or newer for the CUDA 12.8 runtime (vendor requirement; not checked in the build environment). |
| VRAM | 8 GB minimum, 16 GB recommended for 4M+ splats (estimate; no CUDA GPU was available to measure VRAM). |
| RAM | 16 GB minimum for scenes up to about 4M splats; 32 GB recommended for 16M-splat SH3 scenes. A 1M-splat SH3 quality export peaked at 1.29 GB RSS on the CPU path. |
| Disk | About 10 GB free for Docker and working data. The base image download is 4.29 GB compressed. |
| CUDA | CUDA 12.8 runtime + cuDNN 9 are inside the image. You do not install a CUDA toolkit or PyTorch. |
| Local Python (optional) | Python 3.10–3.12 and `numpy>=1.24`; `torch>=2.4` only for the GPU backend. |

## Quick start (5 minutes)

### 1. Build the image

No prebuilt image is on a public registry yet. Build it locally (first build downloads about 4.3 GB):

```sh
docker build -t splatsqueeze:1.0.0 .
```

### 2. Run the bundled sample

```sh
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD:/data" \
  splatsqueeze:1.0.0 compress /opt/splatsqueeze/samples/showroom.ply \
  -o /data/showroom.compressed.ply --preset web
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/data" \
  splatsqueeze:1.0.0 check /data/showroom.compressed.ply
```

You should see `16.28x smaller (93.86% reduction)` and `Check : OK`. The report is written to `/data/showroom.compressed.report.json` on your host (`$PWD`).

If you do not have an NVIDIA GPU, remove `--gpus all`; the tool prints `cpu (numpy backend; CUDA not used)`.

### 3. Run your own scene

```sh
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD:/data" \
  splatsqueeze:1.0.0 compress /data/my_scene.ply -o /data/my_scene.compressed.ply --preset web
```

Open `/data/my_scene.compressed.ply` in SuperSplat (https://superspl.at/editor) or load it with the PlayCanvas engine. The report is `/data/my_scene.compressed.report.json`.

### 4. Try the other presets

```sh
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD:/data" \
  splatsqueeze:1.0.0 compress /data/my_scene.ply -o /data/my_scene.balanced.compressed.ply --preset balanced
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD:/data" \
  splatsqueeze:1.0.0 compress /data/my_scene.ply -o /data/my_scene.quality.compressed.ply --preset quality
```

## Presets

| Preset | SH degree kept | Removes splats with linear opacity below | Best for |
|---|---:|---:|---|
| `web` (default) | 0 | 0.01 | Smallest file for web and mobile; drops view-dependent SH highlights |
| `balanced` | 1 | 0.005 | Desktop viewers that need basic view-dependent color |
| `quality` | input degree (up to 3) | 0.001 | Maximum fidelity this format supports |

Override a preset with `--sh-degree 0..3` and/or `--opacity-threshold 0..1` (`0` disables opacity pruning). The threshold is applied to linear opacity, `sigmoid(opacity)`.

## Commands

```text
splatsqueeze compress INPUT.ply [-o OUTPUT.compressed.ply] [--preset web|balanced|quality]
                              [--sh-degree 0..3] [--opacity-threshold 0..1]
                              [--device auto|cuda|cpu] [--report PATH] [--overwrite]
splatsqueeze check FILE.compressed.ply
splatsqueeze presets
splatsqueeze --version
```

- Default output: `<input name>.compressed.ply` next to the input.
- Default report: `<output stem>.report.json` next to the output.
- `--device auto` (default) uses CUDA when PyTorch sees a GPU and falls back to CPU on GPU errors. `--device cuda` fails clearly if no GPU is visible; `--device cpu` forces the NumPy path.
- `compress` never replaces an existing output unless you pass `--overwrite`.
- Output is written to a temporary file and atomically renamed, so an interrupted run does not leave a half-written asset.

## What the validation checks

Every `compress` run reads its own output back and checks:

- element and chunk counts, file size, and header layout;
- all decoded values are finite;
- opacity, base color, and log-scale bounds are valid;
- rotations decode to unit quaternions;
- decoded attributes match the filtered source: position RMSE ≤ 1% of scene diagonal, log-scale RMSE ≤ 0.03, color RMSE ≤ 0.01, opacity RMSE ≤ 0.005, mean rotation error ≤ 2 degrees, SH RMSE ≤ 0.10.

`check` runs the structural checks on any SplatSqueeze compressed PLY without needing the original file.

**Validation does not render images.** Review your output in SuperSplat or your engine before shipping; the `web` preset drops higher-order SH and prunes low-opacity splats, which can change fine wisps and highlights.

## Known limitations

- **No visual/reference-image check.** Quality is judged by attribute error, not by pixels.
- **Single file per run.** Batch loops belong in your shell or CI script; there is no folder mode.
- **Input format is strict.** Binary little-endian 3DGS PLY only. ASCII, big-endian, already-compressed PLY, and PLY without full 3DGS attributes are rejected with a clear error. SH degree 0–3 only.
- **Output format is PlayCanvas compressed PLY only.** No SOG, SPZ, `.splat`, or glTF. For pure web delivery, SOG can be smaller; SplatSqueeze v1 targets compressed PLY for repeatable pipeline and engine use.
- **Clamping:** log scales are clamped to [-20, 20], base colors to [0, 1], and SH coefficients to [-4, 4]. Values outside those ranges lose precision.
- **No automatic size target.** Pick a preset or explicit thresholds and inspect the report.
- **Synthetic sample only.** Samples are generated scenes, not real captures. Measure your own scenes before setting client expectations.
- **Environment coverage:** the CPU path, scripts, output format, and an independent gsply read were tested in the build environment. The CUDA fast path and the Docker image were **not run** there (no GPU, no Docker daemon), so verify them on your GPU host; the PyTorch backend was checked against NumPy on CPU only. See `docs/TEST_EVIDENCE.md`.
- **No prebuilt registry image yet.** Build locally with the command above.

## Package layout

```text
Dockerfile              self-contained CUDA 12.8 + PyTorch 2.8.0 image
pyproject.toml          package definition; console script `splatsqueeze`
src/splatsqueeze/       tool code
samples/showroom.ply    synthetic SH3 input (12,280 splats)
samples/expected/       expected web output and its report
scripts/setup.sh        idempotent local venv setup
scripts/smoke_test.sh   idempotent sample check
scripts/docker_smoke_test.sh  build image and run the sample inside it
tools/make_sample.py    regenerates the synthetic sample deterministically
tests/                  unit and CLI tests
docs/                   product spec, launch plan, test evidence
```

## Local install (without Docker)

```sh
bash scripts/setup.sh
bash scripts/smoke_test.sh
.venv/bin/splatsqueeze compress samples/showroom.ply --preset web
```

`setup.sh` uses `nvidia-smi` to choose a CUDA or CPU PyTorch wheel when PyTorch is missing. It is safe to run again. `smoke_test.sh` writes only to a temporary directory and checks all three presets against the expected output size. Run the tests with `.venv/bin/python -m unittest discover -s tests -v`.

## License

Commercial, one-time purchase, one seat per named user. See [`LICENSE.md`](LICENSE.md) (template; have counsel review before selling). Your compute cost (GPU, electricity, cloud) is separate from the license price.
