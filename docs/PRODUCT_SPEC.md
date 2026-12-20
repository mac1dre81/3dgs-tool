# SplatSqueeze — Product Specification (v1.0.0)

## 1. Name and one-line pitch

**SplatSqueeze** — "Turn a 3DGS `.ply` into a smaller, ready-to-load compressed `.ply` with one command."

In the buyer's words: *"I have a 3DGS PLY from a scan or a training run. I need a smaller file that opens in SuperSplat or the PlayCanvas engine, without building a pipeline. SplatSqueeze gives me the compressed asset and a pass/fail report in one command, on my own GPU."*

## 2. Chosen tool and rationale (Step 1)

**Chosen: SplatSqueeze — a one-command compressor that converts an uncompressed 3DGS `.ply` (INRIA/graphdeco layout, binary little-endian, SH degree 0–3) into a PlayCanvas compressed `.ply` (`.compressed.ply`: 256-splat chunks, 18-float chunk bounds, four `uint32` words per splat, optional 8-bit higher-order SH), plus a JSON validation report.** It wins on all five criteria: the input and output are exact, common formats; the output format is defined and already decoded by the PlayCanvas engine, written by PlayCanvas `splat-transform`, and read by `gsply`; the buyer is a technical artist or pipeline engineer who already owns 3DGS PLYs and ships them to web or engine runtimes; sorting and chunk quantization of millions of splats is a real GPU workload (with a tested CPU fallback); and after one command the buyer has a usable asset, a machine-readable report, and a clear exit code. The core ideas (opacity pruning, SH culling, attribute quantization) follow published 3DGS compression work (graphdeco-inria/reduced-3dgs), while the implementation here uses opacity pruning, global SH truncation, Morton sorting, and PlayCanvas chunk scalar quantization rather than reduced-3dgs's k-means vector quantization. **Rejected candidate 1 — mesh-to-splat (`mesh2splat` / `mesh2gs`, `.glb` → 3DGS `.ply`):** the conversion is technically validated (EA reports under 0.5 ms per mesh) and has a clear game-studio buyer, but the core is research C++/CUDA plus Blender tooling that must be compiled per CUDA/GPU stack, has no stable packaged CLI, and could not be compiled or tested in the available build environment (no GPU, 2 vCPUs, 3.8 GB RAM); output quality also depends heavily on mesh density and baking choices that need visual review. **Rejected candidate 2 — multi-view capture to 3DGS (images → trained `.ply` with COLMAP + 3DGS/gsplat):** the I/O and technical validation are clear, but a production scene takes about three hours on an RTX 4090, needs COLMAP and large VRAM, and has many failure modes; it is not a one-click tool and could not be tested here.**

### Candidate comparison

| Candidate | Clear input/output | Existing technical validation | Clear buyer | Real GPU benefit | First action gives usable asset | Verdict |
|---|---|---|---|---|---|---|
| **SplatSqueeze** (3DGS PLY → compressed PLY) | Yes: 3DGS `.ply` → PlayCanvas `.compressed.ply` + report | Yes: format in PlayCanvas engine / splat-transform / gsply; compression methods in reduced-3dgs | Yes: technical artist / pipeline TD at game or archviz studio, 3DGS freelancer | Yes: sorting, chunk bounds, packing for millions of splats; CPU fallback tested | Yes: one command, validated output, opens in SuperSplat/PlayCanvas | **Chosen** |
| Mesh-to-splat (`.glb`/mesh → 3DGS `.ply`) | Yes | Yes: EA mesh2splat, mesh2gs | Yes: game studios with high-poly props | Yes: CUDA mesh sampling | Partly: needs tuning and visual checks | Rejected: fragile research build, could not compile/test here |
| Multi-view training (images → 3DGS `.ply`) | Yes, but multi-step | Yes: original 3DGS, gsplat | Yes: capture studios | Yes: hours of training | No: long setup, 3-hour run, COLMAP | Rejected: too heavy, many failure modes, not testable here |

## 3. Target buyer and today's alternative

**Buyer:** a technical artist, pipeline TD, or founder at a 2–50 person game studio or architectural-visualization team. They already have 3DGS PLY files from Polycam, Postshot, Scaniverse, or their own training runs. They need compact assets for web demos, engine imports, or client delivery, and they process more than one scene per week.

**What they do today instead:**

1. **SuperSplat editor (free, browser):** drag one PLY in, clean it, export `.compressed.ply` by hand. This works for one scene, but it is manual, one file at a time, and hard to put in a repeatable pipeline.
2. **PlayCanvas `splat-transform` CLI (free):** a capable open-source converter for compressed PLY and SOG. It requires assembling flags and commands per scene, and it does not ship as a pinned Docker image with a fixed preset and a pass/fail validation report.
3. **A custom script or a freelancer:** about $30/hour to glue libraries together, with maintenance when GPU stacks or formats change.

SplatSqueeze's narrow advantage is repeatability: fixed presets, one command, strict input checks, atomic output, a JSON report with attribute error, exit codes for CI, and a pinned CUDA runtime. **Honest limitation of the wedge:** for a single one-off export, free SuperSplat is adequate, and SOG output is smaller for pure web delivery; SplatSqueeze v1 sells to buyers who want repeatable compressed-PLY exports on their own hardware.

## 4. The "first 5 minutes" experience

1. Buyer installs Docker with the NVIDIA Container Toolkit (one-time setup on their GPU host). No Python, PyTorch, CUDA toolkit, or pip work is needed.
2. Buyer unpacks the package and builds the image: `docker build -t splatsqueeze:1.0.0 .` (one command; downloads the public PyTorch 2.8.0 + CUDA 12.8 runtime base, about 4.3 GB compressed; no build-environment account or token is needed).
3. Buyer runs the bundled sample:
   ```sh
   docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD:/data" \
     splatsqueeze:1.0.0 compress /opt/splatsqueeze/samples/showroom.ply \
     -o /data/showroom.compressed.ply --preset web
   ```
4. The console shows 16.28x smaller (93.86% reduction), validation OK, and the report path. The buyer drops `/data/showroom.compressed.ply` into SuperSplat or the PlayCanvas engine.
5. Buyer runs the same command on their own file: `compress /data/my_scene.ply -o /data/my_scene.compressed.ply --preset web`. They get the asset plus `/data/my_scene.compressed.report.json`, and exit code 0 only when validation passes.

No manual is needed for a normal run: one input path, one output path, one preset.

## 5. Runtime requirements

| Item | Requirement |
|---|---|
| OS / CPU | Linux x86_64 (Ubuntu 22.04+ expected). Windows 11 with WSL2 GPU passthrough is expected to work but is **unverified**. |
| Container runtime | Docker 24+ with NVIDIA Container Toolkit for GPU mode. CPU fallback needs Docker only. |
| GPU | NVIDIA Turing or newer (compute capability 7.5+), for example RTX 2060 / 3060 / 4060 / 4090. The image uses CUDA 12.8 and PyTorch 2.8.0, which support Blackwell (RTX 50 series) on a new enough driver. Without `--gpus all` or a driver, the tool falls back to CPU. CUDA execution is packaged but unverified in the build environment; the CPU fallback is verified. |
| Driver | NVIDIA Linux driver ≥ 570 for the CUDA 12.8 base (vendor requirement, **unverified on this build host**). |
| VRAM | 8 GB minimum; 16 GB recommended for 4M+ splat scenes. (Estimate from measured CPU memory use; no CUDA GPU was available to measure it.) |
| System RAM | 16 GB minimum for scenes up to about 4M splats; 32 GB recommended for 16M-splat SH3 scenes. Measured: 1.29 GB peak RSS for a 1M-splat SH3 quality export on the CPU path. Larger figures are projections from measured memory use. |
| Disk | About 10 GB free for the Docker image (4.29 GB compressed base; unpacked image is larger) plus working space. Input plus intermediate data needs roughly 2–4× the input file size at peak; output is much smaller than input. |
| CUDA | CUDA 12.8 runtime and cuDNN 9 inside the image. The buyer does not install a CUDA toolkit. |
| Local Python path (optional) | Python 3.10–3.12, `numpy>=1.24`, and `torch>=2.4` only for GPU acceleration. CPU mode works with NumPy alone. |

## 6. What is pre-configured

- **Dependencies:** PyTorch 2.8.0 + CUDA 12.8 runtime + NumPy in the Docker image, installed from public sources. No host Python setup.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                
- **Sample assets:** `samples/showroom.ply` (12,280 splats, SH degree 3, 3.05 MB) and `samples/expected/showroom.compressed.ply` (187,185 bytes, SH degree 0) with its report.
- **Presets:** `web` (SH 0, opacity ≥ 0.01), `balanced` (SH 1, opacity ≥ 0.005), `quality` (input SH degree up to 3, opacity ≥ 0.001). Presets can be overridden with `--sh-degree` and `--opacity-threshold`.
- **Output validation:** every `compress` run decodes its own output, checks layout, finite values, bounds, opacity/color/scale ranges, normalized rotations, and compares decoded attributes with the source. `check` validates any compressed PLY without the source. Exit codes: 0 = OK, 1 = validation failed, 2 = bad input or runtime error.
- **Safe output handling:** output is written to a temp file and atomically renamed; an existing output is never replaced without `--overwrite`.
- **Device handling:** `--device auto` uses CUDA when available and falls back to CPU; explicit `--device cuda` fails clearly if no GPU is visible.
- **Setup and smoke scripts:** `scripts/setup.sh` (idempotent local venv setup), `scripts/smoke_test.sh` (idempotent sample check), `scripts/docker_smoke_test.sh` (builds the image and runs the sample inside it).
- **Sample generator:** `tools/make_sample.py` recreates the synthetic sample deterministically.

## 7. Explicitly out of scope for v1

- Training 3DGS from images or video, COLMAP, camera poses, or mesh-to-splat conversion.
- Output formats other than PlayCanvas compressed PLY: no SOG, SPZ, `.splat`, `.ksplat`, or glTF output.
- Rendered reference images or perceptual/visual quality scoring. Validation measures structure and attribute error only.
- Cleaning, editing, cropping, or merging splat scenes.
- Automatic "hit a target file size" search. The buyer chooses a preset or explicit thresholds.
- Batch folder processing, a GUI, a hosted API, or a real-time viewer.
- Windows-native (non-WSL), macOS, or CPU-only ARM hosts.
- A public registry image: this build environment has no Docker daemon or registry credentials, so the package ships the Dockerfile and a local build command only. See test evidence.

## 8. Pricing model

**$149 USD one-time per seat**, including 1.0.x updates. No subscription, no per-file fee, no cloud processing.

Justification: a freelancer at the stated $30/hour market rate bills $120–$240 for 4–8 hours of pipeline setup, and a single property scan sells for $300–$800. One avoided manual export/cleanup cycle per week, or one pipeline setup, recovers the price. The buyer's compute cost (their GPU, electricity, or rented GPU time) is **separate** from this price and is not included.

## 9. Platform independence statement

The buyer runs SplatSqueeze with only Docker, an NVIDIA driver for GPU mode, and the input files on their own x86_64 Linux machine; no Kaggle, Brev, or other build-environment account, token, or service is needed at runtime.

## 10. Kill criterion (defined before launch)

Stop the project if, within **5 business days** of putting the tool in front of **20 targeted 3DGS users or teams**, **fewer than 3 people say they would pay $149 for it after running their own PLY** or place a pre-order. Secondary criterion: stop if fewer than 4 of the first 5 trial users who accept help succeed in producing a validated output in under 10 minutes without help (that is, 2 or more fail).
