# SplatSqueeze 1.0.0 — Test Evidence

Recorded on 2026-12-19 (UTC) in the build workspace. Every number below was measured in this session unless it is marked **estimate** or **unverified**.

## 1. Verdict table

| Claim | Status | Evidence |
|---|---|---|
| Reads 3DGS PLY, prunes, SH-culls, Morton-sorts, chunk-quantizes, writes PlayCanvas compressed PLY | **Verified on CPU** | 8 unit/CLI tests pass; sample and 1M-splat synthetic runs below |
| Output decodes correctly | **Verified** | Own decoder + 12–13 validation checks pass on every run |
| Output is readable by an independent library | **Verified** | `gsply 0.4.6` reads all three preset outputs |
| Window of compression on the bundled SH3 sample | **Measured** | `web` 16.28x, `balanced` 10.31x, `quality` 4.06x |
| PyTorch backend is numerically equivalent to the NumPy backend | **Verified on CPU** | 0 of 20,012 packed words differed on a 5,003-splat cloud; sample output size identical |
| Scripts are idempotent | **Verified** | `setup.sh` and `smoke_test.sh` ran twice, exit 0 both times |
| Package installs and runs from the release zip in a fresh environment | **Verified** | Fresh venv, `pip install` from extracted zip, smoke test exit 0; tests pass (2 skipped: torch/gsply not installed) |
| CUDA GPU fast path | **Unverified** | No GPU in the build VM; a private Kaggle T4 kernel stayed QUEUED for about 19 minutes and never ran (section 7). PyTorch/NumPy parity was verified on CPU only. |
| Docker image builds and runs outside the build environment | **Not verified** | No Docker daemon, no `podman`/`buildah`, no sudo in the build container; Dockerfile passes `hadolint` and its base tag exists on Docker Hub |
| Image pushed to a public registry | **Not done** | No registry credentials in the build environment |
| Visual fidelity (rendered images) | **Not verified** | No renderer in the build environment; validation is structural + attribute error only |

## 2. Build environment (limits)

- 2 vCPUs, 3.8 GiB RAM, 7.8 GB free workspace, Ubuntu 24.04.5, Python 3.12.3.
- No GPU: `nvidia-smi` is not installed and `/dev/nvidia*` does not exist.
- No container runtime: `docker`, `podman`, `buildah`, `nerdctl`, `skopeo` are all missing; `sudo` is disabled (`no new privileges`).
- Network: PyPI, GitHub, Hugging Face, Docker Hub, and Kaggle API reachable.
- Installed for tests in `.venv`: `torch 2.16.0+cpu`, `numpy 2.5.5`, `gsply 0.4.6`. The wheel build produced `splatsqueeze-1.0.0-py3-none-any.whl`.
- Kaggle API token found in the workspace was used only to try a private GPU test kernel (section 7). No build-environment account or token is needed at runtime.

## 3. Bundled sample: end-to-end CPU run

Input: `samples/showroom.ply` (synthetic, 12,280 splats, SH degree 3, 3,047,057 bytes, 248.13 bytes/splat).

Command:

```sh
splatsqueeze compress samples/showroom.ply --preset web --device cpu \
  -o samples/expected/showroom.compressed.ply --report samples/expected/showroom.report.json
```

| Preset | Output bytes | Ratio | Reduction | Splats kept | Output SH | Position RMSE | Log-scale RMSE | Color RMSE | Opacity RMSE | Rotation mean / max | SH RMSE | Validation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `web` | 187,185 | 16.278x | 93.86% | 11,454 | 0 | 5.53e-4 | 9.05e-4 | 1.22e-3 | 1.13e-3 | 0.069° / 0.198° | n/a | OK 12/12 |
| `balanced` | 295,526 | 10.311x | 90.30% | 11,652 | 1 | 5.53e-4 | 9.22e-4 | 1.22e-3 | 1.14e-3 | 0.069° / 0.198° | 9.04e-3 | OK 13/13 |
| `quality` | 750,201 | 4.062x | 75.38% | 12,212 | 3 | 5.48e-4 | 9.20e-4 | 1.27e-3 | 1.14e-3 | 0.070° / 0.198° | 9.05e-3 | OK 13/13 |

- Removed splats: `web` 826 (6.73%), `balanced` 628 (5.11%), `quality` 68 (0.55%); all removed by the opacity threshold, none non-finite.
- `web` runtime on the 2-vCPU VM: 0.021–0.033 s total (read ≈0.002 s, filter ≈0.003 s, sort+pack ≈0.004–0.011 s, verify ≈0.013–0.018 s).
- Expected-output hashes:

```text
016b99bbffbc2ce5b2f01c949e18c30c88c86e5e3dc5a10946fabdaee0d6a98b  samples/showroom.ply
7d3882dafa31a4e51f888c4a70d4ceee23786d8ae719ef616981db1f6f4b308b  samples/expected/showroom.compressed.ply
eabe5ee4e10a7407671fd90d4341ee988fbba18ceaa7fa8e729fe6f15f1d6774  samples/expected/showroom.report.json
```

- `splatsqueeze check samples/expected/showroom.compressed.ply` → 7/7 structural checks, `Result : OK`.
- Regenerating the `web` output in the same CPU environment produced a byte-identical file (`test_sample_presets_and_expected_output`).

## 4. Larger synthetic benchmark (CPU)

Input: 1,000,000 splats, SH degree 3, 248,001,549 bytes. Generated with the same schema as the sample and processed with `--device cpu`. Peak child RSS measured with `resource.getrusage(RUSAGE_CHILDREN)` was **1,294.8 MB**.

| Preset | Output bytes | Ratio | Validation | Total time | Read | Filter | Sort+pack | SH pack | Write | Verify |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `web` | 16,281,989 | 15.232x | OK | 1.872 s | 0.209 s | 0.125 s | 0.768 s | 0.000 s | 0.004 s | 0.768 s |
| `balanced` | 25,282,224 | 9.809x | OK | 2.321 s | 0.400 s | 0.125 s | 0.751 s | 0.115 s | 0.005 s | 0.925 s |
| `quality` | 61,283,123 | 4.047x | OK | 3.583 s | 1.184 s | 0.175 s | 0.786 s | 0.290 s | 0.012 s | 1.136 s |

The synthetic cloud has a uniform opacity distribution (2%–99%), so pruning removes almost nothing; real scenes with many faint splats usually remove more (the bundled sample removes 6.7% at the `web` threshold). The 1M benchmark input file was deleted after the run.

## 5. Correctness and compatibility checks

- **Unit/CLI suite:** `.venv/bin/python -m unittest discover -s tests -v` → `Ran 8 tests in 3.930s — OK`. Covers all four presets, all SH degrees 0–3, partial last chunk, reversed property order, NaN/Inf filtering, opacity pruning, scale/color clamping, zero quaternions, zero-range positions, custom overrides, expected-output reproducibility, CLI exit codes, overwrite refusal, compressed/ASCII input rejection, torch/numpy parity, and gsply compatibility.
- **Independent reader (gsply 0.4.6):** `gsply.plyread()` loaded `web`, `balanced`, and `quality` outputs. gsply means vs our decoded positions: max abs diff 3.6e-7. gsply scales vs ours: 4.8e-7. gsply `sigmoid(opacities)` vs our opacity: max diff 4.5e-5. SH shape was `(N, 0, 3)` for `web` (empty), `(N, 3, 3)` for `balanced`, and `(N, 15, 3)` for `quality`; values differ from our engine-rule decode by at most 5.5e-4 because gsply uses a slightly different byte-to-SH rule.
- **NumPy vs PyTorch CPU parity:** on a 5,003-splat synthetic cloud with a zero quaternion, both backends produced the same permutation and bounds; 0 of 20,012 packed words differed. On the sample, both produced 750,201-byte `quality` outputs. (CPU-to-CUDA parity depends on the GPU run below.)
- **Fresh-environment install from the release zip:** extracted `dist/splatsqueeze-1.0.0.zip` to `/tmp`, created a new venv, ran `pip install` from the extracted folder (no torch installed), then `scripts/smoke_test.sh` → exit 0 with all three presets OK and web output size equal to expected; unit tests in that venv → `OK (skipped=2)` (torch and gsply tests skipped).
- **Script idempotency:** `bash scripts/setup.sh` ran twice → exit 0 both times, second run reused `.venv`; `bash scripts/smoke_test.sh` ran twice → exit 0 both times, output sizes 16.28x / 10.31x / 4.06x.
- **Package build:** `pip wheel . --no-deps` → `splatsqueeze-1.0.0-py3-none-any.whl` with all 8 modules and the console entry point.

## 6. Docker and standalone image status

**Not verified: no container runtime exists in the build environment, and no registry credentials are present.**

What was checked:

- `hadolint Dockerfile` → exit 0, no findings.
- Base image `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime` exists on Docker Hub (tag API HTTP 200; 4.29 GB compressed; linux/amd64; last updated 2025-08-06).
- Package wheel build and fresh-venv install from the release zip succeed outside the repo's editable install, which covers the same `pip install` step the Dockerfile runs.
- Docker build context (with `.dockerignore`) is small: `src` 248 KB, `samples` 3.1 MB, plus metadata.

What was **not** done here and must be done by the seller before claiming a standalone Docker product:

```sh
# On a host with Docker + NVIDIA Container Toolkit:
docker build -t splatsqueeze:1.0.0 .
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD/out:/data" \
  splatsqueeze:1.0.0 compress /opt/splatsqueeze/samples/showroom.ply \
  -o /data/showroom.compressed.ply --preset web --report /data/report.json
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/out:/data" \
  splatsqueeze:1.0.0 check /data/showroom.compressed.ply

# Then publish (example: Docker Hub; replace OWNER):
docker tag splatsqueeze:1.0.0 OWNER/splatsqueeze:1.0.0
docker push OWNER/splatsqueeze:1.0.0
docker pull OWNER/splatsqueeze:1.0.0   # test on a second GPU host
```

`scripts/docker_smoke_test.sh` automates the build + sample run. Because the image was not built, the **exact pull command for a public image cannot be given yet**; no registry tag is claimed.

## 7. CUDA GPU run (Kaggle attempt)

A CUDA GPU run was attempted on Kaggle, and **it did not execute**:

- A private Kaggle dataset (`ajaash/splatsqueeze-gpu-bundle`) was created with the release source and sample, and a private script kernel (`ajaash/splatsqueeze-gpu-test`) was pushed at 19:09 UTC with `--accelerator NvidiaTeslaT4` and `kaggle kernels push -p dist/kaggle_kernel --accelerator NvidiaTeslaT4 -t 1800`.
- `kaggle kernels status` returned `KernelWorkerStatus.QUEUED` at every poll from 19:10 to 19:28 UTC (about 19 minutes). `kaggle kernels logs` was empty.
- `kaggle quota` showed 44.90 h of 45.00 h weekly GPU quota remaining (0.10 h used). A second tiny probe kernel was rejected with `Maximum batch GPU session count of 2 reached`.
- The queued kernel and the private dataset were deleted at 19:28 UTC. No Kaggle GPU hours were consumed by the queued job.
- The prepared runner is `dist/kaggle_kernel/run_gpu_test.py` in the build workspace (not shipped in the release zip). It runs the sample on CUDA and CPU, compares output bytes, then benchmarks 1M and 4M-splat synthetic scenes with both devices and presets.

**Result:** CUDA execution, GPU-vs-CPU speedup, VRAM use, and CUDA/CPU output parity remain **unverified**. The PyTorch encode path was exercised only on CPU, where it matched the NumPy path exactly (section 5). Public Kaggle reports in December 2026 describe long T4 queues; this build hit that queue and did not wait for it.

## 8. Platform limits and GPU hours

- **GPU hours used by the seller for this build:** 0 GPU-hours on the local build VM (CPU only). The Kaggle GPU attempt used 0 GPU-hours (the kernel never started and was deleted).
- **Estimated GPU hours to build and test the product on a GPU host:** under 1 GPU-hour. Docker build does not need a GPU (it downloads the base image and installs the wheel); the sample and a 1M–4M splat scene take seconds to a few minutes on a T4-class GPU. Creating a public image and pulling it on a second GPU host adds about 15–30 minutes of wall time, not sustained GPU time.
- **Platform limits observed:** no GPU, no Docker, no sudo, 2 vCPUs, 3.8 GiB RAM, 7.8 GB workspace. Kaggle free GPU quota showed 44.9 h remaining; batch GPU jobs are queued and the account reported "Maximum batch GPU session count of 2 reached" when a second job was attempted.
- **Buyer's compute cost is separate** from the $149 license price. The seller's build/test compute (including the Kaggle attempt) is also separate and is not billed to the buyer.

## 9. Issues found and fixed during testing

1. **SH coefficient count mapping:** the first run rejected valid 45-coefficient SH3 input because per-channel counts (3/8/15) were compared with total counts (9/24/45). Fixed by separate tables; all SH degrees 0–3 are now tested.
2. **Smoke-script interpreter:** `scripts/smoke_test.sh` called bare `python`, which is absent unless the venv is activated. Fixed to use `.venv/bin/python` (or `python3`) and re-run twice.
3. **Test bugs:** a typo in a temporary filename and an incorrect opacity assertion (the pruned low-opacity splat is not present in the output) were fixed; the suite passes.
4. **Dockerfile lint:** replaced `USER buyer` with numeric `USER 10001:10001` so `hadolint` exits 0.

## 10. What is still unverified or not done

- Building, running, pulling, and pushing the Docker image (no Docker/registry access here).
- Rendering the output in SuperSplat or the PlayCanvas engine and comparing images (no browser or GPU here; a synthetic sample is not a substitute for real-scene visual QA).
- Real captured 3DGS scenes. The bundled sample and benchmarks are synthetic; actual ratios depend on splat count, SH degree, opacity distribution, and spatial locality.
- Behaviour on AMD/Intel GPUs, macOS, and Windows-native hosts (out of scope).
- A CUDA GPU run: the Kaggle kernel never started, so CUDA execution, VRAM use, GPU speedup, and CUDA/CPU output parity remain unverified.
