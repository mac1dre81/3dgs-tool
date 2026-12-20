#!/usr/bin/env bash
# Build the Docker image and run the bundled sample inside it. Requires Docker
# with the NVIDIA Container Toolkit for the --gpus path.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
IMAGE="${IMAGE:-splatsqueeze:1.0.0}"

echo "[docker] building $IMAGE"
docker build -t "$IMAGE" .

GPU_ARGS=()
if docker info 2>/dev/null | grep -qi nvidia; then
  GPU_ARGS=(--gpus all)
  echo "[docker] NVIDIA runtime detected: testing with --gpus all"
else
  echo "[docker] NVIDIA runtime not detected: testing the CPU fallback path only"
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
USER_ARGS=(--user "$(id -u):$(id -g)")

docker run --rm "${GPU_ARGS[@]}" "${USER_ARGS[@]}" -v "$TMP:/data" "$IMAGE" \
  compress /opt/splatsqueeze/samples/showroom.ply \
  -o /data/showroom.compressed.ply --preset web --device auto --report /data/report.json
docker run --rm "${USER_ARGS[@]}" -v "$TMP:/data" "$IMAGE" check /data/showroom.compressed.ply
python3 - "$TMP/report.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
assert r["validation"]["ok"], "validation failed"
assert r["compression"]["ratio"] >= 15.0, r["compression"]
print(f"[docker] OK: device={r['device']['used']} backend={r['device']['backend']} ratio={r['compression']['ratio']}x")
PY
