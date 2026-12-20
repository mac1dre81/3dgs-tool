#!/usr/bin/env bash
# Idempotent end-to-end check on the bundled sample. Writes only to a temp dir.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ -x ".venv/bin/splatsqueeze" ] && [ "${SPLATSQUEEZE_USE_VENV:-1}" = "1" ]; then
  BIN=(".venv/bin/splatsqueeze")
elif command -v splatsqueeze >/dev/null 2>&1; then
  BIN=("splatsqueeze")
else
  echo "splatsqueeze not found. Run scripts/setup.sh first, or use the Docker image." >&2
  exit 1
fi

if [ -x ".venv/bin/python" ]; then
  PY=(".venv/bin/python")
else
  PY=("python3")
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "[smoke] binary: ${BIN[*]}"
"${BIN[@]}" check samples/expected/showroom.compressed.ply > "$TMP/expected.check"
grep -q "Result  : OK" "$TMP/expected.check"

for preset in web balanced quality; do
  "${BIN[@]}" compress samples/showroom.ply \
    -o "$TMP/showroom.$preset.compressed.ply" \
    --preset "$preset" --device cpu --overwrite \
    --report "$TMP/showroom.$preset.report.json" > "$TMP/$preset.log"
  "${BIN[@]}" check "$TMP/showroom.$preset.compressed.ply" > "$TMP/$preset.check"
  grep -q "Result  : OK" "$TMP/$preset.check"
  echo "[smoke] $preset: $(grep 'Size    :' "$TMP/$preset.log")"
done

"${PY[@]}" - "$TMP" "$ROOT" <<'PY'
import json
import sys
from pathlib import Path

tmp = Path(sys.argv[1])
root = Path(sys.argv[2])
expected = root / "samples" / "expected" / "showroom.compressed.ply"

web = tmp / "showroom.web.compressed.ply"
assert web.stat().st_size == expected.stat().st_size, (
    f"web output size {web.stat().st_size} != expected {expected.stat().st_size}"
)
minimum = {"web": 15.0, "balanced": 9.0, "quality": 3.8}
for preset, floor in minimum.items():
    report = json.loads((tmp / f"showroom.{preset}.report.json").read_text())
    assert report["validation"]["ok"], f"{preset}: validation failed"
    assert report["output"]["sh_degree"] == {"web": 0, "balanced": 1, "quality": 3}[preset]
    assert report["compression"]["ratio"] >= floor, f"{preset}: ratio {report['compression']['ratio']} < {floor}"
    assert report["pruning"]["removed_total"] > 0
print("[smoke] OK: sample compressed, decoded, and validated with all three presets")
PY
