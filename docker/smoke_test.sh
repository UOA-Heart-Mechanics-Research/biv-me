#!/usr/bin/env bash
# Smoke test for the biv-me Docker image.
#
# Runs the README demo (patient1) in the container on the GPU as the host user,
# checks the outputs, compares LV/RV volumes with the bundled example models, and
# runs the repo's pytest suite inside the image.
#
# Usage: docker/smoke_test.sh [image]          (default image: biv-me:latest)
# Reference: demo/fitted-models/example (bundled with the repository).
set -euo pipefail

IMAGE="${1:-biv-me:latest}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
REF="$REPO/demo/fitted-models/example"
TOLERANCE=0.02  # max relative difference in LV/RV volume per frame
DATA=""

fail() { echo "FAIL: $*" >&2; [ -n "$DATA" ] && echo "Outputs kept in $DATA" >&2; exit 1; }

docker image inspect "$IMAGE" >/dev/null 2>&1 \
    || fail "image $IMAGE not found. Build it with: docker build -t $IMAGE ."
[ -d "$REF/patient1" ] || fail "no reference models at $REF/patient1."

DATA="$(mktemp -d)"
RUN=(docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$DATA:/data")

echo "== Demo run (outputs in $DATA)"
"${RUN[@]}" "$IMAGE" demo || fail "demo run exited non-zero"

GP="$DATA/guidepoints/test-run/patient1"
MODELS="$DATA/fitted-models/test-run/patient1"
n_gp=$(find "$GP" -name 'GPFile_*.txt' 2>/dev/null | wc -l)
n_models=$(find "$MODELS" -maxdepth 1 -name 'patient1_model_frame_*.txt' 2>/dev/null | wc -l)
n_html=$(find "$MODELS/html" -name '*.html' 2>/dev/null | wc -l)
[ "$n_gp" -gt 0 ] || fail "no GPFiles in $GP"
[ "$n_models" -eq "$n_gp" ] || fail "$n_models models for $n_gp GPFiles"
[ "$n_html" -gt 0 ] || fail "no html plots in $MODELS/html"
[ "$(stat -c %u "$MODELS")" = "$(id -u)" ] || fail "outputs are not owned by the host user"
echo "OK: $n_gp GPFiles, $n_models models, $n_html html plots, owned by $(id -un)"

echo "== Volumes vs native reference"
"${RUN[@]}" -v "$REF:/ref:ro" "$IMAGE" sh -c '
    python analysis/compute_volume.py -mdir /data/fitted-models/test-run -o /data/analysis/volumes &&
    python analysis/compute_volume.py -mdir /ref -o /data/analysis/ref-volumes' \
    || fail "compute_volume.py exited non-zero"

python3 -I - "$DATA/analysis/volumes/lvrv_volumes.csv" "$DATA/analysis/ref-volumes/lvrv_volumes.csv" "$TOLERANCE" <<'EOF' \
    || fail "volumes differ from the reference run"
import csv, sys
new_path, ref_path, tol = sys.argv[1], sys.argv[2], float(sys.argv[3])
def load(path):
    with open(path) as f:
        return {(r['name'], r['frame']): r for r in csv.DictReader(f)}
new, ref = load(new_path), load(ref_path)
if not new or set(new) != set(ref):
    sys.exit(f"frames differ: {len(new)} new vs {len(ref)} reference")
worst = 0.0
for key in sorted(ref):
    for col in ('lv_vol', 'rv_vol'):
        a, b = float(new[key][col]), float(ref[key][col])
        diff = abs(a - b) / b
        worst = max(worst, diff)
        if diff > tol:
            sys.exit(f"{key} {col}: {a} vs reference {b} ({diff:.1%})")
print(f"OK: {len(ref)} frames, worst LV/RV volume difference {worst:.2%}")
EOF

echo "== pytest inside the image"
docker run --rm --gpus all "$IMAGE" sh -c 'cd /opt/biv-me && python -m pytest -q -p no:cacheprovider' \
    || fail "pytest failed inside the image"

rm -rf "$DATA"
echo "PASS"
