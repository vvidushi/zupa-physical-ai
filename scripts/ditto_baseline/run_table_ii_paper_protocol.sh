#!/usr/bin/env bash
set -euo pipefail

# Table II with the paper's protocol: per-timestep metric + merged tennisball_cup.
# Same layout as run_table_ii.sh; results go to runs/ditto/<id>_paper_protocol/.
# Smoke test on one task: DITTO_ONLY_TASKS=tennisball_cup bash ditto_baseline/run_table_ii_paper_protocol.sh

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM="$ROOT/data/raw/ditto_upstream"
ENV_NAME="${DITTO_ENV_NAME:-ditto-repro}"
RUN_ID="${DITTO_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}_paper_protocol"
RUN_DIR="$ROOT/runs/ditto/$RUN_ID"

[[ -d "$UPSTREAM/.git" ]] || { echo 'Run setup_linux.sh first.' >&2; exit 1; }
[[ -d "$UPSTREAM/demonstrations" ]] || { echo 'Run download_data.sh first.' >&2; exit 1; }
command -v conda >/dev/null || { echo 'Conda is required.' >&2; exit 1; }
mkdir -p "$RUN_DIR"

git -C "$UPSTREAM" rev-parse HEAD > "$RUN_DIR/ditto_commit.txt"
conda run -n "$ENV_NAME" python --version > "$RUN_DIR/python_version.txt" 2>&1
conda run -n "$ENV_NAME" python -m pip freeze > "$RUN_DIR/pip_freeze.txt"
nvidia-smi > "$RUN_DIR/gpu.txt"

cd "$UPSTREAM"
DITTO_UPSTREAM="$UPSTREAM" conda run --no-capture-output -n "$ENV_NAME" python \
  "$ROOT/ditto_baseline/evaluate_paper_protocol.py" \
  --base-path "$UPSTREAM/demonstrations" \
  --output-dir "$RUN_DIR/results" \
  --logging-file "$RUN_DIR/evaluation.log" \
  2>&1 | tee "$RUN_DIR/console.log"

[[ -s "$RUN_DIR/results/all_results.yaml" ]] || {
  echo 'No Table II result file was produced. Inspect evaluation.log.' >&2
  exit 1
}
conda run -n "$ENV_NAME" python "$ROOT/ditto_baseline/summarize_results.py" \
  "$RUN_DIR/results/all_results.yaml" --output "$RUN_DIR/summary.json"
echo "Run artifacts: $RUN_DIR"
