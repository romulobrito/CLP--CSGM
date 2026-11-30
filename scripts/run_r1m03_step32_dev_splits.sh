#!/usr/bin/env bash
# R1-M03 optional supplement: 10 development train/val splits at step 32.
# Does not overwrite outputs/cross_well_vc/direct_ub/runs/crosswell_step32_*.
# ASCII-only. Run from the repository root.
set -euo pipefail

# Export one consolidated protocol section to the historical PROTOCOL.txt path.
# This records documentation only and does not change benchmarks or parameters.
export_protocol_record() {
  local title="$1"
  local destination="$2"
  local source="docs/EXPERIMENTS.md"
  local temporary=""
  local count="0"
  if [[ ! -f "$source" ]]; then
    echo "protocol source missing: ${source}" >&2
    exit 1
  fi
  count="$(awk -v title="$title" '
    /^#+ / {
      marker = $0
      sub(/^#+ /, "", marker)
      if (marker == title) {
        count += 1
      }
    }
    END { print count + 0 }
  ' "$source")"
  if [[ "$count" -ne 1 ]]; then
    echo "protocol title must occur once, found ${count}: ${title}" >&2
    exit 1
  fi
  temporary="$(mktemp "${destination}.XXXXXX")"
  if ! awk -v title="$title" '
    function heading_text(line, text) {
      text = line
      sub(/^#+ /, "", text)
      return text
    }
    function heading_level(line) {
      if (match(line, /^#+/)) {
        return RLENGTH
      }
      return 0
    }
    /^#+ / && heading_text($0) == title && !capturing {
      capturing = 1
      level = heading_level($0)
      print "# " title
      next
    }
    capturing && /^#+ / && heading_level($0) <= level {
      exit
    }
    capturing {
      body = body $0 "\n"
    }
    END {
      if (!capturing) {
        print "protocol section was not captured: " title > "/dev/stderr"
        exit 1
      }
      sub(/[ \t\n]+$/, "", body)
      if (body == "") {
        print "protocol section is empty: " title > "/dev/stderr"
        exit 1
      }
      printf "%s\n", body
    }
  ' "$source" > "$temporary"; then
    rm -f "$temporary"
    echo "protocol extraction failed: ${title}" >&2
    exit 1
  fi
  if [[ ! -s "$temporary" ]]; then
    rm -f "$temporary"
    echo "protocol record is empty: ${title}" >&2
    exit 1
  fi
  mv "$temporary" "$destination"
}

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export N_SPLITS="${N_SPLITS:-10}"
BASE_DIR="outputs/reviewer_revision/r1m03_step32_dev_splits"
TRAIN="${CLP_CROSS_TRAIN:-data/F02-1,F03-2,F06-1_6logs_30dB.txt}"
TEST="${CLP_CROSS_TEST:-data/F03-4_6logs_30dB.txt}"

if [[ ! -f "$TRAIN" || ! -f "$TEST" ]]; then
  echo "missing F3 files: $TRAIN or $TEST" >&2
  exit 2
fi

mkdir -p "$BASE_DIR"

i=0
while [[ "$i" -lt "$N_SPLITS" ]]; do
  run_id="$(printf "split%02d" "$i")"
  echo "=== $run_id val-split-seed=$i ==="
  python sir_cs_benchmark_multi_well_vc.py \
    --train-path "$TRAIN" \
    --test-path "$TEST" \
    --channels sonic,rhob,ai,vp \
    --target vc \
    --step 32 \
    --rhos 0.05,0.10,0.20 \
    --seeds 7 \
    --val-frac 0.1 \
    --val-split-mode random_per_well \
    --val-split-seed "$i" \
    --run-csgm-m2 \
    --csgm-prior-type ridge \
    --no-lfista \
    --no-plots \
    --no-parity \
    --base-dir "$BASE_DIR" \
    --run-id "$run_id"
  i=$((i + 1))
done

export_protocol_record \
  "Step-32 development split sensitivity (Appendix B.8)" \
  "outputs/reviewer_revision/r1m03_step32_dev_splits/PROTOCOL.txt"

python - <<'PY'
import json
import os
root = "outputs/reviewer_revision/r1m03_step32_dev_splits"
os.makedirs(root, exist_ok=True)
cfg = {
    "step": 32,
    "rhos": [0.05, 0.10, 0.20],
    "omega_seed": 7,
    "val_split_mode": "random_per_well",
    "n_splits": int(os.environ["N_SPLITS"]),
    "methods": ["ridge_prior_csgm", "ae_regression_ub"],
    "channels": ["sonic", "rhob", "ai", "vp"],
}
with open(os.path.join(root, "config_frozen.json"), "w", encoding="utf-8") as handle:
    json.dump(cfg, handle, indent=2)
print("wrote", os.path.join(root, "config_frozen.json"))
PY

python scripts/clp_csgm_r1m03_step32_split_assets.py
echo "R1-M03 split supplement finished."
