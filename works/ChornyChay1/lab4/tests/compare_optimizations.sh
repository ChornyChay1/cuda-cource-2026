#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
work="$PWD/build/optimization-comparison"
results="$work/results"
mkdir -p "$results"
archive="$PWD/build/optimization-comparison.tar.gz"

# Keep partial logs even if a test or profiler fails.
trap 'tar -czf "$archive" -C "$results" .; echo "Results: $archive"' EXIT

{
  git rev-parse HEAD
  nvidia-smi
  nvcc --version
  ncu --version
} > "$results/environment.txt" 2>&1

for variant in baseline fused shared; do
  split=OFF
  shared=OFF
  if [[ "$variant" == baseline ]]; then split=ON; fi
  if [[ "$variant" == shared ]]; then shared=ON; fi
  cmake -S . -B "$work/$variant" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-75}" \
    -DCMAKE_CUDA_FLAGS= \
    -DLAB4_SPLIT_LOSS="$split" -DLAB4_SHARED_GRAD="$shared"
  cmake --build "$work/$variant" --parallel
  python3 tests/check.py "$work/$variant/submission" \
    2>&1 | tee "$results/check-$variant.txt"
done

# Equal inputs and initial weights for all variants.
for count in 32 257; do
  python3 tests/make_data.py "$work/data-$count" --train-count "$count"
  for variant in baseline fused shared; do
    binary="$work/$variant/submission"
    name="$variant-$count"
    "$binary" --mode step --input "$work/data-$count/train.txt" \
      --output "$results/trace-$name.txt" --seed 42 --lr 0.03
    # Capture the entire step; no NVTX or kernel-name filter.
    ncu --set full --force-overwrite --export "$work/$name" --page details \
      "$binary" --mode step --input "$work/data-$count/train.txt" \
      --output "$work/profile-trace-$name.txt" --seed 42 --lr 0.03 \
      > "$results/profile-$name.txt" 2>&1
    grep -q 'Duration' "$results/profile-$name.txt"
    # New Nsight Compute versions may export compressed .ncu-repz reports.
    report=$(sed -n 's/^==PROF== Report: //p' "$results/profile-$name.txt" | tail -n 1)
    if [[ ! -f "$report" ]]; then
      report="$work/$name.ncu-rep"
      if [[ ! -f "$report" ]]; then report="$work/$name.ncu-repz"; fi
    fi
    # The text profile is sufficient for comparison if raw export fails.
    if ! ncu --import "$report" --page raw --csv \
      > "$results/raw-$name.csv" 2>&1; then
      echo "Raw export failed for $name; keeping text profile" >&2
    fi
    echo "Profile $name: OK"
  done
done

python3 - "$results" <<'PY' | tee "$results/trace-comparison.txt"
import sys
from pathlib import Path

import numpy as np

directory = Path(sys.argv[1])
for count in (32, 257):
    reference = [
        np.fromstring(row, sep=" ")
        for row in (directory / f"trace-baseline-{count}.txt").read_text().splitlines()
    ]
    for variant in ("fused", "shared"):
        actual = [
            np.fromstring(row, sep=" ")
            for row in (directory / f"trace-{variant}-{count}.txt").read_text().splitlines()
        ]
        assert len(reference) == len(actual) == 5
        for label, expected, observed in zip(
            ("initial", "prediction", "loss", "gradient", "updated"), reference, actual
        ):
            np.testing.assert_allclose(observed, expected, atol=3e-6, rtol=3e-6)
            print(count, variant, label, "max error =", np.max(abs(observed - expected)))
PY

# Measure steady training without profiler replay; alternate execution order.
python3 tests/make_data.py "$work/benchmark-data" --train-count 2049
for batch in 32 64 128; do
  for repeat in 1 2 3; do
    if [[ "$repeat" == 2 ]]; then
      variants=(shared fused baseline)
    elif [[ "$repeat" == 3 ]]; then
      variants=(fused baseline shared)
    else
      variants=(baseline shared fused)
    fi
    for variant in "${variants[@]}"; do
      name="$variant-$batch-$repeat"
      "$work/$variant/submission" --mode train \
        --input "$work/benchmark-data/train.txt" --output "$work/$name.ckpt" \
        --batch "$batch" --epochs 31 --seed 42 --lr 0.1 --loss-copy epoch \
        > "$results/timing-$name.txt"
      echo "Timing $name: OK"
    done
  done
done

python3 - "$results" <<'PY' | tee "$results/timing-summary.txt"
import re
import statistics
import sys
from pathlib import Path

directory = Path(sys.argv[1])
print("batch baseline_us fused_us shared_us fusion_speedup shared_speedup")
for batch in (32, 64, 128):
    medians = []
    for variant in ("baseline", "fused", "shared"):
        times = []
        for repeat in (1, 2, 3):
            log = (directory / f"timing-{variant}-{batch}-{repeat}.txt").read_text()
            match = re.search(r"steady_updates=(\d+) steady_ms=([.e+\d-]+)", log)
            assert match, log
            steps, ms = match.groups()
            times.append(1000 * float(ms) / int(steps))
        medians.append(statistics.median(times))
    baseline, fused, shared = medians
    print(f"{batch:5} {baseline:11.3f} {fused:8.3f} {shared:9.3f} "
          f"{baseline / fused:14.3f} {fused / shared:14.3f}")
PY
