#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
build_dir="${1:-build}"
profiler="${NCU:-ncu}"
runtime_dir="$build_dir/runtime"
input_dir="$runtime_dir/inputs"
profile_dir="$runtime_dir/profiles"

cmake --build "$build_dir" --target submission_baseline check_sobel -j
mkdir -p "$input_dir" "$profile_dir"
"$build_dir/check_sobel" --generate "$input_dir" --benchmark

printf '32 8 0 1\n' > "$runtime_dir/baseline-profile.txt"
printf '16 16 5 30\n32 8 5 30\n' > "$runtime_dir/baseline-benchmark.txt"

for name in partial_blocks benchmark_1920x1080 benchmark_3840x2160; do
  "$build_dir/submission_baseline" --input "$input_dir/$name.png" \
    --output "$runtime_dir/baseline.png" --experiments "$runtime_dir/baseline-benchmark.txt"
done | tee "$runtime_dir/benchmark-baseline.txt"

input="$input_dir/benchmark_3840x2160.png"
for mode in global shared; do
  kernel=SobelGlobal
  report=sobel-global-4k
  if [[ "$mode" == shared ]]; then
    kernel=SobelSharedBaseline
    report=sobel-shared-before-4k
  fi
  "$profiler" --clock-control none --kernel-name "$kernel" --launch-count 1 \
    --import-source yes --section SpeedOfLight --section MemoryWorkloadAnalysis \
    --section WarpStateStats --section InstructionStats --section SourceCounters \
    -f -o "$profile_dir/$report" \
    "$build_dir/submission_baseline" --input "$input" --output "$runtime_dir/baseline-$mode.png" \
    --mode "$mode" --experiments "$runtime_dir/baseline-profile.txt"
done
