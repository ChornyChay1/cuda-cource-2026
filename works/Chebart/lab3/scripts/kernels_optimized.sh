#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
build_dir="${1:-build}"
profiler="${NCU:-ncu}"
runtime_dir="$build_dir/runtime"
input_dir="$runtime_dir/inputs"
profile_dir="$runtime_dir/profiles"

cmake --build "$build_dir" --target submission check_sobel -j
mkdir -p "$input_dir" "$profile_dir" results
"$build_dir/check_sobel" --generate "$input_dir" --benchmark

printf '32 8 0 1 8\n' > "$runtime_dir/optimized-profile.txt"

for name in partial_blocks benchmark_1920x1080 benchmark_3840x2160; do
  "$build_dir/submission" --input "$input_dir/$name.png" \
    --output "$runtime_dir/optimized.png" --experiments data/experiments.txt
done | tee "$runtime_dir/benchmark-optimized.txt"

input="$input_dir/benchmark_3840x2160.png"
"$profiler" --clock-control none --kernel-name SobelSharedOptimized --launch-count 1 \
  --import-source yes --section SpeedOfLight --section MemoryWorkloadAnalysis \
  --section WarpStateStats --section InstructionStats --section SourceCounters \
  -f -o "$profile_dir/sobel-shared-after-4k" \
  "$build_dir/submission" --input "$input" --output "$runtime_dir/optimized-shared.png" \
  --mode shared --experiments "$runtime_dir/optimized-profile.txt"

rows_per_thread=(1 2 4 8)
inputs=("$input_dir/constant.png" "$input_dir/step.png" "$input_dir/example_3x3.png"
        "$input_dir/partial_blocks.png" "$input_dir/small_height.png"
        "$input_dir/small_width.png" data/ferrari_f40.png)

{
  for input in "${inputs[@]}"; do
    echo "input=$(basename "$input")"
    "$build_dir/submission" --input "$input" --output "$runtime_dir/validation-global.png" \
      --mode global --experiments "$runtime_dir/optimized-profile.txt" >/dev/null
    for rows in "${rows_per_thread[@]}"; do
      printf '32 8 0 1 %s\n' "$rows" > "$runtime_dir/validation-config.txt"
      echo "rows=$rows"
      "$build_dir/submission" --input "$input" --output "$runtime_dir/validation-shared.png" \
        --mode shared --experiments "$runtime_dir/validation-config.txt" >/dev/null
      "$build_dir/check_sobel" "$input" "$runtime_dir/validation-global.png" \
        "$runtime_dir/validation-shared.png"
    done
  done
} | tee "$runtime_dir/validation-report.txt"

awk '
  /^input=/ { input = substr($0, 7); inputs[++n] = input }
  /^reference=/ { reference = substr($0, 11) }
  /^(global|shared) / {
    ++cases[input]
    for (i = 2; i <= NF; ++i) {
      split($i, field, "=")
      if (field[1] == "max_error" && field[2] + 0 > max_error[input])
        max_error[input] = field[2] + 0
      if (field[1] == "mismatches") mismatches[input] += field[2]
      if (field[1] == "violations") violations[input] += field[2]
    }
  }
  END {
    print reference ", блок 32×8. Допуск внутри изображения 5, на рамке 0."
    print "Вход\tСравнений\tМакс. ошибка\tОтличий\tПревышений"
    for (i = 1; i <= n; ++i) {
      input = inputs[i]
      printf "%s\t%d\t%d\t%d\t%d\n", input, cases[input], max_error[input],
        mismatches[input], violations[input]
    }
  }
' "$runtime_dir/validation-report.txt" > results/validation-report.txt

"$build_dir/submission" --input data/ferrari_f40.png \
  --output results/ferrari_f40_edges.png --mode shared \
  --experiments "$runtime_dir/optimized-profile.txt"
