#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p build/results-vector

cuda_compiler="$(command -v nvcc)"
{
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi
  fi
  "$cuda_compiler" --version
  cmake --version
  if command -v ncu >/dev/null; then
    ncu --version
  fi
} > build/results-vector/environment.txt 2>&1

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_COMPILER="$cuda_compiler"
cmake --build build --target submission --parallel
python3 tests/check.py build/submission | tee build/results-vector/check.txt
./build/submission --input data/input.png --output build/results-vector/edges.png --mode shared-vector
./build/submission --benchmark | tee build/results-vector/benchmark.txt

profile_failed=0
if command -v ncu >/dev/null; then
  for config in "global 1" "global 8" "shared 1" "shared 8" "shared-vector 1"; do
    read -r mode rows <<< "$config"
    log="build/results-vector/profile-${mode}-${rows}.txt"
    echo "Profiling $mode, rows=$rows (see $log)"
    if ! ncu --set full --kernel-name 'regex:Sobel' --launch-count 1 \
      ./build/submission --profile "$mode" "$rows" > "$log" 2>&1; then
      tail -n 20 "$log" >&2
      profile_failed=1
    fi
  done
else
  echo "ncu is missing from PATH" | tee build/results-vector/profile-error.txt >&2
  profile_failed=1
fi

tar -czf build/lab3-vector-results.tar.gz -C build/results-vector .
echo "Results: build/lab3-vector-results.tar.gz"
exit "$profile_failed"
