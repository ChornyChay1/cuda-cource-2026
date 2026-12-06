#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p build/results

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
} > build/results/environment.txt 2>&1

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_COMPILER="$cuda_compiler"
cmake --build build --target submission --parallel
python3 tests/check.py build/submission | tee build/results/check.txt
for mode in global shared; do
  ./build/submission --input data/input.png \
    --output "build/results/edges-${mode}.png" --mode "$mode"
done

tar -czf build/lab3-results.tar.gz -C build/results .
echo "Results: build/lab3-results.tar.gz"
