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
  if command -v nsys >/dev/null; then
    nsys --version
  fi
} > build/results/environment.txt 2>&1

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-75}" \
  -DCMAKE_CUDA_COMPILER="$cuda_compiler"
cmake --build build --target submission --parallel
{
  grep "^NVTX_INCLUDE_DIR:" build/CMakeCache.txt || true
  ldd build/submission | grep -E 'cudnn|cublas|cudart' || true
  python3 -c 'from importlib.metadata import version; print("NumPy", version("numpy")); print("Autograd", version("autograd"))'
} >> build/results/environment.txt
python3 tests/check.py build/submission | tee build/results/check.txt

python3 tests/make_data.py build/results/sin
./build/submission --mode train --input build/results/sin/train.txt \
  --val build/results/sin/val.txt --output build/results/sin/model.ckpt \
  | tee build/results/train.txt
./build/submission --input build/results/sin/test-input.txt \
  --output build/results/sin/predictions.txt
python3 tests/benchmark.py build/submission | tee build/results/benchmark.txt

profile_failed=0
if command -v nsys >/dev/null; then
  python3 tests/make_data.py build/profile-data --train-count 2049
  for mode in batch epoch; do
    report="build/lab4-${mode}"
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true \
      --output "$report" ./build/submission --mode train \
      --input build/profile-data/train.txt --output "${report}.ckpt" \
      --batch 32 --epochs 8 --loss-copy "$mode" --profile 1 \
      > "build/results/nsys-${mode}-train.txt" 2>&1 || profile_failed=1
    if [[ -f "${report}.nsys-rep" ]]; then
      nsys stats --force-export=true \
        --report cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum \
        "${report}.nsys-rep" > "build/results/nsys-${mode}-stats.txt" 2>&1 \
        || profile_failed=1
      nsys stats --force-export=true --report cuda_gpu_sum:nvtx-name "${report}.nsys-rep" \
        > "build/results/nsys-${mode}-stages.txt" 2>&1 || profile_failed=1
    fi
  done
else
  echo "nsys is missing from PATH" > build/results/nsys-error.txt
  profile_failed=1
fi

tar -czf build/lab4-results.tar.gz -C build/results .
echo "Results: build/lab4-results.tar.gz"
exit "$profile_failed"
