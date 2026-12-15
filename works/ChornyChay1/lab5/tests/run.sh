#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
augment_check=0
if [[ ${1:-} == --augment-check ]]; then
  augment_check=1
  shift
fi
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target submission -j 4
data=build/data
results=$data/results
mkdir -p "$results"
{
  nvidia-smi
  nvcc --version
  c++ --version
  cmake --version
  ldd build/submission
  python -c 'import torch; print(torch.__version__, torch.backends.cudnn.version())'
} > "$results/environment.txt"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

source_dir=${1:-build/cifar-100-binary}
if [[ $# == 0 && ( ! -f "$source_dir/train.bin" || ! -f "$source_dir/test.bin" ) ]]; then
  curl -fL --retry 3 -o build/cifar.tar.gz https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz
  tar -xzf build/cifar.tar.gz -C build cifar-100-binary/{train,test}.bin
fi
python tests/prepare.py "$source_dir" "$data"
if [[ $augment_check == 1 ]]; then
  for augment in 0 1; do
    build/submission --mode train --input "$data/train.bin" --val "$data/val.bin" \
      --precision fp32 --batch 64 --lr 0.002 --epochs 15 --seed 42 --augment "$augment" \
      --output "$data/augment-$augment.ckpt" | tee "$results/augment-$augment.txt"
  done
  tar -czf build/lab5-augmentation.tar.gz -C "$results" environment.txt augment-{0,1}.txt
  exit 0
fi

python -u tests/check.py | tee "$results/check.txt"
build/submission --mode step --input "$data/train.bin" --batch 1 --output "$data/initial.trace"
tiny=$data/tiny
build/submission --mode train --input "$tiny/train.bin" --epochs 100 --output "$tiny/model.ckpt" > "$results/tiny.txt"
build/submission --input "$tiny/train.bin" --output "$tiny/predictions.txt" | tee -a "$results/tiny.txt"
python -u tests/benchmark.py | tee "$results/profile.txt"
for precision in fp32 fp16; do
  build/submission --mode train --input "$data/train.bin" --val "$data/val.bin" \
    --lr 0.002 --epochs 30 --precision "$precision" --output "$data/model.ckpt" \
    | tee "$results/train-$precision.txt"
  build/submission --input "$data/test.bin" --precision "$precision" \
    --output "$data/predictions-$precision.txt" | tee "$results/test-$precision.txt"
  cp "$data/model.ckpt" "$data/model-$precision.ckpt"
done
python -u tests/reference.py "$data" "$data/initial.trace" --lr 0.002 | tee "$results/torch.txt"
tar -czf build/lab5-results.tar.gz -C "$data" results
