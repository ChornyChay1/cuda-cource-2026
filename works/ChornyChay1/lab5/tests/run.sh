#!/usr/bin/env bash
set -euo pipefail

# Resolve an optional dataset path before moving to the lab directory.
augment_check=0
if [[ ${1:-} == --augment-check ]]; then
  augment_check=1
  shift
fi
source_dir=
if [[ $# == 1 ]]; then
  source_dir=$(cd "$1" && pwd)
elif [[ $# != 0 ]]; then
  echo "Usage: bash tests/run.sh [--augment-check] [cifar-100-binary directory]" >&2
  exit 2
fi

cd "$(dirname "$0")/.."
mkdir -p build
results=$(mktemp -d build/lab5-logs.XXXXXX)
archive=build/lab5-results.tar.gz
if [[ $augment_check == 1 ]]; then
  archive=build/lab5-augmentation.tar.gz
fi

PackLogs() {
  local status=$?
  echo "exit_status=$status" >> "$results/status.txt"
  if tar -czf "$archive" --exclude=test.bin --exclude=model.ckpt -C "$results" .; then
    echo "Results: $PWD/$archive"
  else
    echo "Could not pack logs. Logs remain in $PWD/$results" >&2
    exit 1
  fi
}
trap PackLogs EXIT

RunStage() {
  local name=$1
  shift
  local status=0
  printf '\n%s\n' "$name"
  printf '%q ' "$@" >> "$results/commands.txt"
  printf '\n' >> "$results/commands.txt"
  "$@" 2>&1 | tee "$results/$name.txt" || status=$?
  printf '%s %s\n' "$name" "$status" >> "$results/status.txt"
  return "$status"
}

Environment() {
  git rev-parse HEAD
  nvidia-smi
  nvcc --version
  c++ --version
  cmake --version
  python -c 'import torch; print(torch.__version__, torch.backends.cudnn.version())'
}

PrepareData() {
  if [[ ! -f "$source_dir/train.bin" || ! -f "$source_dir/test.bin" ]]; then
    if [[ $source_dir != build/cifar-100-binary ]]; then
      echo "Expected train.bin and test.bin in $source_dir" >&2
      return 2
    fi
    curl -fL --retry 3 -o build/cifar.tar.gz https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz &&
      tar -xzf build/cifar.tar.gz -C build cifar-100-binary/{train,test}.bin || return
  fi
  python tests/prepare.py "$source_dir" "$data"
}

RunStage environment Environment
RunStage configure cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
RunStage build cmake --build build --target submission -j 4
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

data=build/data
source_dir=${source_dir:-build/cifar-100-binary}
RunStage prepare PrepareData

if [[ $augment_check == 1 ]]; then
  for augment in 0 1; do
    RunStage "augment-$augment" build/submission --mode train --input "$data/train.bin" \
      --val "$data/val.bin" --precision fp32 --batch 64 --lr 0.002 --epochs 15 \
      --seed 42 --augment "$augment" --output "$data/augment-$augment.ckpt"
  done
  exit 0
fi

failed=0
RunStage check python -u tests/check.py || failed=1
tiny=$results/tiny
mkdir -p "$tiny"
ln "$data/tiny/train.bin" "$tiny/test.bin"
if RunStage tiny-train build/submission --mode train --input "$data/tiny/train.bin" \
    --epochs 100 --output "$tiny/model.ckpt"; then
  RunStage tiny-test build/submission --input "$tiny/test.bin" \
    --output "$tiny/predictions.txt" || failed=1
else
  failed=1
fi
RunStage profile python -u tests/benchmark.py --results "$results" || failed=1

for precision in fp32 fp16; do
  model_dir=$results/$precision
  mkdir -p "$model_dir"
  ln "$data/test.bin" "$model_dir/test.bin"
  if RunStage "train-$precision" build/submission --mode train --input "$data/train.bin" \
      --val "$data/val.bin" --batch 64 --lr 0.002 --epochs 30 --seed 42 --augment 1 \
      --precision "$precision" --output "$model_dir/model.ckpt"; then
    RunStage "test-$precision" build/submission --input "$model_dir/test.bin" \
      --precision "$precision" --output "$model_dir/predictions.txt" || failed=1
  else
    failed=1
  fi
done

if RunStage initial build/submission --mode step --input "$data/train.bin" \
    --batch 1 --seed 42 --output "$data/initial.trace"; then
  RunStage torch python -u tests/reference.py "$data" "$data/initial.trace" \
    --batch 64 --lr 0.002 --epochs 30 --seed 42 --augment 1 || failed=1
else
  failed=1
fi
exit "$failed"
