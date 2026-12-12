"""Measure the same training job with a per-batch or per-epoch loss readback."""

import argparse
import re
import statistics
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from make_data import write_data


def measure(binary, data, checkpoint, batch, mode, epochs):
    result = subprocess.run(
        [
            str(binary),
            "--mode",
            "train",
            "--input",
            str(data / "train.txt"),
            "--output",
            str(checkpoint),
            "--batch",
            str(batch),
            "--epochs",
            str(epochs),
            "--loss-copy",
            mode,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    match = re.search(r"steady_updates=(\d+) steady_ms=([.e+\d-]+)", result.stdout)
    assert match is not None, result.stdout
    steps, ms = match.groups()
    return float(ms) * 1000 / int(steps)


def benchmark(binary, data, directory, batch, epochs):
    times = {"batch": [], "epoch": []}
    weights = {mode: directory / f"{mode}.ckpt" for mode in times}
    for order in (("batch", "epoch"), ("epoch", "batch"), ("batch", "epoch")):
        for mode in order:
            times[mode].append(measure(binary, data, weights[mode], batch, mode, epochs))
        assert weights["batch"].read_bytes() == weights["epoch"].read_bytes()
    before = statistics.median(times["batch"])
    after = statistics.median(times["epoch"])
    print(f"{batch:>5} {before:>15.3f} {after:>15.3f} {before / after:>9.3f}x")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("--epochs", type=int, default=31)
    args = parser.parse_args()
    if args.epochs < 2:
        parser.error("--epochs must be at least 2 because the first epoch is warmup")
    print("batch   before us/step   after us/step     speedup")
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        write_data(directory, train_count=2049)
        for batch in (32, 64, 128):
            benchmark(args.binary.resolve(), directory, directory, batch, args.epochs)


if __name__ == "__main__":
    main()
