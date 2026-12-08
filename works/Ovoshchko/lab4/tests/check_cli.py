import math
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from torch.nn.functional import mse_loss


def run(executable, *args, expected=0):
    result = subprocess.run([executable, *args], capture_output=True, text=True, check=False)
    if result.returncode != expected:
        raise AssertionError(
            f"Expected exit code {expected}, got {result.returncode}\n"
            f"{result.stdout}{result.stderr}"
        )


def mse(predictions, targets):
    assert len(predictions) == len(targets)
    return mse_loss(
        torch.tensor(predictions, dtype=torch.float64),
        torch.tensor(targets, dtype=torch.float64),
    ).item()


def check_sine(executable, directory):
    train = directory / "train.txt"
    test = directory / "test.txt"
    checkpoint = directory / "model.ckpt"
    implicit = directory / "implicit.txt"
    explicit = directory / "explicit.txt"

    xs = [-math.pi + 2 * math.pi * i / 46 for i in range(47)]
    test_xs = [-math.pi + 2 * math.pi * (i + 0.39) / 73 for i in range(73)]
    ys = [math.sin(x) for x in xs]
    test_ys = [math.sin(x) for x in test_xs]
    train.write_text("".join(f"{x:.12g} {y:.12g}\n" for x, y in zip(xs, ys)))
    test.write_text("".join(f"{x:.12g}\n" for x in test_xs))

    run(executable, "--mode", "train", "--input", train, "--output", checkpoint)
    assert 0 < checkpoint.stat().st_size <= 1024 * 1024
    run(executable, "--input", test, "--output", implicit)
    run(executable, "--mode", "eval", "--input", test, "--output", explicit)
    assert implicit.read_bytes() == explicit.read_bytes()

    predictions = list(map(float, implicit.read_text().splitlines()))
    assert len(predictions) == len(test_ys) and all(map(math.isfinite, predictions))
    test_mse = mse(predictions, test_ys)
    constant = sum(ys) / len(ys)
    threshold = 0.2 * mse([constant] * len(test_ys), test_ys)
    assert test_mse <= threshold, (test_mse, threshold)
    print(f"Test MSE {test_mse:.6f}, limit {threshold:.6f}")


def check_labels_and_checkpoint(executable, directory):
    train = directory / "train.txt"
    test = directory / "test.txt"
    checkpoint = directory / "model.ckpt"
    predictions = directory / "predictions.txt"
    train.write_text("0 2\n")
    test.write_text("0\n")

    run(executable, "--mode", "train", "--input", train, "--output", checkpoint)
    run(executable, "--input", test, "--output", predictions)
    assert abs(float(predictions.read_text()) - 2) < 1e-4

    for contents in ("", "invalid checkpoint\n"):
        checkpoint.write_text(contents)
        run(executable, "--input", test, "--output", predictions, expected=2)
    checkpoint.unlink()
    run(executable, "--input", test, "--output", predictions, expected=2)


def main():
    executable = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="lab4 test ") as directory:
        check_sine(executable, Path(directory))
        check_labels_and_checkpoint(executable, Path(directory))
    print("CLI checks passed")


if __name__ == "__main__":
    main()
