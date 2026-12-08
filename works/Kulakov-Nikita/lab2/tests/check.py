import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def write_case(path, a, b):
    m, k = a.shape
    _, n = b.shape
    with path.open("w", encoding="utf-8") as file:
        file.write(f"{m} {k} {n}\n")
        for row in a:
            file.write(" ".join(f"{x:.9g}" for x in row) + "\n")
        for row in b:
            file.write(" ".join(f"{x:.9g}" for x in row) + "\n")


def read_result(path):
    with path.open(encoding="utf-8") as file:
        m, n = map(int, file.readline().split())
    return np.loadtxt(path, skiprows=1).reshape(m, n)


def run(binary, input_path, output_path, mode, tile=16):
    subprocess.run(
        [
            binary,
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--mode",
            mode,
            "--tile",
            str(tile),
            "--repeat",
            "3",
        ],
        check=True,
    )
    return read_result(output_path)


def check_example(binary, temp):
    source = Path(__file__).resolve().parents[1] / "data" / "example.txt"
    expected = np.array([[58.0, 64.0], [139.0, 154.0]])
    for mode in ("naive", "tiled"):
        result = run(binary, source, temp / "example.txt", mode)
        if not np.array_equal(result, expected):
            raise RuntimeError(f"Assignment example failed: {mode}")
        print(f"OK: assignment example, {mode}")


def check_case(binary, temp, m, k, n, seed):
    rng = np.random.default_rng(seed)
    a = rng.uniform(-1.0, 1.0, (m, k)).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, (k, n)).astype(np.float32)
    input_path, output_path = temp / "input.txt", temp / "output.txt"
    write_case(input_path, a, b)

    reference = a.astype(np.float64) @ b.astype(np.float64)
    scale = np.abs(a.astype(np.float64)) @ np.abs(b.astype(np.float64))
    q = 2.0 * k * 2.0**-24
    gamma = q / (1.0 - q)
    tol = gamma * scale + 8 * np.finfo(np.float64).eps * np.maximum.reduce(
        [np.ones_like(reference), np.abs(reference), scale]
    )

    for mode, tile in [("naive", 16)] + [("tiled", t) for t in (8, 16, 32)]:
        result = run(binary, input_path, output_path, mode, tile)
        if result.shape != reference.shape or not np.all(np.isfinite(result)):
            raise RuntimeError(f"Invalid output: {m}x{k} * {k}x{n}, {mode}, tile={tile}")
        if np.any(np.abs(result - reference) > tol):
            raise RuntimeError(f"Numerical check failed: {m}x{k} * {k}x{n}, {mode}, tile={tile}")
        print(f"OK: {m}x{k} * {k}x{n}, {mode}, tile={tile}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", help="Path to build/submission")
    args = parser.parse_args()
    binary = str(Path(args.binary).resolve())

    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        check_example(binary, temp)
        cases = [
            (2, 3, 2),
            (19, 11, 23),
            (127, 65, 257),
            (256, 256, 256),
            (513, 257, 769),
        ]
        for seed, (m, k, n) in enumerate(cases, start=1):
            check_case(binary, temp, m, k, n, seed)

    print("All matrix tests passed.")


if __name__ == "__main__":
    main()
