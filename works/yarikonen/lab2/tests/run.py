import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np

MODES = ("naive", "tiled", "cublas")
U = 2.0**-24
DATA = Path(__file__).resolve().parent.parent / "data"


def run(exe, source, output, *options):
    return subprocess.run(
        [str(exe), "--input", str(source), "--output", str(output), *options],
        capture_output=True,
        text=True,
    )


def fp32_bound(a, b):
    """Допуск из задания: FP64-эталон плюс gamma(2*K) * sum_k abs(A_ik * B_kj)."""
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    reference = a64 @ b64
    gamma = 2 * a.shape[1] * U / (1 - 2 * a.shape[1] * U)
    bound = gamma * (np.abs(a64) @ np.abs(b64))
    return reference, bound * (1 + 1e-9) + 1e-30


def normalize(text):
    return text.replace("\r\n", "\n")


def check(exe, work):
    output = work / "output.txt"
    source = work / "input.txt"
    subprocess.run([str(exe), "--help"], check=True, capture_output=True)

    expected = normalize((DATA / "lab2.expected.txt").read_text())
    for args in ((), ("--mode", "tiled"), ("--mode", "naive"), ("--mode", "cublas")):
        run(exe, DATA / "lab2.txt", output, *args).check_returncode()
        assert normalize(output.read_text()) == expected, args
    print("Course example: default, tiled, naive and cublas match exactly")

    rng = np.random.default_rng(42)
    max_ratio = 0.0
    sizes = (
        (1, 1, 1),
        (1, 17, 1),
        (15, 17, 14),
        (16, 16, 16),
        (17, 31, 33),
        (32, 32, 32),
        (33, 33, 33),
        (64, 255, 64),
        (127, 65, 257),
        (65, 257, 127),
        (256, 512, 128),
    )
    for m, k, n in sizes:
        a = rng.uniform(-100, 100, size=(m, k)).astype(np.float32)
        b = rng.uniform(-100, 100, size=(k, n)).astype(np.float32)
        reference, bound = fp32_bound(a, b)
        with source.open("w", encoding="ascii") as file:
            file.write(f"{m} {k} {n}\n")
            np.savetxt(file, a, fmt="%.9g")
            np.savetxt(file, b, fmt="%.9g")
        cases = [
            ("--mode", "naive"),
            ("--mode", "cublas"),
            ("--mode", "tiled", "--tile-size", "16"),
        ]
        if (m, k, n) == (127, 65, 257):
            cases.extend(
                (
                    ("--mode", "tiled", "--tile-size", "1"),
                    ("--mode", "tiled", "--tile-size", "8"),
                    ("--mode", "tiled", "--tile-size", "32"),
                    ("--mode", "tiled", "--tile-size", "16", "--repeat", "3"),
                )
            )
        for case in cases:
            result = run(exe, source, output, *case)
            if result.returncode:
                raise RuntimeError(result.stderr)
            actual = np.loadtxt(output, skiprows=1, dtype=np.float32).reshape(m, n)
            assert np.all(np.isfinite(actual)), (m, k, n, case)
            np.testing.assert_array_less(
                np.abs(actual.astype(np.float64) - reference),
                bound,
                err_msg=f"{m=} {k=} {n=} {case}",
            )
            max_ratio = max(max_ratio, float(np.max(np.abs(actual - reference) / (bound + 1e-30))))
            print(f"M={m} K={k} N={n} {case}: OK")
    print(f"Worst error / allowed bound ratio: {max_ratio:.3f}")

    for header, tail, rows, cols, values in (
        ("0 3 4", "1 2 3 4 5 6 7 8 9 10 11 12", 0, 4, None),
        ("2 0 3", "", 2, 3, np.zeros((2, 3))),
        ("2 3 0", "1 2 3 4 5 6", 2, 0, None),
    ):
        source.write_text(header + "\n" + tail)
        assert run(exe, source, output).returncode == 0, header
        lines = output.read_text().splitlines()
        assert lines[0] == f"{rows} {cols}", lines
        if values is None:
            assert len(lines) == 1, lines
        else:
            actual = np.loadtxt(output, skiprows=1, dtype=np.float32).reshape(rows, cols)
            np.testing.assert_array_equal(actual, values)
        print(f"Zero sizes {header}: OK")

    for bad_input in (
        "2 2\n1 2 3 4\n1 2 3 4\n",
        "2 2 2\n1 2 3 4\n1 2 3\n",
        "2 2 2\n1 2 3 4\n1 2 3 4\n5\n",
        "-1 2 2\n",
        "2 x 2\n",
        "abc\n",
        "1 1 1\ninf\n1\n",
        "1 1 1\nnan\n1\n",
        "1 1 1\n0.1\n1e\n",
        "2 3 4\n" + "\n".join(str(v) for v in range(14)) + "\n",
    ):
        source.write_text(bad_input)
        assert run(exe, source, output).returncode == 2, bad_input
    good = str(DATA / "lab2.txt")
    assert run(exe, good, output, "--mode", "unknown").returncode == 2
    assert run(exe, good, output, "--tile-size", "0").returncode == 2
    assert run(exe, good, output, "--tile-size", "33").returncode == 2
    assert run(exe, good, output / "missing.txt").returncode == 1
    print("Invalid inputs, options and unwritable output: expected exit codes")


def make_benchmark_input(path, m, k, n):
    """Пишет M K N и обе матрицы, повторяя пул строк, чтобы не форматировать миллионы чисел."""
    rng = np.random.default_rng(42)
    pool_a = rng.uniform(-1, 1, size=(1024, k)).astype(np.float32)
    pool_b = rng.uniform(-1, 1, size=(min(k, 1024), n)).astype(np.float32)
    with path.open("w", encoding="ascii") as file:
        file.write(f"{m} {k} {n}\n")
        for pool, count in ((pool_a, m), (pool_b, k)):
            lines = [" ".join(f"{v:.9g}" for v in row) + "\n" for row in pool]
            full, tail = divmod(count, len(lines))
            for _ in range(full):
                file.writelines(lines)
            file.writelines(lines[:tail])


def benchmark(exe, work):
    source = work / "benchmark.txt"
    output = work / "output.txt"
    for m, k, n in ((512, 512, 512), (2000, 300, 1500), (2048, 2048, 2048), (3072, 3072, 3072)):
        make_benchmark_input(source, m, k, n)
        cases = [
            ("--mode", "naive"),
            ("--mode", "tiled", "--tile-size", "16"),
            ("--mode", "tiled", "--tile-size", "32"),
            ("--mode", "cublas"),
        ]
        for case in cases:
            result = run(exe, source, output, *case, "--repeat", "21")
            if result.returncode:
                raise RuntimeError(result.stderr)
            print(f"M={m} K={k} N={n} {case} {result.stdout.strip()}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "benchmark"))
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        action = check if args.action == "check" else benchmark
        action(args.executable.resolve(), Path(tmp))


if __name__ == "__main__":
    main()
