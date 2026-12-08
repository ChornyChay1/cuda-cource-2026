import argparse
import subprocess
from pathlib import Path

import numpy as np

SEED = 2026
ALPHA = np.float32(1.234567)
MODES = ("coalesced", "noncoalesced")
ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
BINARY = BUILD / "submission"


def make_input(path, count):
    rng = np.random.default_rng(SEED)
    pairs = rng.integers(-8192, 8193, size=(count, 2)).astype(np.float32)
    pairs /= np.float32(256)
    pairs[:4] = [[0, 0], [-0.0, 0], [-3, 2], [1, -5]]
    with path.open("w") as file:
        file.write(f"{count} {ALPHA:.9g}\n")
        np.savetxt(file, pairs, fmt="%.9g")
    return pairs


def run(input_path, output_path, mode, *extra):
    return subprocess.run(
        [
            BINARY,
            "--input",
            input_path,
            "--output",
            output_path,
            "--mode",
            mode,
            *extra,
        ],
        text=True,
        capture_output=True,
    )


def require_code(result, expected):
    if result.returncode != expected:
        raise RuntimeError(
            f"{result.args}: expected exit {expected}, got {result.returncode}\n"
            f"{result.stdout}{result.stderr}"
        )


def correctness(work):
    output = work / "output.txt"
    example = ROOT / "data" / "example.txt"
    expected = np.loadtxt(ROOT / "data" / "example-expected.txt", dtype=np.float32)
    print(f"NumPy {np.__version__}, seed={SEED}, alpha={ALPHA:.9g}")
    print("| Вход | Режим | Максимальная ошибка add / SAXPY / ReLU |")
    print("| --- | --- | --- |")
    for mode in MODES:
        require_code(run(example, output, mode), 0)
        np.testing.assert_array_equal(np.loadtxt(output, dtype=np.float32), expected)
        print(f"| Пример из задания | {mode} | 0 / 0 / 0 |")

    for count in (255, 256, 257, 1024, 1057):
        path = work / f"input-{count}.txt"
        x, y = make_input(path, count).T
        # The generated FP32 values have few enough significant bits that FP64
        # evaluates their multiply-add exactly, before the single cast to FP32.
        reference = np.column_stack(
            (
                np.add(x, y),
                (ALPHA * x.astype(np.float64) + y.astype(np.float64)).astype(np.float32),
                np.maximum(x, np.float32(0)),
            )
        )
        for mode in MODES:
            require_code(run(path, output, mode), 0)
            actual = np.loadtxt(output, dtype=np.float32)
            np.testing.assert_array_equal(actual, reference)
            errors = np.abs(actual - reference).max(axis=0)
            print(f"| N={count} | {mode} | {' / '.join(f'{e:.9g}' for e in errors)} |")

    empty = work / "empty.txt"
    empty.write_text("0 0.5\n")
    invalid = work / "invalid.txt"
    invalid.write_text("2 0.5\n1 2\n")
    for mode in MODES:
        require_code(run(empty, output, mode), 0)
        if output.stat().st_size != 0:
            raise RuntimeError(f"{mode}: expected empty output")
        require_code(run(invalid, output, mode), 2)
        require_code(run(example, output, "invalid"), 2)
    require_code(run(empty, work / "missing-dir" / "output.txt", MODES[0]), 1)
    require_code(subprocess.run([BINARY, "--help"], capture_output=True), 0)
    print("N=0: empty output, exit 0. Invalid input and mode: exit 2. Unwritable output: exit 1.")


def benchmark(work):
    print("| Режим | N | Потоков в блоке | H2D, мс | Ядра, мс | D2H, мс | Цикл, мс | Память, мс |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for count, blocks in ((257, (256,)), (4_194_304, (128, 256, 512))):
        path = work / f"input-{count}.txt"
        make_input(path, count)
        for block in blocks:
            for mode in MODES:
                result = run(
                    path,
                    "/dev/null",
                    mode,
                    "--block-size",
                    str(block),
                    "--warmup",
                    "5",
                    "--repeats",
                    "20",
                )
                require_code(result, 0)
                label, h2d, kernels, d2h, cycle, allocation = result.stdout.split()
                if label != "timing_ms":
                    raise RuntimeError(f"Unexpected timing output: {result.stdout!r}")
                print(
                    f"| {mode} | {count} | {block} | {h2d} | {kernels} | {d2h} | "
                    f"{cycle} | {allocation} |"
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "bench"))
    args = parser.parse_args()
    work = BUILD / "experiments"
    work.mkdir(parents=True, exist_ok=True)
    if args.action == "check":
        correctness(work)
    else:
        benchmark(work)


if __name__ == "__main__":
    main()
