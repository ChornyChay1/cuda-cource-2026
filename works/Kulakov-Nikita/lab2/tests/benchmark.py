import argparse
import subprocess
import sys
import tempfile
from pathlib import Path


CASES = [
    (256, 256, 256),
    (512, 512, 512),
    (1024, 1024, 1024),
    (513, 257, 769),  # rectangular; dimensions are not multiples of tile sizes
]


def main():
    parser = argparse.ArgumentParser(description="Benchmark matrix sizes and tile sizes")
    parser.add_argument("binary", help="Path to build/submission")
    parser.add_argument("--repeat", type=int, default=30)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")

    binary = str(Path(args.binary).resolve())
    here = Path(__file__).resolve().parent
    generator = here / "generate_input.py"

    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        for seed, (m, k, n) in enumerate(CASES, start=42):
            input_path = temp / f"input-{m}-{k}-{n}.txt"
            subprocess.run(
                [
                    sys.executable,
                    str(generator),
                    "--m",
                    str(m),
                    "--k",
                    str(k),
                    "--n",
                    str(n),
                    "--seed",
                    str(seed),
                    "--output",
                    str(input_path),
                ],
                check=True,
            )
            for tile in (8, 16, 32):
                print(
                    f"\n=== {m}x{k} * {k}x{n}, tile={tile}, warmup=1, repeat={args.repeat} ===",
                    flush=True,
                )
                subprocess.run(
                    [
                        binary,
                        "--input",
                        str(input_path),
                        "--output",
                        str(temp / "result.txt"),
                        "--mode",
                        "tiled",
                        "--tile",
                        str(tile),
                        "--repeat",
                        str(args.repeat),
                    ],
                    check=True,
                )


if __name__ == "__main__":
    main()
