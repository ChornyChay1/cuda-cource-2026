import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if min(args.m, args.k, args.n) <= 0:
        raise SystemExit("M, K and N must be positive")

    rng = np.random.default_rng(args.seed)
    a = rng.uniform(-1.0, 1.0, (args.m, args.k)).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, (args.k, args.n)).astype(np.float32)
    with Path(args.output).open("w", encoding="utf-8") as file:
        file.write(f"{args.m} {args.k} {args.n}\n")
        for row in (a, b):
            np.savetxt(file, row, fmt="%.9g")


if __name__ == "__main__":
    main()
