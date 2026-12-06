import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import correlate


def reference(pixels):
    gray = pixels.astype(np.int32)
    if pixels.ndim == 3:
        gray = (gray @ np.array([299, 587, 114]) + 500) // 1000
    gx = correlate(gray, [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], mode="constant")
    gy = correlate(gray, [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], mode="constant")
    edges = np.minimum(np.floor(np.hypot(gx, gy) + 0.5), 255).astype(np.uint8)
    edges[[0, -1], :] = 0
    edges[:, [0, -1]] = 0
    return edges


def check_image(executable, folder, name, pixels):
    source = folder / "input.png"
    target = folder / "edges.png"
    Image.fromarray(pixels).save(source)
    expected = reference(pixels)
    if name == "course-example":
        np.testing.assert_array_equal(expected, [[0, 0, 0], [0, 40, 0], [0, 0, 0]])

    variants = [("default", None, None)]
    variants += [
        (mode, 1, block)
        for mode in ("global", "shared")
        for block in ("8x8", "16x16", "32x4", "32x8", "32x16")
    ]
    variants += [
        (mode, rows, "32x8")
        for mode in ("global", "shared")
        for rows in (4, 8)
    ]
    variants += [
        ("shared-vector", 1, block) for block in ("32x4", "32x8", "32x16")
    ]
    for mode, rows, block in variants:
        command = [str(executable), "--input", str(source), "--output", str(target)]
        if mode != "default":
            command += ["--mode", mode]
        if rows is not None:
            command += ["--rows", str(rows)]
        if block is not None:
            command += ["--block", block]
        subprocess.run(command, check=True)
        with Image.open(target) as result:
            assert result.mode == "L" and result.format == "PNG"
            assert "transparency" not in result.info
            actual = np.asarray(result)
        assert actual.shape == expected.shape
        errors = np.abs(actual.astype(np.int16) - expected)
        print(
            f"{name:16} {mode:13} rows={rows or 'default'} block={block or 'default'} "
            f"max_error={errors.max()} "
            f"mismatched={np.count_nonzero(errors)} above_5={np.count_nonzero(errors > 5)}"
        )
        np.testing.assert_array_equal(actual, expected)


def check_invalid(executable, folder):
    base = [str(executable)]
    target = ["--output", str(folder / "invalid-output.png")]
    malformed = folder / "broken.png"
    malformed.write_bytes(b"not a PNG")
    rgba = folder / "rgba.png"
    Image.new("RGBA", (3, 3)).save(rgba)
    transparent = folder / "transparent.png"
    Image.new("L", (3, 3)).save(transparent, transparency=0)
    wide = folder / "gray16.png"
    Image.fromarray(np.full((3, 3), 300, dtype=np.uint16)).save(wide)
    cases = [
        [],
        ["--input", str(folder / "missing.png"), *target],
        ["--input", str(malformed), *target],
        ["--input", str(rgba), *target],
        ["--input", str(transparent), *target],
        ["--input", str(wide), *target],
        ["--mode", "invalid", "--input", str(malformed), *target],
        ["--rows", "2", "--input", str(malformed), *target],
        ["--profile", "shared-vector", "4"],
        ["--profile", "shared-vector", "1", "16x16"],
        ["--profile", "global", "4", "32x4"],
        ["--profile", "global", "1", "7x7"],
    ]
    for args in cases:
        result = subprocess.run(base + args, capture_output=True)
        assert result.returncode == 2, (args, result.returncode, result.stderr)
    print(f"{len(cases)} invalid-input checks passed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("executable", type=Path)
    parser.add_argument("--invalid-only", action="store_true")
    args = parser.parse_args()
    executable = args.executable.resolve()
    subprocess.run([str(executable), "--help"], check=True)
    with TemporaryDirectory() as folder:
        folder = Path(folder)
        check_invalid(executable, folder)
        if args.invalid_only:
            return
        rng = np.random.default_rng(42)
        random_gray = rng.integers(0, 256, (19, 73), dtype=np.uint8)
        step = np.zeros((17, 33), dtype=np.uint8)
        step[:, 16:] = 255
        photo_path = Path(__file__).resolve().parents[1] / "data" / "input.png"
        with Image.open(photo_path) as photo:
            cases = {
                "course-example": np.array(
                    [[20, 23, 26], [24, 27, 30], [28, 31, 34]], dtype=np.uint8
                ),
                "constant": np.full((7, 9), 42, dtype=np.uint8),
                "step": step,
                "one-pixel": np.full((1, 1), 200, dtype=np.uint8),
                "narrow": np.full((7, 2), 200, dtype=np.uint8),
                "short": np.full((2, 7), 200, dtype=np.uint8),
                "partial-blocks": random_gray,
                "below-tile": rng.integers(0, 256, (63, 31), dtype=np.uint8),
                "full-tile": rng.integers(0, 256, (64, 32), dtype=np.uint8),
                "above-tile": rng.integers(0, 256, (65, 33), dtype=np.uint8),
                "interior-tiles": rng.integers(0, 256, (145, 100), dtype=np.uint8),
                "vector-tail-1": rng.integers(0, 256, (17, 129), dtype=np.uint8),
                "vector-tail-2": rng.integers(0, 256, (17, 130), dtype=np.uint8),
                "vector-tail-3": rng.integers(0, 256, (17, 131), dtype=np.uint8),
                "vector-aligned": rng.integers(0, 256, (33, 260), dtype=np.uint8),
                "photo-rgb": np.asarray(photo),
            }
        for name, pixels in cases.items():
            check_image(executable, folder, name, pixels)


if __name__ == "__main__":
    main()
