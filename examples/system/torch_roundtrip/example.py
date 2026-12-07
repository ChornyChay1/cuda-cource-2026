#!/usr/bin/env python3
"""Одна операция с разным количеством передач между CPU и GPU."""

import argparse
import sys
import time


def positive_int(text):
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("нужно целое положительное число") from error
    if value <= 0:
        raise argparse.ArgumentTypeError("нужно целое положительное число")
    return value


def calculate(torch, source, iterations, mode):
    """Вернуть результат на CPU; входной тензор не изменяется."""
    if mode not in ("cpu", "roundtrip", "resident"):
        raise ValueError(f"Неизвестный режим: {mode}")
    if mode != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна: выбери --mode cpu или проверь PyTorch и GPU")

    result = source
    if mode == "resident":
        result = result.to("cuda")
    for _ in range(iterations):
        if mode == "roundtrip":
            result = result.to("cuda")
        result = result * 0.99 + 0.01
        if mode == "roundtrip":
            result = result.to("cpu")
    if mode == "resident":
        result = result.to("cpu")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Сравни передачу тензора CPU ↔ GPU в трёх режимах.")
    parser.add_argument("--mode", choices=("cpu", "roundtrip", "resident"), default="cpu",
                        help="где выполнять вычисления (по умолчанию cpu)")
    parser.add_argument("--size", type=positive_int, default=1_048_576,
                        help="число элементов float32 (по умолчанию 1048576)")
    parser.add_argument("--iterations", type=positive_int, default=20,
                        help="число повторений операции (по умолчанию 20)")
    parser.add_argument("--nvtx", action="store_true",
                        help="отметить измеряемый CUDA-участок диапазоном NVTX")
    args = parser.parse_args(argv)
    if args.nvtx and args.mode == "cpu":
        parser.error("--nvtx предназначен для режимов CUDA")

    # Аргументы и --help работают без тяжёлого импорта PyTorch.
    try:
        import torch
    except ImportError:
        print("PyTorch не установлен; смотри README.md.", file=sys.stderr)
        return 1
    if args.mode != "cpu" and not torch.cuda.is_available():
        print("CUDA недоступна: выбери --mode cpu или проверь PyTorch и GPU", file=sys.stderr)
        return 1

    source = torch.linspace(-1.0, 1.0, args.size, dtype=torch.float32)
    # Прогрев не меняет исходный тензор и не входит в измерение.
    calculate(torch, source, args.iterations, args.mode)
    if args.mode != "cpu":
        torch.cuda.synchronize()

    start = time.perf_counter()
    if args.nvtx:
        torch.cuda.nvtx.range_push("measured_" + args.mode)
    try:
        result = calculate(torch, source, args.iterations, args.mode)
        if args.mode != "cpu":
            torch.cuda.synchronize()
    finally:
        if args.nvtx:
            torch.cuda.nvtx.range_pop()
    elapsed = time.perf_counter() - start

    # Полная сверка и вывод не входят в измеряемый участок.
    expected = calculate(torch, source, args.iterations, "cpu")
    passed = torch.allclose(result, expected, rtol=1e-5, atol=1e-6)
    print(f"Режим: {args.mode}")
    print(f"Размер: {args.size} элементов float32")
    print(f"Итерации: {args.iterations}")
    print(f"Полное время: {elapsed * 1000:.3f} мс")
    print(f"Полная сверка с CPU: {'PASS' if passed else 'FAIL'} (rtol=1e-5, atol=1e-6)")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
