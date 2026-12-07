#!/usr/bin/env python3
"""Проверить четыре пары Sanitizer; ненулевой статус сам по себе не находка."""

import argparse
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys


COUNTS = {"memcheck": 1024, "racecheck": 64, "initcheck": 256, "synccheck": 64}
DIAGNOSTICS = {
    "memcheck": r"Invalid __global__ write",
    "racecheck": r"(?:Race reported|hazard).*",
    "initcheck": r"Uninitialized __global__ memory read",
    "synccheck": r"Divergent thread\(s\) in (?:block|warp)",
}
# GNU timeout: таймаут, ошибка запуска или SIGKILL — не диагностика CUDA.
STOP_CODES = {124, 125, 126, 127, 137}


def positive_seconds(text):
    try:
        value = float(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("нужно положительное число секунд") from error
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("нужно положительное число секунд")
    return value


def problem(tool, name, broken, code, text):
    """Вернуть причину отказа или None; число событий не фиксировано."""
    if code < 0 or code in STOP_CODES:
        return f"запуск прерван или не состоялся (код {code}); это не находка"
    summaries = re.findall(r"(?:ERROR|RACECHECK) SUMMARY:\s*(\d+)", text)
    prefix = "RACECHECK" if tool == "racecheck" else "ERROR"
    own = re.findall(rf"{prefix} SUMMARY:\s*(\d+)", text)
    if not own:
        return f"нет итогового отчёта {prefix} SUMMARY"

    if not broken or tool != name:
        if any(int(count) != 0 for count in summaries):
            return "ожидался нулевой отчёт инструмента"
        if broken:
            # Initcheck под memcheck: численная сверка может вернуть 1.
            if code not in (0, 1):
                return f"неожиданный код приложения {code}"
        else:
            expected = f"CPU: проверено {COUNTS[name]} элементов, несовпадений 0 — PASS"
            if code != 0 or expected not in text:
                return "нет успешной полной CPU-сверки и кода 0"
        return None

    if code == 0 or not any(int(count) > 0 for count in own):
        return "нужны ненулевой статус и ненулевой отчёт инструмента"
    if not re.search(DIAGNOSTICS[tool], text, re.IGNORECASE):
        return f"нет ожидаемой диагностики {tool}"
    if tool == "racecheck" and not ("Read" in text and "Write" in text):
        return "нет обеих сторон конфликта shared memory"
    if not re.search(r"example\.cu:\d+", text) or not re.search(
            r"thread\s*\(\d+,\s*\d+,\s*\d+\)", text, re.IGNORECASE):
        return "нет строки исходника или координат потока"
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True, help="папка собранных бинарников")
    parser.add_argument("--sanitizer", default="compute-sanitizer", help="путь к Compute Sanitizer")
    parser.add_argument("--timeout", type=positive_seconds, default=20.0,
                        help="ограничение одного запуска в секундах (по умолчанию 20)")
    args = parser.parse_args(argv)
    build = args.build.resolve()
    cases = [(name, name, broken) for name in COUNTS for broken in (False, True)]
    cases.insert(4, ("memcheck", "initcheck", True))
    failures = 0
    for tool, name, broken in cases:
        command = ["timeout", "--signal=TERM", "--kill-after=5s", f"{args.timeout}s",
                   args.sanitizer, "--tool", tool, "--error-exitcode", "99"]
        if tool == "racecheck":
            # analysis по умолчанию не показывает координаты участников конфликта.
            command.extend(["--racecheck-report", "all"])
        command.append(str(build / name))
        if broken:
            command.append("--broken")
        print(f"=== {tool}: {name} {'--broken' if broken else 'исправлен'} ===", flush=True)
        print(shlex.join(command), flush=True)
        try:
            result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    encoding="utf-8", errors="replace", check=False)
        except OSError as error:
            print(f"FAIL: не удалось запустить проверку: {error}")
            return 1
        # Сохраняем весь вывод, а не только строки, совпавшие с шаблоном.
        print(result.stdout, end="" if result.stdout.endswith("\n") else "\n")
        reason = problem(tool, name, broken, result.returncode, result.stdout)
        print(f"Код {result.returncode}; {'FAIL: ' + reason if reason else 'PASS'}", flush=True)
        failures += reason is not None
        if result.returncode < 0 or result.returncode in STOP_CODES:
            print("Проверка остановлена. После таймаута проверь GPU перед новым запуском.")
            return 1
    print(f"Проверено запусков: {len(cases)}, не принято: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
