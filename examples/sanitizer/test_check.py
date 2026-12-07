"""Локальные тесты проверяющего скрипта, не измерения и не вывод GPU."""

import contextlib
import importlib.util
import io
from pathlib import Path
import subprocess
import unittest
from unittest import mock


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("sanitizer_check", HERE / "check.py")
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)


# Искусственные строки проверяют только правила приёмки, не работу Sanitizer.
DIAGNOSTICS = {
    "memcheck": "Invalid __global__ write of size 4 bytes",
    "racecheck": "Race reported between Write access and Read access to shared memory",
    "initcheck": "Uninitialized __global__ memory read of size 4 bytes",
    "synccheck": "Divergent thread(s) in block",
}
COUNTS = {"memcheck": 1024, "racecheck": 64, "initcheck": 256, "synccheck": 64}


def output(tool, broken=False):
    summary = "RACECHECK" if tool == "racecheck" else "ERROR"
    if broken:
        return (f"========= {DIAGNOSTICS[tool]}\n"
                "========= at /synthetic/example.cu:22 by thread (0,0,0) in block (0,0,0)\n"
                f"========= {summary} SUMMARY: 3 errors\n")
    return (f"CPU: проверено {COUNTS[tool]} элементов, несовпадений 0 — PASS\n"
            f"========= {summary} SUMMARY: 0 errors\n")


class AcceptanceTests(unittest.TestCase):
    def test_all_four_pairs_accept_clean_and_diagnosed_broken(self):
        for tool in DIAGNOSTICS:
            for code in (1, 2, 99):
                with self.subTest(tool=tool, code=code):
                    self.assertIsNone(check.problem(tool, tool, False, 0, output(tool)))
                    self.assertIsNone(check.problem(tool, tool, True, code, output(tool, True)))

    def test_clean_requires_zero_exit_summary_and_full_cpu_check(self):
        cases = [
            (1, output("memcheck")),
            (0, "CPU: проверено 1024 элементов, несовпадений 0 — PASS"),
            (0, output("memcheck").replace("SUMMARY: 0", "SUMMARY: 1")),
            (0, output("memcheck").replace("1024", "256")),
            (0, output("memcheck").replace("PASS", "FAIL")),
            (0, output("memcheck") + "========= ERROR SUMMARY: 1 error\n"),
        ]
        for code, text in cases:
            with self.subTest(code=code, text=text):
                self.assertIsNotNone(check.problem("memcheck", "memcheck", False, code, text))

    def test_broken_requires_nonzero_exit_summary_and_specific_diagnostic(self):
        for tool in DIAGNOSTICS:
            cases = [
                (0, output(tool, True)),
                (99, output(tool)),
                (99, "========= ERROR SUMMARY: 1 error\n"),
                (1, "CUDA initialization failed\n"),
                (99, output(tool, True).replace("example.cu:22", "unknown")),
                (99, output(tool, True).replace("thread (0,0,0)", "unknown")),
            ]
            for code, text in cases:
                with self.subTest(tool=tool, code=code, text=text):
                    self.assertIsNotNone(check.problem(tool, tool, True, code, text))

    def test_racecheck_accepts_measured_hazard_threads(self):
        text = ("========= Error: Potential RAW hazard detected at __shared__ 0x0 in block (0,0,0) :\n"
                "=========     Write Thread (0,0,0) at Exchange+0x90 in example.cu:22\n"
                "=========     Read Thread (32,0,0) at Exchange+0xe0 in example.cu:26\n"
                "========= RACECHECK SUMMARY: 1 hazard displayed (1 error, 0 warnings)\n")
        self.assertIsNone(check.problem("racecheck", "racecheck", True, 99, text))
        self.assertIsNotNone(check.problem("racecheck", "racecheck", True, 99,
                                           text.replace("Thread", "participant")))

    def test_synccheck_accepts_measured_warp_divergence_with_source_and_thread(self):
        text = ("========= Barrier error detected. Divergent thread(s) in warp.\n"
                "=========     at Transform(const int *, int *, bool)+0xe0 in example.cu:26\n"
                "=========     by thread (1,0,0) in block (0,0,0)\n"
                "========= ERROR SUMMARY: 32 errors\n")
        self.assertIsNone(check.problem("synccheck", "synccheck", True, 99, text))
        for code in (0, 124, 137):
            self.assertIsNotNone(check.problem("synccheck", "synccheck", True, code, text))

    def test_timeout_and_signal_are_not_diagnostics_even_with_report(self):
        for code in (124, 137, -9, -15):
            with self.subTest(code=code):
                self.assertIsNotNone(check.problem("synccheck", "synccheck", True,
                                                   code, output("synccheck", True)))

    def test_initcheck_broken_memcheck_accepts_cpu_mismatch_but_not_tool_failure(self):
        text = "CPU: FAIL\n========= ERROR SUMMARY: 0 errors\n"
        for code in (0, 1):
            self.assertIsNone(check.problem("memcheck", "initcheck", True, code, text))
        for code in (2, 99, 124, 137):
            self.assertIsNotNone(check.problem("memcheck", "initcheck", True, code, text))
        self.assertIsNotNone(check.problem("memcheck", "initcheck", True, 1,
                                          text.replace("SUMMARY: 0", "SUMMARY: 1")))


class RunnerTests(unittest.TestCase):
    def fake_run(self, command, **kwargs):
        self.commands.append(command)
        tool = command[command.index("--tool") + 1]
        name = Path(command[-2] if command[-1] == "--broken" else command[-1]).name
        broken = command[-1] == "--broken"
        text = output(tool, broken)
        code = 99 if broken else 0
        if tool == "memcheck" and name == "initcheck":
            text = "CPU: FAIL\n========= ERROR SUMMARY: 0 errors\n"
            code = 1
        return subprocess.CompletedProcess(command, code, stdout=text)

    def test_runs_all_pairs_and_extra_memcheck_with_bounded_commands(self):
        self.commands = []
        with mock.patch.object(check.subprocess, "run", side_effect=self.fake_run), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(check.main(["--build", "/synthetic/build", "--sanitizer",
                                         "/synthetic/compute-sanitizer", "--timeout", "7"]), 0)
        self.assertEqual(len(self.commands), 9)
        for command in self.commands:
            self.assertEqual(command[:5], ["timeout", "--signal=TERM", "--kill-after=5s",
                                           "7.0s", "/synthetic/compute-sanitizer"])
            self.assertEqual(command[command.index("--error-exitcode") + 1], "99")
            if command[command.index("--tool") + 1] == "racecheck":
                self.assertIn("--racecheck-report", command)
                self.assertEqual(command[command.index("--racecheck-report") + 1], "all")
        pairs = [(cmd[cmd.index("--tool") + 1],
                  Path(cmd[-2] if cmd[-1] == "--broken" else cmd[-1]).name,
                  cmd[-1] == "--broken") for cmd in self.commands]
        for tool in DIAGNOSTICS:
            self.assertIn((tool, tool, False), pairs)
            self.assertIn((tool, tool, True), pairs)
        self.assertIn(("memcheck", "initcheck", True), pairs)

    def test_tool_failure_fails_suite(self):
        failed = subprocess.CompletedProcess([], 1, stdout="CUDA initialization failed\n")
        with mock.patch.object(check.subprocess, "run", return_value=failed), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(check.main(["--build", "/synthetic/build"]), 1)

    def test_timeout_stops_suite_without_starting_more_gpu_work(self):
        failed = subprocess.CompletedProcess([], 124, stdout=output("synccheck", True))
        with mock.patch.object(check.subprocess, "run", return_value=failed) as run, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(check.main(["--build", "/synthetic/build"]), 1)
        run.assert_called_once()

    def test_missing_tool_is_clear_failure_without_traceback(self):
        with mock.patch.object(check.subprocess, "run", side_effect=FileNotFoundError("timeout")), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(check.main(["--build", "/synthetic/build"]), 1)
        self.assertIn("timeout", out.getvalue())
        self.assertNotIn("Traceback", out.getvalue())

    def test_nonpositive_timeout_is_rejected_before_running(self):
        for value in ("0", "-1", "nan", "inf"):
            with self.subTest(value=value), mock.patch.object(check.subprocess, "run") as run, \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                check.main(["--build", "/synthetic/build", "--timeout", value])
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
