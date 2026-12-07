"""Проверки интерфейса, полной сверки и путей передачи данных."""

import contextlib
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("torch_roundtrip_example", HERE / "example.py")
example = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(example)

try:
    import torch
except ImportError:
    torch = None


class Tensor:
    def __init__(self, values, device="cpu", transfers=None):
        self.values = list(values)
        self.device = device
        self.transfers = transfers if transfers is not None else []

    def to(self, device):
        self.transfers.append((self.device, device, len(self.values)))
        return Tensor(self.values, device, self.transfers)

    def __mul__(self, number):
        return Tensor([x * number for x in self.values], self.device, self.transfers)

    def __add__(self, number):
        return Tensor([x + number for x in self.values], self.device, self.transfers)


class FakeCuda:
    def __init__(self, available):
        self.available = available

    def is_available(self):
        return self.available

    def synchronize(self):
        pass


class ExecutionTests(unittest.TestCase):
    def test_modes_compute_the_same_complete_result_and_transfer_whole_tensor(self):
        fake_torch = mock.Mock(cuda=FakeCuda(True))
        outputs = []
        for mode in ("cpu", "roundtrip", "resident"):
            data = Tensor([-3.0, -0.25, 0.0, 0.5, 3.0])
            result = example.calculate(fake_torch, data, 4, mode)
            outputs.append(result.values)
            self.assertEqual(result.device, "cpu")
            expected = {"cpu": 0, "roundtrip": 8, "resident": 2}[mode]
            self.assertEqual(len(data.transfers), expected)
            self.assertTrue(all(size == 5 for _, _, size in data.transfers))
            if mode != "cpu":
                self.assertEqual(data.transfers[0][:2], ("cpu", "cuda"))
                self.assertEqual(data.transfers[-1][:2], ("cuda", "cpu"))
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0], outputs[2])
        expected_values = [-3.0, -0.25, 0.0, 0.5, 3.0]
        for _ in range(4):
            expected_values = [value * 0.99 + 0.01 for value in expected_values]
        self.assertEqual(outputs[0], expected_values)

    def test_cuda_mode_without_cuda_has_clear_error(self):
        for mode in ("roundtrip", "resident"):
            with self.subTest(mode=mode), self.assertRaisesRegex(RuntimeError, "CUDA"):
                example.calculate(mock.Mock(cuda=FakeCuda(False)), Tensor([1]), 2, mode)

    @unittest.skipIf(torch is None, "PyTorch не установлен")
    def test_real_cpu_complete_result(self):
        values = torch.tensor([-2.0, -1.0, 0.0, 0.5, 2.0])
        actual = example.calculate(torch, values, 3, "cpu")
        expected = values.clone()
        for _ in range(3):
            expected = expected * 0.99 + 0.01
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(values, torch.tensor([-2.0, -1.0, 0.0, 0.5, 2.0])))

    @unittest.skipIf(torch is None or not torch.cuda.is_available(), "CUDA/PyTorch недоступны")
    def test_real_cuda_modes_match_full_cpu_result(self):
        values = torch.linspace(-2, 2, 8192)
        expected = example.calculate(torch, values, 4, "cpu")
        for mode in ("roundtrip", "resident"):
            with self.subTest(mode=mode):
                actual = example.calculate(torch, values, 4, mode)
                self.assertEqual(actual.device.type, "cpu")
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


class CliTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-S", str(HERE / "example.py"), *args],
                              text=True, capture_output=True, check=False)

    def test_help_works_without_importing_torch(self):
        result = self.run_cli("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("roundtrip", result.stdout)
        self.assertIn("resident", result.stdout)
        self.assertIn("--nvtx", result.stdout)

    def test_bad_arguments_fail_before_importing_torch(self):
        for args in (("--size", "0"), ("--iterations", "-1"), ("--mode", "other")):
            with self.subTest(args=args):
                result = self.run_cli(*args)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("PyTorch не установлен", result.stderr)

    def test_missing_torch_is_reported(self):
        result = self.run_cli("--mode", "cpu")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("PyTorch", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_cuda_unavailable_is_reported_by_cli(self):
        fake_torch = mock.Mock(cuda=FakeCuda(False))
        for mode in ("roundtrip", "resident"):
            with self.subTest(mode=mode), mock.patch.dict(sys.modules, {"torch": fake_torch}):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    result = example.main(["--mode", mode, "--size", "5", "--iterations", "2"])
                self.assertNotEqual(result, 0)
                self.assertIn("CUDA", stderr.getvalue())

    def test_cli_reports_measured_output_and_full_comparison(self):
        for mode in ("cpu", "roundtrip", "resident"):
            with self.subTest(mode=mode):
                fake_torch = mock.Mock(cuda=FakeCuda(True))
                fake_torch.linspace.return_value = Tensor([-1.0, 0.0, 1.0])
                fake_torch.allclose.side_effect = lambda result, expected, **kwargs: (
                    len(result.values) == 3 and result.values == expected.values
                )
                stdout = io.StringIO()
                with mock.patch.dict(sys.modules, {"torch": fake_torch}), contextlib.redirect_stdout(stdout):
                    status = example.main(["--mode", mode, "--size", "3", "--iterations", "2"])
                self.assertEqual(status, 0)
                self.assertIn(f"Режим: {mode}", stdout.getvalue())
                self.assertIn("Размер: 3", stdout.getvalue())
                self.assertIn("Итерации: 2", stdout.getvalue())
                self.assertIn("Полное время:", stdout.getvalue())
                self.assertIn("Полная сверка с CPU: PASS", stdout.getvalue())
                fake_torch.allclose.assert_called_once()

    def test_cuda_nvtx_marks_measured_run_and_synchronization_only(self):
        events = []
        fake_torch = mock.Mock(cuda=FakeCuda(True))
        fake_torch.cuda.synchronize = lambda: events.append("sync")
        fake_torch.cuda.nvtx = mock.Mock()
        fake_torch.cuda.nvtx.range_push.side_effect = lambda name: events.append(name)
        fake_torch.cuda.nvtx.range_pop.side_effect = lambda: events.append("pop")
        fake_torch.linspace.return_value = Tensor([1.0])
        fake_torch.allclose.return_value = True
        original = example.calculate

        def recording_calculate(*args):
            events.append("calculate_" + args[-1])
            return original(*args)

        with mock.patch.dict(sys.modules, {"torch": fake_torch}), \
                mock.patch.object(example, "calculate", side_effect=recording_calculate), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(example.main(["--mode", "resident", "--size", "1",
                                           "--iterations", "2", "--nvtx"]), 0)
        self.assertEqual(events, ["calculate_resident", "sync", "measured_resident",
                                  "calculate_resident", "sync", "pop", "calculate_cpu"])

    def test_comparison_failure_returns_nonzero(self):
        fake_torch = mock.Mock(cuda=FakeCuda(True))
        fake_torch.linspace.return_value = Tensor([1.0])
        fake_torch.allclose.return_value = False
        with mock.patch.dict(sys.modules, {"torch": fake_torch}), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(example.main(["--size", "1", "--iterations", "1"]), 1)
        self.assertIn("FAIL", out.getvalue())

    def test_nvtx_is_not_allowed_on_cpu(self):
        result = self.run_cli("--mode", "cpu", "--nvtx")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--nvtx", result.stderr)


if __name__ == "__main__":
    unittest.main()
