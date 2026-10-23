"""Check CUDA test prerequisite routing and child failure propagation."""
import io
import os
from pathlib import Path
import sys
import types
import unittest
from contextlib import redirect_stdout
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import run_cuda_test as runner  # noqa: E402

SCRATCH = None


class CudaRunner(unittest.TestCase):
    def invoke(self, hardware=False, required=False, code=0, missing=False, linux=False):
        argv = ['run_cuda_test', '--bin-dir', str(SCRATCH), '--cache', str(SCRATCH / 'cache')]
        if hardware:
            argv.append('--hardware')
        if required:
            argv.append('--require')
        argv += ['--', 'fake-test', '--compile-only']
        dlls = [SCRATCH / 'nvrtc64_120_0.dll']
        builtins = [SCRATCH / 'nvrtc-builtins64_128.dll']
        def glob(path, pattern):
            return builtins if 'builtins' in pattern else dlls
        directory = mock.Mock()
        fake_os = types.SimpleNamespace(name='posix' if linux else 'nt',
                                        environ=os.environ, pathsep=':' if linux else ';',
                                        add_dll_directory=directory)
        with mock.patch.object(sys, 'argv', argv), \
                mock.patch.object(runner, 'os', fake_os), \
                mock.patch.object(sys, 'platform', 'linux' if linux else 'win32'), \
                mock.patch.object(Path, 'glob', glob), \
                mock.patch.object(runner.ctypes, 'WinDLL', create=True,
                                  side_effect=OSError('missing DLL') if missing else None) as win_load, \
                mock.patch.object(runner.ctypes, 'CDLL',
                                  side_effect=OSError('missing driver') if missing else None) as linux_load, \
                mock.patch.object(runner.subprocess, 'run', return_value=types.SimpleNamespace(returncode=code)) as run, \
                redirect_stdout(io.StringIO()):
            result = runner.main()
        if linux:
            win_load.assert_not_called()
            directory.assert_not_called()
        else:
            linux_load.assert_not_called()
        return result, linux_load if linux else win_load, run, directory

    def test_missing_hardware_skips_only_when_optional(self):
        self.assertEqual(self.invoke(hardware=True, missing=True)[0], 77)
        self.assertEqual(self.invoke(hardware=True, required=True, missing=True)[0], 1)
        self.assertEqual(self.invoke(missing=True)[0], 1)

    def test_compile_only_does_not_load_driver(self):
        result, load, run, _ = self.invoke()
        self.assertEqual(result, 0)
        self.assertFalse(any(call.args[0] == 'nvcuda.dll' for call in load.call_args_list))
        self.assertEqual(run.call_args.args[0], ['fake-test', '--compile-only'])
        self.assertEqual(run.call_args.kwargs['env']['CUDA_CACHE_PATH'], str(SCRATCH / 'cache'))

    def test_failures_are_not_skipped_and_required_skip_fails(self):
        for code in (1, 2, 127, -11):
            with self.subTest(code=code):
                self.assertEqual(self.invoke(hardware=True, code=code)[0], code)
        self.assertEqual(self.invoke(hardware=True, code=77)[0], 77)
        self.assertEqual(self.invoke(hardware=True, required=True, code=77)[0], 1)

    def test_linux_missing_hardware_skips_only_when_optional(self):
        for required, expected in ((False, 77), (True, 1)):
            with self.subTest(required=required):
                result, load, run, _ = self.invoke(hardware=True, required=required,
                                                 missing=True, code=127, linux=True)
                self.assertEqual(result, expected)
                load.assert_called_once_with('libcuda.so.1')
                run.assert_not_called()

    def test_linux_compile_only_does_not_load_driver(self):
        for required in (False, True):
            for code in (0, 1, 127):
                with self.subTest(required=required, code=code):
                    result, load, run, _ = self.invoke(required=required, missing=True,
                                                     code=code, linux=True)
                    self.assertEqual(result, code)
                    load.assert_not_called()
                    self.assertEqual(run.call_args.args[0], ['fake-test', '--compile-only'])
                    env = run.call_args.kwargs['env']
                    self.assertEqual(env.get('LD_LIBRARY_PATH'), os.environ.get('LD_LIBRARY_PATH'))
                    self.assertEqual(env['CUDA_CACHE_PATH'], str(SCRATCH / 'cache'))

    def test_linux_present_driver_preserves_child_errors(self):
        for required in (False, True):
            for code in (0, 1, 2, 127, -11):
                with self.subTest(required=required, code=code):
                    result, load, run, _ = self.invoke(hardware=True, required=required,
                                                     code=code, linux=True)
                    self.assertEqual(result, code)
                    load.assert_called_once_with('libcuda.so.1')
                    run.assert_called_once()

    def test_linux_required_child_skip_fails(self):
        for required, expected in ((False, 77), (True, 1)):
            with self.subTest(required=required):
                result, load, run, _ = self.invoke(hardware=True, required=required,
                                                 code=77, linux=True)
                self.assertEqual(result, expected)
                load.assert_called_once_with('libcuda.so.1')
                run.assert_called_once()


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('Usage: test_cuda_runner.py SCRATCH_DIR')
    SCRATCH = Path(sys.argv.pop(1)).resolve()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    unittest.main()
