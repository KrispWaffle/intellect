#!/usr/bin/env python3
"""Run a CUDA test with process-local library discovery and prerequisite checks."""
import argparse
import ctypes
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bin-dir', required=True)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--hardware', action='store_true')
    parser.add_argument('--require', action='store_true')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == '--':
        command = command[1:]
    if not command:
        parser.error('missing test command')
    args.bin_dir = str(Path(args.bin_dir).resolve())
    env = os.environ.copy()
    env['PATH'] = args.bin_dir + os.pathsep + env.get('PATH', '')
    Path(args.cache).mkdir(parents=True, exist_ok=True)
    env['CUDA_CACHE_PATH'] = args.cache
    if os.name == 'nt':
        directory = None
        try:
            directory = os.add_dll_directory(args.bin_dir)
            libraries = list(Path(args.bin_dir).glob('nvrtc64_*.dll'))
            libraries = [p for p in libraries if '.alt.' not in p.name]
            builtins = list(Path(args.bin_dir).glob('nvrtc-builtins64_*.dll'))
            if not libraries or not builtins:
                raise OSError('NVRTC or NVRTC builtins DLL is missing')
            loaded = [ctypes.WinDLL(str(p)) for p in (libraries[0], builtins[0])]
            if args.hardware:
                loaded.append(ctypes.WinDLL('nvcuda.dll'))
        except OSError as error:
            print(f'CUDA prerequisite unavailable: {error}', flush=True)
            return 1 if args.require or not args.hardware else 77
        finally:
            if directory is not None:
                directory.close()
    elif sys.platform.startswith('linux') and args.hardware:
        try:
            loaded = [ctypes.CDLL('libcuda.so.1')]
        except OSError as error:
            print(f'CUDA prerequisite unavailable: {error}', flush=True)
            return 1 if args.require else 77
    result = subprocess.run(command, env=env)
    if result.returncode == 77 and args.require:
        print('Required CUDA test reported unavailable prerequisites', flush=True)
        return 1
    return result.returncode


if __name__ == '__main__':
    sys.exit(main())
