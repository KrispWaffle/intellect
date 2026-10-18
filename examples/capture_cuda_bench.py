#!/usr/bin/env python3
"""Capture a fresh finite CUDA benchmark and its build provenance.

Run through the project's intellect-build mutex. Example:
  python examples/capture_cuda_bench.py --build-dir build/cuda-msvc \
    --output-dir .enma/perf-comparison/paired -- --require --verify-corpus --schedule all

Without --schedule the benchmark measures only the baseline schedule.

Configuration-only edits can leave old archives after an incremental build.
If freshness rejects them, rebuild/relink with cmake --build BUILD --config Release
--target example_cuda_bench --clean-first before capturing.
"""
import argparse
import ctypes
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]


def local(path):
    path = path.resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f'path must be inside the project: {path}')
    return path


def digest(path):
    stat = path.stat()
    return {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def source_paths():
    return sorted({ROOT / 'CMakeLists.txt', ROOT / 'examples/CMakeLists.txt',
                   ROOT / 'examples/cuda_bench.cpp', Path(__file__),
                   ROOT / 'examples/test_cuda_bench.py',
                   ROOT / 'src/tests/numeric_cases.cpp', ROOT / 'src/tests/numeric_cases.hpp',
                   ROOT / 'src/tests/reference.hpp',
                   *ROOT.glob('src/*.cpp'), *ROOT.glob('src/*.hpp'),
                   *ROOT.glob('src/render/*pp'), *ROOT.glob('cmake/**/*.cmake')})


def read_cache(build):
    cache = {}
    for line in (build / 'CMakeCache.txt').read_text().splitlines():
        match = re.match(r'([^/#][^:]*):[^=]*=(.*)', line)
        if match:
            cache[match[1]] = match[2]
    return cache


def path_key(path):
    path = path.resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def compiler_identity(path, cache):
    text = path.read_text()
    settings = dict(re.findall(r'set\((CMAKE_CXX_COMPILER(?:_ID|_VERSION)?) "([^"]*)"\)', text))
    compiler = Path(settings['CMAKE_CXX_COMPILER']).resolve()
    if cache.get('CMAKE_CXX_COMPILER') and Path(cache['CMAKE_CXX_COMPILER']).resolve() != compiler:
        raise RuntimeError('compiler in CMake cache does not match compiler configuration')
    identity, version = settings['CMAKE_CXX_COMPILER_ID'], settings['CMAKE_CXX_COMPILER_VERSION']
    options = {'MSVC': [], 'GNU': ['-dumpfullversion', '-dumpversion'],
               'Clang': ['--version'], 'AppleClang': ['--version']}
    if identity not in options:
        raise RuntimeError('unsupported compiler provenance: ' + identity)
    result = subprocess.run([str(compiler), *options[identity]], text=True, capture_output=True, timeout=30)
    text = result.stdout + result.stderr
    pattern = {'MSVC': r'\bVersion\s+([\d.]+)', 'GNU': r'^\s*([\d.]+)',
               'Clang': r'clang version\s+([\d.]+)', 'AppleClang': r'clang version\s+([\d.]+)'}[identity]
    match = re.search(pattern, text, re.I)
    def parts(value):
        result = list(map(int, value.split('.')))
        while len(result) > 1 and result[-1] == 0:
            result.pop()
        return result
    if not match or parts(version) != parts(match[1]):
        raise RuntimeError('installed compiler version does not match CMake compiler configuration')
    return {'path': str(compiler), 'id': identity, 'version': version,
            'reported_version': match[1], **digest(compiler)}


def build_provenance(build, config, exe, paths):
    inputs = {p for p in paths if p.suffix in ('.cpp', '.hpp', '.h', '.cmake') or p.name == 'CMakeLists.txt'}
    newest = max(inputs, key=lambda p: p.stat().st_mtime_ns)
    if exe.stat().st_mtime_ns <= newest.stat().st_mtime_ns:
        raise RuntimeError(f'stale build: {exe} is not newer than {newest}; clean rebuild/relink example_cuda_bench and intellect_core')
    cache = read_cache(build)
    if Path(cache.get('CMAKE_HOME_DIRECTORY', '')).resolve() != ROOT:
        raise RuntimeError('CMake source directory does not match this project')
    if Path(cache.get('CMAKE_CACHEFILE_DIR', '')).resolve() != build:
        raise RuntimeError('CMake cache directory does not match the selected build')
    configurations = cache.get('CMAKE_CONFIGURATION_TYPES', '').split(';')
    if cache.get('CMAKE_CONFIGURATION_TYPES'):
        if config not in configurations or exe.parent.name != config:
            raise RuntimeError('benchmark binary does not match the requested CMake configuration')
    elif cache.get('CMAKE_BUILD_TYPE') != config:
        raise RuntimeError('CMake build type does not match the requested configuration')
    version = '.'.join(cache.get('CMAKE_CACHE_' + part + '_VERSION', '') for part in ('MAJOR', 'MINOR', 'PATCH'))
    compiler_file = build / 'CMakeFiles' / version / 'CMakeCXXCompiler.cmake'
    files = {build / 'CMakeCache.txt', compiler_file}
    compiler = compiler_identity(compiler_file, cache)
    library_name = 'intellect_core.lib' if compiler['id'] == 'MSVC' else 'libintellect_core.a'
    generator = cache.get('CMAKE_GENERATOR', '')
    if generator.startswith('Visual Studio'):
        files.update((build / 'examples/example_cuda_bench.vcxproj', build / 'intellect_core.vcxproj'))
        library = build / config / 'intellect_core.lib'
        object_dirs = [build / 'intellect_core.dir' / config, build / 'examples/example_cuda_bench.dir' / config]
    elif generator.startswith('Ninja'):
        files.update((build / 'build.ninja', build / 'CMakeFiles/rules.ninja'))
        files.update((build / 'CMakeFiles').glob('*.ninja'))
        if cache.get('CMAKE_CONFIGURATION_TYPES'):
            files.add(build / f'build-{config}.ninja')
        library = build / config / library_name if cache.get('CMAKE_CONFIGURATION_TYPES') else build / library_name
        object_dirs = [build / 'CMakeFiles/intellect_core.dir', build / 'examples/CMakeFiles/example_cuda_bench.dir']
    elif 'Makefiles' in generator:
        files.update((build / 'Makefile', build / 'CMakeFiles/Makefile.cmake', build / 'CMakeFiles/Makefile2'))
        object_dirs = [build / 'CMakeFiles/intellect_core.dir', build / 'examples/CMakeFiles/example_cuda_bench.dir']
        for directory in object_dirs:
            files.update(directory / name for name in ('build.make', 'flags.make', 'link.txt', 'DependInfo.cmake'))
        library = build / library_name
    else:
        raise RuntimeError('unsupported build provenance generator: ' + generator)
    for directory in (build, build / 'examples'):
        for pattern in ('*.props', '*.targets'):
            files.update(directory.glob(pattern))
    for key in ('CMAKE_TOOLCHAIN_FILE', 'CMAKE_PROJECT_TOP_LEVEL_INCLUDES', 'CMAKE_CXX_COMPILER_LAUNCHER'):
        for name in filter(None, cache.get(key, '').split(';')[:1] if key.endswith('LAUNCHER') else cache.get(key, '').split(';')):
            resolved = shutil.which(name) if key.endswith('LAUNCHER') else name
            if not resolved:
                raise RuntimeError('cannot locate build input: ' + name)
            files.add(Path(resolved).resolve())
    for key in ('CMAKE_AR', 'CMAKE_LINKER', 'CMAKE_COMMAND', 'CMAKE_MAKE_PROGRAM',
                'CUDA_cuda_driver_LIBRARY', 'CUDA_nvrtc_LIBRARY'):
        if cache.get(key) and cache[key] != ':':
            files.add(Path(cache[key]).resolve())
    files.add(Path(compiler['path']))
    if cache.get('CUDAToolkit_BIN_DIR'):
        include = Path(cache['CUDAToolkit_BIN_DIR']).parent / 'include'
        files.update(include / name for name in ('cuda.h', 'nvrtc.h'))
    inputs.update(files)
    newest = max(inputs, key=lambda p: p.stat().st_mtime_ns)
    # A reconfigure can leave an unchanged archive behind. Relink both targets before claiming its settings.
    for artifact in (exe, library):
        if artifact.stat().st_mtime_ns <= newest.stat().st_mtime_ns:
            raise RuntimeError(f'stale build: {artifact} is not newer than {newest}; clean rebuild/relink example_cuda_bench and intellect_core')
    if exe.stat().st_mtime_ns <= library.stat().st_mtime_ns:
        raise RuntimeError('stale benchmark binary: relink against the current intellect_core library')
    objects = set()
    for directory, artifact in zip(object_dirs, (library, exe)):
        selected = {p for p in directory.rglob('*') if p.suffix in ('.obj', '.o')}
        if not selected:
            raise RuntimeError('missing build object inputs: ' + str(directory))
        if any(p.stat().st_mtime_ns >= artifact.stat().st_mtime_ns for p in selected):
            raise RuntimeError('stale build: object inputs are newer than ' + str(artifact))
        objects.update(selected)
    inputs.update(objects)
    return {'configuration': config, 'generator': generator, 'compiler': compiler,
            'inputs': {path_key(p): digest(p) for p in sorted(inputs)},
            'library': {'path': path_key(library), **digest(library)},
            'freshness': {'checked': True, 'newest_dependency': path_key(newest),
                'binary_newer_than_all_cpp_hpp_dependencies': True,
                'artifacts_newer_than_build_inputs': True,
                'binary_newer_than_library': True}}


def cuda_metadata(bin_dir, device):
    directory = os.add_dll_directory(str(bin_dir)) if os.name == 'nt' else None
    try:
        if os.name == 'nt':
            nvrtc_path = next(p for p in sorted(bin_dir.glob('nvrtc64_*.dll')) if '.alt.' not in p.name)
            rtc = ctypes.CDLL(str(nvrtc_path))
            driver = ctypes.WinDLL('nvcuda.dll')
        else:
            nvrtc_path = next(iter(sorted(bin_dir.parent.glob('lib*/libnvrtc.so*'))))
            rtc = ctypes.CDLL(str(nvrtc_path))
            driver = ctypes.CDLL('libcuda.so.1')
        def call(library, name, *values):
            code = getattr(library, name)(*values)
            if code:
                raise RuntimeError(f'{name} failed with {code}')
        major, minor, count, version, dev = (ctypes.c_int() for _ in range(5))
        call(rtc, 'nvrtcVersion', ctypes.byref(major), ctypes.byref(minor))
        call(rtc, 'nvrtcGetNumSupportedArchs', ctypes.byref(count))
        archs = (ctypes.c_int * count.value)()
        call(rtc, 'nvrtcGetSupportedArchs', archs)
        call(driver, 'cuInit', 0)
        call(driver, 'cuDriverGetVersion', ctypes.byref(version))
        call(driver, 'cuDeviceGet', ctypes.byref(dev), device)
        name, identity = ctypes.create_string_buffer(256), ctypes.create_string_buffer(16)
        call(driver, 'cuDeviceGetName', name, len(name), dev)
        call(driver, 'cuDeviceGetUuid', identity, dev)
        # Attribute numbers are read from the SDK used to build this target.
        header = (bin_dir.parent / 'include/cuda.h').read_text()
        compute = []
        for part in ('MAJOR', 'MINOR'):
            attribute = int(re.search(r'CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_' + part + r'\s*=\s*(\d+)', header)[1])
            value = ctypes.c_int()
            call(driver, 'cuDeviceGetAttribute', ctypes.byref(value), attribute, dev)
            compute.append(value.value)
        target = max(a for a in archs if a <= compute[0] * 10 + compute[1])
        runtime = (ROOT / 'src/cuda_jit.cpp').read_text()
        options = re.search(r'const char \*opts\[\]\s*=\s*\{(.*?)\};', runtime, re.S)
        if not options or 'arch.c_str()' not in options[1]:
            raise RuntimeError('NVRTC option layout changed; update benchmark capture')
        flags = ['--gpu-architecture=compute_' + str(target),
                 *re.findall(r'"(--[^\"]+)"', options[1])]
        return {'ordinal': device, 'name': name.value.decode(),
                'uuid': str(uuid.UUID(bytes=identity.raw)), 'compute_capability': compute,
                'driver_api': version.value, 'nvrtc_version': [major.value, minor.value],
                'nvrtc_library': {'path': str(nvrtc_path), **digest(nvrtc_path)},
                'nvrtc_supported_archs': list(archs), 'nvrtc_flags': flags}
    finally:
        if directory is not None:
            directory.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--config', default='Release')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--expect-core', type=Path,
                        help='initial-state.json to prove no core edits before this scalar baseline')
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    build, output = local(args.build_dir), local(args.output_dir)
    arguments = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
    if any(a in ('--output-dir', '--help', '--self-test') or a.startswith('--output-dir=') for a in arguments):
        parser.error('the capture owns --output-dir and requires a benchmark run')
    if output.exists() and any(output.iterdir()):
        parser.error('output directory must be new or empty')
    cache = read_cache(build)
    if cache.get('INTELLECT_ENABLE_CUDA') != 'ON':
        parser.error('capture needs a CUDA-enabled build')
    exe = build / 'examples' / ('cuda_bench.exe' if os.name == 'nt' else 'cuda_bench')
    if not exe.is_file():
        exe = exe.parent / args.config / exe.name
    exe = local(exe)
    paths = source_paths()
    before = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    provenance = build_provenance(build, args.config, exe, paths)
    initial = json.loads(local(args.expect_core).read_text()) if args.expect_core else None
    if initial:
        for path, record in initial['core'].items():
            if digest(ROOT / path)['sha256'] != record['sha256']:
                raise RuntimeError('core changed before scalar baseline: ' + path)
    output.mkdir(parents=True, exist_ok=True)
    results = output / 'results'
    environment = os.environ.copy()
    bin_dir = Path(cache['CUDAToolkit_BIN_DIR'])
    environment['PATH'] = str(bin_dir) + os.pathsep + environment.get('PATH', '')
    environment['CUDA_CACHE_PATH'] = str(output / 'cuda-cache')
    command = [str(exe), *arguments, '--output-dir', str(results)]
    schedules = next((b for a, b in zip(arguments, arguments[1:]) if a == '--schedule'), 'baseline')
    manifest = {
        'schema_version': 1, 'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'kind': 'current implementation, schedules ' + schedules,
        'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'git_status': subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
        'command': command, 'build_command': ['cmake', '--build', str(build.relative_to(ROOT)),
            '--config', args.config, '--target', 'example_cuda_bench', '--parallel', '4'],
        'mutex': 'intellect-build (caller must hold)', 'sources': before, 'binary': digest(exe),
        'freshness': provenance['freshness'], 'build_provenance': provenance,
        'unchanged_core_against': str(args.expect_core) if initial else None,
        'platform': platform.platform(), 'python': sys.version,
        'cuda_environment': {k: environment.get(k) for k in ('CUDA_CACHE_PATH', 'CUDA_CACHE_DISABLE',
            'CUDA_VISIBLE_DEVICES', 'CUDA_MODULE_LOADING', 'CUDA_FORCE_PTX_JIT', 'CUDA_DISABLE_PTX_JIT')},
        'driver_cache_policy': 'fresh project-local directory, shared by modes within this capture',
        'timing_note': 'Compile wall includes validation, context setup, NVRTC and module load. GPU events include ordered stages, not copies. Whole-call wall includes allocation cleanup and runtime overhead. Component medians are independent and need not sum to wall.',
        'cmake_cache': {k: v for k, v in cache.items() if k.startswith(('CMAKE_CXX_', 'CMAKE_GENERATOR',
            'CUDAToolkit', 'INTELLECT_ENABLE_CUDA', 'INTELLECT_REQUIRE_CUDA'))}}
    for path in [build / 'CMakeCache.txt', build / 'build.ninja',
                 build / 'examples/example_cuda_bench.vcxproj', build / 'intellect_core.vcxproj',
                 *build.glob('CMakeFiles/*/CMakeCXXCompiler.cmake')]:
        if path.is_file():
            target = output / path.name
            shutil.copyfile(path, target)
            manifest.setdefault('build_files', {})[str(path.relative_to(ROOT))] = digest(path)
    for filename in ('cl.command.1.tlog', 'link.command.1.tlog'):
        # The generated tlog directory name is not stable across CMake versions.
        found = list((build / 'examples').glob(f'**/{args.config}/**/{filename}'))
        found = [p for p in found if 'example_cuda_bench.dir' in p.as_posix()]
        for index, path in enumerate(found):
            shutil.copyfile(path, output / f'{index}-{filename}')
    # Corpus verification compiles every case once per schedule, optimize setting and mode.
    result = subprocess.run(command, cwd=ROOT, env=environment, text=True, capture_output=True, timeout=3600)
    (output / 'stdout.csv').write_text(result.stdout)
    (output / 'stderr.txt').write_text(result.stderr)
    manifest['returncode'] = result.returncode
    manifest['finished_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    if result.returncode == 0:
        config = json.loads((results / 'config.json').read_text())
        manifest['cuda'] = cuda_metadata(bin_dir, config['device'])
        manifest['artifact_hashes'] = {p.relative_to(output).as_posix(): digest(p)
                                       for p in results.rglob('*') if p.is_file()}
        if shutil.which('nvidia-smi'):
            manifest['nvidia_smi'] = subprocess.check_output(['nvidia-smi',
                '--query-gpu=name,uuid,driver_version,memory.total,compute_cap',
                '--format=csv,noheader'], text=True).strip()
    manifest['sources_unchanged_during_run'] = before == {p.relative_to(ROOT).as_posix(): digest(p) for p in source_paths()}
    manifest['binary_unchanged_during_run'] = manifest['binary'] == digest(exe)
    try:
        manifest['build_unchanged_during_run'] = provenance == build_provenance(build, args.config, exe, source_paths())
    except (OSError, RuntimeError):
        manifest['build_unchanged_during_run'] = False
    (output / 'capture.json').write_text(json.dumps(manifest, indent=2) + '\n')
    if not all(manifest[key] for key in ('sources_unchanged_during_run', 'binary_unchanged_during_run', 'build_unchanged_during_run')):
        raise RuntimeError('source, binary or build inputs changed during measurement; discard this capture')
    print(result.stderr, end='')
    if result.returncode == 0:
        print(f'Saved {len(config["cases"])} workloads, schedules {config.get("schedule", schedules)}, '
              f'to {output.relative_to(ROOT)}')
        print('Device:', manifest['cuda']['name'], 'NVRTC:', manifest['cuda']['nvrtc_version'])
    return result.returncode


if __name__ == '__main__':
    raise SystemExit(main())
