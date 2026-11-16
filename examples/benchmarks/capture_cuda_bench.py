#!/usr/bin/env python3
"""Capture a fresh finite CUDA benchmark and its build provenance.

Run through the project's intellect-build mutex. Example:
  python examples/benchmarks/capture_cuda_bench.py --build-dir build/cuda-msvc \
    --output-dir .enma/perf-comparison/paired -- --require --verify-corpus --schedule all

Without --schedule the benchmark measures only the baseline schedule.

The native CPU schedule benchmark uses the same freshness checks:
  python examples/benchmarks/capture_cuda_bench.py --target cpu_schedule_bench --build-dir build/cuda-msvc \
    --output-dir .enma/perf-step5-benchmark/cpu-1 -- --cc C:/msys64/ucrt64/bin/gcc.exe --clang CLANG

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

ROOT = Path(__file__).resolve().parents[2]


def local(path):
    path = path.resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f'path must be inside the project: {path}')
    return path


def digest(path):
    stat = path.stat()
    return {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def verify_capture_artifacts(directory, *, require_manifest=False):
    """Verify every results file against its parent capture.json, returning the file count.

    An existing manifest is always enforced. Without one, return None unless
    require_manifest=True. That legacy path supports bare executable results and
    capture assembly, but proves no content integrity. Only saved artifact bytes
    are checked, not current source/build files or modification times.
    """
    directory = Path(directory).absolute()
    manifest_path = directory.parent / 'capture.json'
    if not manifest_path.exists() and not manifest_path.is_symlink():
        check(not require_manifest, 'missing capture manifest: ' + str(manifest_path))
        return None
    root = directory.parent.resolve()
    check(directory.name == 'results' and directory.resolve() == root / 'results',
          'invalid capture results directory')
    check(manifest_path.is_file() and manifest_path.resolve() == root / 'capture.json',
          'invalid capture manifest file')

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            check(key not in result, 'duplicate capture manifest key: ' + key)
            result[key] = value
        return result

    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'), object_pairs_hook=unique_object)
    except (OSError, ValueError, UnicodeError) as error:
        raise AssertionError('malformed capture manifest: ' + str(manifest_path)) from error
    check(isinstance(manifest, dict), 'malformed capture manifest: expected an object')
    check(type(manifest.get('schema_version')) is int and manifest['schema_version'] == 1,
          'malformed capture manifest: unsupported schema_version')
    check(type(manifest.get('returncode')) is int and manifest['returncode'] == 0,
          'malformed capture manifest: capture did not succeed')
    records = manifest.get('artifact_hashes')
    check(isinstance(records, dict) and records, 'malformed capture manifest: missing artifact_hashes')
    directory = root / 'results'
    paths, seen = {}, set()
    for key, record in records.items():
        parts = key.split('/')
        check(len(parts) >= 2 and parts[0] == 'results' and all(p and p not in ('.', '..') for p in parts)
              and not any(c in key for c in ('\\', ':', '\x00')),
              'invalid capture artifact path: ' + key)
        path = root.joinpath(*parts)
        resolved = path.resolve()
        check(resolved.is_relative_to(directory) and resolved == path,
              'capture artifact outside results or aliased: ' + key)
        check(resolved not in seen, 'duplicate capture artifact path: ' + key)
        seen.add(resolved)
        check(isinstance(record, dict) and isinstance(record.get('sha256'), str)
              and re.fullmatch('[0-9a-fA-F]{64}', record['sha256'])
              and all(type(record.get(k)) is int and record[k] >= 0 for k in ('bytes', 'mtime_ns')),
              'malformed capture artifact hash: ' + key)
        check(path.is_file(), 'missing capture artifact file: ' + key)
        paths[key] = path
    actual = set()
    for path in directory.rglob('*'):
        check(path.resolve().is_relative_to(directory) and path.resolve() == path,
              'capture artifact outside results or aliased: ' + str(path))
        if not path.is_dir():
            check(path.is_file(), 'invalid capture artifact file: ' + str(path))
            actual.add(path.relative_to(root).as_posix())
    check(set(records) == actual,
          'capture artifact coverage mismatch: ' + ', '.join(sorted(set(records) ^ actual)))
    for key, path in paths.items():
        content = path.read_bytes()
        check(hashlib.sha256(content).hexdigest() == records[key]['sha256'].lower(),
              'artifact SHA256 mismatch: ' + key)
        check(len(content) == records[key]['bytes'], 'artifact byte count mismatch: ' + key)
    return len(paths)


def library_sources():
    """The C++ files intellect_core is built from: everything under src/ but the CLI."""
    return [p for p in ROOT.glob('src/**/*pp') if not p.is_relative_to(ROOT / 'src/cli')]


def source_paths():
    return sorted({ROOT / 'CMakeLists.txt', ROOT / 'examples/CMakeLists.txt',
                   ROOT / 'examples/benchmarks/cuda_bench.cpp', ROOT / 'examples/benchmarks/aa_diagnostics.hpp',
                   ROOT / 'examples/benchmarks/cpu_schedule_bench.cpp', Path(__file__),
                   ROOT / 'tests/examples/test_cuda_bench.py',
                   ROOT / 'tests/support/numeric_cases.cpp', ROOT / 'tests/support/numeric_cases.hpp',
                   ROOT / 'tests/support/reference.hpp',
                   *library_sources(), *ROOT.glob('cmake/**/*.cmake')})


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


def build_provenance(build, config, exe, paths, target='cuda_bench'):
    inputs = {p for p in paths if p.is_file() and (p.suffix in ('.cpp', '.hpp', '.h', '.cmake') or p.name == 'CMakeLists.txt')}
    newest = max(inputs, key=lambda p: p.stat().st_mtime_ns)
    if exe.stat().st_mtime_ns <= newest.stat().st_mtime_ns:
        raise RuntimeError(f'stale build: {exe} is not newer than {newest}; clean rebuild/relink example_{target} and intellect_core')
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
        files.update((build / f'examples/example_{target}.vcxproj', build / 'intellect_core.vcxproj'))
        library = build / config / 'intellect_core.lib'
        object_dirs = [build / 'intellect_core.dir' / config, build / f'examples/example_{target}.dir' / config]
    elif generator.startswith('Ninja'):
        files.update((build / 'build.ninja', build / 'CMakeFiles/rules.ninja'))
        files.update((build / 'CMakeFiles').glob('*.ninja'))
        if cache.get('CMAKE_CONFIGURATION_TYPES'):
            files.add(build / f'build-{config}.ninja')
        library = build / config / library_name if cache.get('CMAKE_CONFIGURATION_TYPES') else build / library_name
        object_dirs = [build / 'CMakeFiles/intellect_core.dir', build / f'examples/CMakeFiles/example_{target}.dir']
    elif 'Makefiles' in generator:
        files.update((build / 'Makefile', build / 'CMakeFiles/Makefile.cmake', build / 'CMakeFiles/Makefile2'))
        object_dirs = [build / 'CMakeFiles/intellect_core.dir', build / f'examples/CMakeFiles/example_{target}.dir']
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
    for artifact in (exe, library):
        if artifact.stat().st_mtime_ns <= newest.stat().st_mtime_ns:
            raise RuntimeError(f'stale build: {artifact} is not newer than {newest}; clean rebuild/relink example_{target} and intellect_core')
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


def jit_metadata(arguments):
    """Explicit native JIT compilers and the flags JitKernel passes them."""
    def value(name):
        return next((b for a, b in zip(arguments, arguments[1:]) if a == name), None)
    backend = value('--backend') or 'both'
    wanted = {'c': ['--cc'], 'llvm': ['--clang'], 'both': ['--cc', '--clang']}.get(backend)
    if wanted is None:
        raise RuntimeError('unknown --backend for the CPU capture: ' + backend)
    compilers = {}
    for name in wanted:
        path = value(name)
        if not path:
            raise RuntimeError(f'CPU capture needs an explicit {name} so compiler provenance is exact')
        path = Path(shutil.which(path) or path).resolve()
        result = subprocess.run([str(path), '--version'], text=True, capture_output=True, timeout=30)
        compilers[name] = {'path': str(path), 'version': (result.stdout or result.stderr).splitlines()[:1],
                           **digest(path)}
    runtime = (ROOT / 'src/runtime/jit.cpp').read_text()
    flags = re.search(r'std::vector<fs::path> args\s*(?:=\s*)?\{(.*?)\};', runtime, re.S)
    if not flags or not re.fullmatch(r'\s*"-[^"\\]+"(?:\s*,\s*"-[^"\\]+")*\s*,?\s*', flags[1]):
        raise RuntimeError('JIT compiler flag layout changed; update benchmark capture')
    return {'backend': backend, 'compilers': compilers, 'flags': re.findall(r'"([^"]+)"', flags[1])}


def nvrtc_options(runtime, target):
    """Read the current runtime's complete option initializer; reject unknown expressions."""
    options = re.search(r'p->compiler_options\s*=\s*\{\s*"--gpu-architecture=compute_"\s*\+\s*'
                        r'std::to_string\(id\.compute_target\)\s*,(.*?)\};', runtime, re.S)
    if not options or not re.fullmatch(r'\s*"--[^"\\]+"(?:\s*,\s*"--[^"\\]+")*\s*,?\s*', options[1]):
        raise RuntimeError('NVRTC option layout changed; update benchmark capture')
    return ['--gpu-architecture=compute_' + str(target), *re.findall(r'"([^"]+)"', options[1])]


def cuda_metadata(bin_dir, device, runtime_dir=None):
    runtime_dir = runtime_dir or bin_dir
    directory = os.add_dll_directory(str(runtime_dir)) if os.name == 'nt' else None
    try:
        if os.name == 'nt':
            nvrtc_path = next(p for p in sorted(runtime_dir.glob('nvrtc64_*.dll')) if '.alt.' not in p.name)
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
        header = (bin_dir.parent / 'include/cuda.h').read_text(encoding='utf-8')
        compute = []
        for part in ('MAJOR', 'MINOR'):
            attribute = int(re.search(r'CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_' + part + r'\s*=\s*(\d+)', header)[1])
            value = ctypes.c_int()
            call(driver, 'cuDeviceGetAttribute', ctypes.byref(value), attribute, dev)
            compute.append(value.value)
        target = max(a for a in archs if a <= compute[0] * 10 + compute[1])
        runtime = (ROOT / 'src/backends/cuda/jit.cpp').read_text()
        flags = nvrtc_options(runtime, target)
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
    parser.add_argument('--target', choices=('cuda_bench', 'cpu_schedule_bench'), default='cuda_bench')
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    build, output = local(args.build_dir), local(args.output_dir)
    arguments = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
    if any(a in ('--output-dir', '--help', '--self-test') or a.startswith('--output-dir=') for a in arguments):
        parser.error('the capture owns --output-dir and requires a benchmark run')
    if output.exists() and any(output.iterdir()):
        parser.error('output directory must be new or empty')
    cache = read_cache(build)
    cpu = args.target == 'cpu_schedule_bench'
    # Match if(INTELLECT_ENABLE_CUDA), including TRUE written by JSON presets.
    cuda = cache.get('INTELLECT_CUDA_ENABLED', cache.get('INTELLECT_ENABLE_CUDA', '')).upper()
    if not cpu and (cuda in ('', '0', 'OFF', 'NO', 'FALSE', 'N', 'IGNORE', 'NOTFOUND') or cuda.endswith('-NOTFOUND')):
        parser.error('capture needs a CUDA-enabled build')
    exe = build / 'examples' / (args.target + ('.exe' if os.name == 'nt' else ''))
    if not exe.is_file():
        exe = exe.parent / args.config / exe.name
    exe = local(exe)
    paths = [p for p in source_paths() if p.is_file()]
    before = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    provenance = build_provenance(build, args.config, exe, paths, args.target)
    jit = jit_metadata(arguments) if cpu else None
    initial = json.loads(local(args.expect_core).read_text()) if args.expect_core else None
    if initial:
        for path, record in initial['core'].items():
            if digest(ROOT / path)['sha256'] != record['sha256']:
                raise RuntimeError('core changed before scalar baseline: ' + path)
    output.mkdir(parents=True, exist_ok=True)
    results = output / 'results'
    environment = os.environ.copy()
    bin_dir = Path(cache['CUDAToolkit_BIN_DIR']) if not cpu else None
    runtime_dir = Path(cache.get('INTELLECT_CUDA_RUNTIME_DIR', str(bin_dir))) if not cpu else None
    if not cpu:
        environment['PATH'] = str(runtime_dir) + os.pathsep + environment.get('PATH', '')
        environment['CUDA_CACHE_PATH'] = str(output / 'cuda-cache')
    command = [str(exe), *arguments, '--output-dir', str(results)]
    if cpu and '--work-root' not in arguments:
        command[1:1] = ['--work-root', str(output / 'jit-work')]
    schedules = 'scalar,block4,block8' if cpu else \
        next((b for a, b in zip(arguments, arguments[1:]) if a == '--schedule'), 'baseline')
    manifest = {
        'schema_version': 1, 'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'target': args.target, 'kind': 'current implementation, schedules ' + schedules,
        'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'git_status': subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
        'command': command, 'build_command': ['cmake', '--build', str(build.relative_to(ROOT)),
            '--config', args.config, '--target', 'example_' + args.target, '--parallel', '4'],
        'mutex': 'intellect-build (caller must hold)', 'sources': before, 'binary': digest(exe),
        'freshness': provenance['freshness'], 'build_provenance': provenance,
        'unchanged_core_against': str(args.expect_core) if initial else None,
        'platform': platform.platform(), 'python': sys.version,
        'cuda_environment': {k: environment.get(k) for k in ('CUDA_CACHE_PATH', 'CUDA_CACHE_DISABLE',
            'CUDA_VISIBLE_DEVICES', 'CUDA_MODULE_LOADING', 'CUDA_FORCE_PTX_JIT', 'CUDA_DISABLE_PTX_JIT')},
        'driver_cache_policy': 'fresh project-local directory, shared by modes within this capture',
        'timing_note': 'Public JitKernel::run_into latency per call, from batched calls; includes input validation and per-call scratch allocation, not kernel-only.' if cpu else 'Compile wall includes validation, context setup, NVRTC and module load. GPU events include ordered stages, not copies. Whole-call wall includes allocation cleanup and runtime overhead. Component medians are independent and need not sum to wall.',
        'jit': jit,
        'cmake_cache': {k: v for k, v in cache.items() if k.startswith(('CMAKE_CXX_', 'CMAKE_GENERATOR',
            'CUDAToolkit', 'INTELLECT_ENABLE_CUDA', 'INTELLECT_CUDA_ENABLED',
            'INTELLECT_REQUIRE_CUDA', 'INTELLECT_CUDA_RUNTIME_DIR'))}}
    for path in [build / 'CMakeCache.txt', build / 'build.ninja',
                 build / f'examples/example_{args.target}.vcxproj', build / 'intellect_core.vcxproj',
                 *build.glob('CMakeFiles/*/CMakeCXXCompiler.cmake')]:
        if path.is_file():
            target = output / path.name
            shutil.copyfile(path, target)
            manifest.setdefault('build_files', {})[str(path.relative_to(ROOT))] = digest(path)
    for filename in ('cl.command.1.tlog', 'link.command.1.tlog'):
        found = list((build / 'examples').glob(f'**/{args.config}/**/{filename}'))
        found = [p for p in found if f'example_{args.target}.dir' in p.as_posix()]
        for index, path in enumerate(found):
            shutil.copyfile(path, output / f'{index}-{filename}')
    result = subprocess.run(command, cwd=ROOT, env=environment, text=True, capture_output=True, timeout=3600)
    (output / 'stdout.csv').write_text(result.stdout)
    (output / 'stderr.txt').write_text(result.stderr)
    manifest['returncode'] = result.returncode
    manifest['finished_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    if result.returncode == 0:
        config = json.loads((results / 'config.json').read_text())
        if not cpu:
            manifest['cuda'] = cuda_metadata(bin_dir, config['device'], runtime_dir)
        manifest['artifact_hashes'] = {p.relative_to(output).as_posix(): digest(p)
                                       for p in results.rglob('*') if p.is_file()}
        if shutil.which('nvidia-smi'):
            manifest['nvidia_smi'] = subprocess.check_output(['nvidia-smi',
                '--query-gpu=name,uuid,driver_version,memory.total,compute_cap',
                '--format=csv,noheader'], text=True).strip()
    after = [p for p in source_paths() if p.is_file()]
    manifest['sources_unchanged_during_run'] = before == {p.relative_to(ROOT).as_posix(): digest(p) for p in after}
    manifest['binary_unchanged_during_run'] = manifest['binary'] == digest(exe)
    if jit:
        manifest['jit_unchanged_during_run'] = all(digest(Path(c['path']))['sha256'] == c['sha256']
                                                   for c in jit['compilers'].values())
    try:
        manifest['build_unchanged_during_run'] = provenance == build_provenance(build, args.config, exe, after, args.target)
    except (OSError, RuntimeError):
        manifest['build_unchanged_during_run'] = False
    (output / 'capture.json').write_text(json.dumps(manifest, indent=2) + '\n')
    if not all(manifest.get(key, True) for key in ('sources_unchanged_during_run', 'binary_unchanged_during_run',
                                                   'build_unchanged_during_run', 'jit_unchanged_during_run')):
        raise RuntimeError('source, binary or build inputs changed during measurement; discard this capture')
    if result.returncode == 0:
        verify_capture_artifacts(results, require_manifest=True)
    print(result.stderr, end='')
    if result.returncode == 0:
        print(f'Saved {len(config["cases"])} workloads, schedules {config.get("schedule", schedules)}, '
              f'to {output.relative_to(ROOT)}')
        if cpu:
            print('JIT:', ', '.join(f'{k} {v["path"]}' for k, v in jit['compilers'].items()))
        else:
            print('Device:', manifest['cuda']['name'], 'NVRTC:', manifest['cuda']['nvrtc_version'])
    return result.returncode


if __name__ == '__main__':
    raise SystemExit(main())
