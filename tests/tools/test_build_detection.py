"""Configure small projects to check automatic toolchain and CUDA selection."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

if not __debug__:
    raise SystemExit("this script checks with assert; run it without python -O or PYTHONOPTIMIZE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cmake", required=True)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    args.scratch = args.scratch.resolve()
    args.scratch.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(dir=args.scratch) as directory:
        root = Path(directory)
        source = root / "project"
        source.mkdir()
        toolkit = root / "cuda"
        (toolkit / "bin/x64").mkdir(parents=True)
        for name in ("nvrtc64_130_0.dll", "nvrtc-builtins64_130.dll"):
            (toolkit / "bin/x64" / name).touch()
        driver = root / "system/System32/nvcuda.dll"
        driver.parent.mkdir(parents=True)
        driver.touch()
        for path in ("lib64/libcuda.so", "lib64/stubs/libcuda.so"):
            (toolkit / path).parent.mkdir(parents=True, exist_ok=True)
            (toolkit / path).touch()
        (source / "FindCUDAToolkit.cmake").write_text('''
if(FAKE_CUDA STREQUAL "missing")
  set(CUDAToolkit_FOUND FALSE)
  if(CUDAToolkit_FIND_REQUIRED)
    message(FATAL_ERROR "required toolkit missing")
  endif()
else()
  set(CUDAToolkit_FOUND TRUE)
  set(CUDAToolkit_VERSION "13.3")
  add_library(CUDA::cuda_driver INTERFACE IMPORTED)
  if(FAKE_CUDA STREQUAL "stub")
    set_property(TARGET CUDA::cuda_driver PROPERTY IMPORTED_LOCATION "${CUDAToolkit_BIN_DIR}/../lib64/stubs/libcuda.so")
  else()
    set_property(TARGET CUDA::cuda_driver PROPERTY IMPORTED_LOCATION "${CUDAToolkit_BIN_DIR}/../lib64/libcuda.so")
  endif()
  if(NOT FAKE_CUDA STREQUAL "partial")
    add_library(CUDA::nvrtc INTERFACE IMPORTED)
  endif()
endif()
''')
        (source / "CMakeLists.txt").write_text(f'''
cmake_minimum_required(VERSION 3.21)
project(detection NONE)
list(PREPEND CMAKE_MODULE_PATH "${{CMAKE_CURRENT_SOURCE_DIR}}")
set(INTELLECT_ENABLE_CUDA AUTO CACHE STRING "CUDA mode")
set(WIN32 "${{TEST_WINDOWS}}")
set(ENV{{SystemRoot}} "{root.as_posix()}/system")
set(CUDAToolkit_BIN_DIR "{toolkit.as_posix()}/bin")
include("{repo.as_posix()}/cmake/CUDA.cmake")
file(WRITE "${{CMAKE_BINARY_DIR}}/result" "${{INTELLECT_ENABLE_CUDA}};${{INTELLECT_CUDA_ENABLED}}")
''')

        def configure(case, mode, available, expected, ok=True, windows=True):
            build = root / case
            result = subprocess.run([args.cmake, "-S", str(source), "-B", str(build),
                                     "-DINTELLECT_ENABLE_CUDA=" + mode, "-DFAKE_CUDA=" + available,
                                     "-DTEST_WINDOWS=" + ("TRUE" if windows else "FALSE")],
                                    capture_output=True, text=True)
            assert (result.returncode == 0) == ok, result.stdout + result.stderr
            if ok:
                assert (build / "result").read_text() == f"{expected};{expected}"
            return result

        configure("auto-present", "AUTO", "present", "ON")
        configure("auto-missing", "AUTO", "missing", "OFF")
        configure("auto-partial", "AUTO", "partial", "OFF")
        configure("off", "OFF", "present", "OFF")
        configure("on", "ON", "present", "ON")
        configure("true", "TRUE", "present", "ON")
        configure("required-missing", "ON", "missing", "", ok=False)
        configure("required-partial", "ON", "partial", "", ok=False)
        configure("unix-driver", "AUTO", "present", "ON", windows=False)
        configure("unix-stub", "AUTO", "stub", "OFF", windows=False)
        driver.unlink()
        configure("driver-missing", "AUTO", "present", "OFF")
        configure("explicit-without-driver", "ON", "present", "ON")
        driver.touch()
        configure("auto-present", "AUTO", "missing", "OFF")
        cache = (root / "auto-present/CMakeCache.txt").read_text()
        assert "INTELLECT_ENABLE_CUDA:STRING=AUTO" in cache
        assert "INTELLECT_CUDA_RUNTIME_DIR:INTERNAL=" not in cache
        (toolkit / "bin/x64/nvrtc-builtins64_130.dll").unlink()
        configure("runtime-missing", "AUTO", "present", "OFF")
        configure("required-runtime", "ON", "present", "", ok=False)

        programs = root / "Program Files"
        clang = programs / "LLVM/bin" / ("clang.exe" if os.name == "nt" else "clang")
        clang.parent.mkdir(parents=True)
        clang.write_text("")
        clang.chmod(0o755)
        (source / "CMakeLists.txt").write_text(f'''
cmake_minimum_required(VERSION 3.21)
project(compilers NONE)
set(ENV{{ProgramFiles}} "{programs.as_posix()}")
set(ENV{{LOCALAPPDATA}} "{root.as_posix()}/empty")
set(WIN32 TRUE)
set(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH FALSE)
set(CMAKE_FIND_USE_CMAKE_SYSTEM_PATH FALSE)
set(CMAKE_FIND_USE_CMAKE_ENVIRONMENT_PATH FALSE)
set(CMAKE_FIND_USE_CMAKE_PATH FALSE)
include("{repo.as_posix()}/cmake/Compilers.cmake")
file(WRITE "${{CMAKE_BINARY_DIR}}/result" "${{INTELLECT_JIT_CC}};${{INTELLECT_JIT_CLANG}}")
''')
        for case, extra, expected in [("auto", [], f"{clang.as_posix()};{clang.as_posix()}"),
                                      ("override", ["-DINTELLECT_JIT_CC=OFF", "-DINTELLECT_JIT_CLANG=custom-clang"],
                                       "OFF;custom-clang")]:
            build = root / ("compiler-" + case)
            result = subprocess.run([args.cmake, "-S", str(source), "-B", str(build), *extra],
                                    capture_output=True, text=True)
            assert result.returncode == 0, result.stdout + result.stderr
            assert (build / "result").read_text() == expected, (build / "result").read_text()

        (source / "CMakeLists.txt").write_text(f'''
cmake_minimum_required(VERSION 3.21)
project(parent CXX)
include(CTest)
add_subdirectory("{repo.as_posix()}" intellect)
''')
        build = root / "subproject"
        result = subprocess.run([args.cmake, "-S", str(source), "-B", str(build), "-DBUILD_TESTING=ON",
                                 "-DINTELLECT_BUILD_CLI=ON", "-DINTELLECT_ENABLE_CUDA=OFF"],
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        assert (build / "intellect/CMakeFiles").is_dir()
        assert not (build / "intellect/tests").exists(), "a parent project registered intellect's tests"
    print("automatic build detection checks passed")


if __name__ == "__main__":
    main()
