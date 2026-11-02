"""Check native discovery against the compiler's independent operation/schedule inventory."""
import argparse
import csv
import io
import os
from pathlib import Path
import re
import subprocess
import tempfile


def enum_members(source, name):
    body = re.search(r"enum class " + name + r"\s*\{([^}]+)\}", source, re.S)[1]
    body = re.sub(r"//[^\n]*", "", body)
    return re.findall(r"\b[A-Za-z_]\w*\b", body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    args = parser.parse_args()
    cli = str(args.cli.resolve())
    repo = Path(__file__).resolve().parents[2]
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.scratch) as directory:
        # Discovery must not compile or execute a program, even with tracing enabled.
        env = dict(os.environ, PATH="", VIZ="1", VIZ_PATH=str(Path(directory, "unexpected.html")))

        def run(subject, format="csv"):
            result = subprocess.run([cli, "list", "--format", format, subject], cwd=directory,
                                    env=env, capture_output=True, text=True, timeout=30)
            assert result.returncode == 0, (subject, result.stdout, result.stderr)
            assert not result.stderr, (subject, result.stderr)
            return result.stdout

        ops = list(csv.DictReader(io.StringIO(run("ops"))))
        by_op = {row["op"]: row for row in ops}
        assert len(by_op) == len(ops), "each Tensor operation is listed once"
        tensor = (repo / "src/tensor.hpp").read_text(encoding="utf-8")
        internal = {"BUFFER", "DEFINE_GLOBAL", "LOAD", "LOOP", "ENDLOOP", "DEFINE_ACC",
                    "IADD", "IMUL", "IDIV", "IREM", "READ_ACC", "WRITE_ACC"}
        assert set(by_op) == set(enum_members(tensor, "Op")) - internal
        for backend in ("c", "llvm", "asm", "cuda"):
            excluded = {"STORE", "EXP", "LOG"} if backend == "asm" else {"STORE"}
            assert {row["op"] for row in ops if row[backend] == "no"} == excluded
            assert all(row[backend] in {"yes", "no"} for row in ops)
        autograd = (repo / "src/autograd.cpp").read_text(encoding="utf-8")
        rules = set(re.findall(r"case Op::(\w+):", autograd))
        assert {row["op"] for row in ops if row["gradient"] in {"yes", "zero", "values only"}} == rules
        assert by_op["DETACH"]["gradient"] == "stops"
        assert by_op["CMPLT"]["gradient"] == by_op["CMPEQ"]["gradient"] == "zero"
        assert by_op["WHERE"]["gradient"] == "values only"
        assert "flatten" in by_op["RESHAPE"]["api"] and "transpose" in by_op["PERMUTE"]["api"]

        schedules = list(csv.DictReader(io.StringIO(run("schedules"))))
        header = (repo / "src/schedule.hpp").read_text(encoding="utf-8")
        source = (repo / "src/schedule.cpp").read_text(encoding="utf-8")
        modes = {row["name"]: row for row in schedules if row["kind"] == "mode"}
        assert set(modes) == set(enum_members(header, "ScheduleMode"))
        assert modes["Baseline"]["selection"] == "default"
        assert "reassociated" in modes["Fast"]["arithmetic"]
        names = dict(re.findall(r'case ScheduleKind::(\w+):\s*return "([^"]+)";', source))
        assert set(names) == set(enum_members(header, "ScheduleKind"))
        assert {row["name"] for row in schedules if row["kind"] == "implementation"} == set(names.values())
        for backend in ("c", "llvm"):
            table = re.search(backend + r"_matmul_block_thresholds\[\] = \{(.*?)\n\};", source, re.S)[1]
            thresholds = [list(map(int, re.findall(r"\d+", entry))) for entry in re.findall(r"\{([^}]+)\}", table)]
            entries = [row for row in schedules if row["kind"] == "selection" and row["backends"] == backend]
            assert len(entries) == len(thresholds)
            for row, (width, min_m, min_k, min_n, multiple) in zip(entries, thresholds):
                assert row["name"] == f"cpu_block{width}"
                for dimension, value in (("M", min_m), ("K", min_k), ("N", min_n)):
                    assert f"{dimension}>={value}" in row["eligibility"]
                if multiple != 1:
                    assert f"N%{multiple}=0" in row["eligibility"]

        devices = list(csv.DictReader(io.StringIO(run("devices"))))
        cpu = [row for row in devices if row["device"] == "cpu"]
        assert {row["backend"] for row in cpu} == {"c", "llvm", "asm"}
        cuda = [row for row in devices if row["backend"] == "cuda"]
        assert cuda, "disabled or unavailable CUDA must be reported explicitly"
        for row in devices:
            assert row["status"] in {"compiler found", "device found", "unavailable"}
            assert row["details"]
            if row["status"] != "unavailable":
                assert "execution not probed" in row["details"]
            if row["status"] == "device found":
                assert re.fullmatch(r"cuda:\d+", row["device"])
                assert row["name"] and int(row["memory_bytes"]) > 0
        for subject, word in (("ops", "Tensor operations"), ("schedules", "Scheduling modes"),
                              ("devices", "Execution devices")):
            assert word in run(subject, "table")
            assert run(subject, "auto") == run(subject, "csv")
        assert not list(Path(directory).iterdir()), "listing must not create traces or artifacts"
    print("capability discovery checks passed")


if __name__ == "__main__":
    main()
