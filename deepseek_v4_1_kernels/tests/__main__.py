"""Run CPU tests or isolated NPU qualification scripts by suite and case."""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from deepseek_v4_1_kernels.paths import ROOT

SUITES = ("unit", "operators", "integration", "compiler", "upstream", "checkpoint")


def cases(suites):
    return [
        path
        for suite in suites
        if suite != "unit"
        for path in sorted((ROOT / "tests" / suite).glob("test_*.py"))
    ]


def has_option(path, option):
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_argument"
        and any(
            isinstance(arg, ast.Constant) and arg.value == option for arg in node.args
        )
        for node in ast.walk(ast.parse(path.read_text()))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", nargs="+", choices=SUITES, default=["unit"])
    parser.add_argument("--case", nargs="+", help="case names, without test_ prefix")
    parser.add_argument(
        "--physical", type=int, help="required physical NPU for device suites"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "runs/tests")
    parser.add_argument("--list", action="store_true")
    args, extra = parser.parse_known_args()
    if extra[:1] == ["--"]:
        extra = extra[1:]
    selected = cases(args.suite)
    if args.case:
        selected = [
            p
            for p in selected
            if p.stem.removeprefix("test_") in args.case
            or f"{p.parent.name}:{p.stem.removeprefix('test_')}" in args.case
        ]
        if len(selected) != len(args.case):
            parser.error(
                "unknown or ambiguous case; use --list and suite:case to disambiguate"
            )
    if args.list:
        if "unit" in args.suite and not args.case:
            print("unit: pytest tests/unit")
        for path in selected:
            print(f"{path.parent.name}:{path.stem.removeprefix('test_')}")
        return
    if selected and args.physical is None:
        parser.error(
            "device suites require --physical to keep every subprocess on the same NPU"
        )
    env = os.environ.copy()
    if selected:
        health = subprocess.check_output(["npu-smi", "info"], text=True)
        if f"No running processes found in NPU {args.physical}" not in health:
            parser.error(f"physical NPU {args.physical} is busy; no test was launched")
        env.update(ASCEND_RT_VISIBLE_DEVICES=str(args.physical), ASCEND_DEVICE_ID="0")
    args.output.mkdir(parents=True, exist_ok=True)
    commands = []
    if "unit" in args.suite and not args.case:
        commands.append(
            (
                "unit",
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    str(ROOT / "tests/unit"),
                    *extra,
                ],
            )
        )
    for path in selected:
        module = ".".join(path.relative_to(ROOT.parent).with_suffix("").parts)
        flags = (
            ["--physical", str(args.physical)] if has_option(path, "--physical") else []
        )
        commands.append(
            (
                path.parent.name + ":" + path.stem.removeprefix("test_"),
                [sys.executable, "-m", module, *flags, *extra],
            )
        )
    records = []
    for name, command in commands:
        log = args.output / (name.replace(":", "-") + ".log")
        print(f"RUN {name}; log={log}", flush=True)
        started = time.monotonic()
        with log.open("w") as stream:
            result = subprocess.run(
                command,
                cwd=ROOT.parent,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        records.append(
            {
                "case": name,
                "command": command,
                "returncode": result.returncode,
                "seconds": time.monotonic() - started,
                "log": str(log),
            }
        )
        report = {
            "status": "failed" if result.returncode else "passed",
            "physical": args.physical,
            "cases": records,
        }
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        if result.returncode:
            print(log.read_text()[-8000:], file=sys.stderr)
            raise SystemExit(result.returncode)
        print(f"PASS {name}", flush=True)


if __name__ == "__main__":
    main()
