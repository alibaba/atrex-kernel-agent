"""Target-side driver; depends only on Python and the selected harness/tool."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    mode = os.environ["AKA_CASE_MODE"]
    command = sys.argv[1:]
    if mode != "measure":
        if not shutil.which("ncu"):
            raise SystemExit("Nsight Compute (ncu) is unavailable on this target")
        command = ["ncu", "--target-processes", "all", "--nvtx", "--nvtx-include", "aka_case/",
                   "--clock-control", "none", "--set", "basic", "--export", "aka-case", *command]
    run = subprocess.run(command, stdout=subprocess.PIPE, text=True)
    if run.returncode:
        sys.stderr.write(run.stdout)
        return run.returncode
    lines = [line.removeprefix("AKA_TASK_RESULT=") for line in run.stdout.splitlines()
             if line.startswith("AKA_TASK_RESULT=")]
    if len(lines) != 1:
        sys.stderr.write(run.stdout)
        raise SystemExit("Single-case harness must emit one AKA_TASK_RESULT")
    record = json.loads(lines[0])
    if record.get("complete") is not True or record.get("verdict") != "pass":
        raise SystemExit("Single-case validation failed: " + str(record.get("reason", record)))
    key = os.environ["AKA_CASE_OPERATOR"] + "/M" + os.environ["AKA_CASE_M"]
    latency = [x for x in record["metrics"] if x["name"] == "latency"]
    if (len(latency) != 1 or latency[0].get("context") != key or latency[0].get("unit") != "us"
            or type(latency[0].get("value")) not in (int, float)
            or not math.isfinite(latency[0]["value"]) or latency[0]["value"] <= 0):
        raise SystemExit("Harness must report exactly the selected case in microseconds: " + key)
    if mode == "measure":
        print("AKA_CASE_RESULT=" + json.dumps({"case": key, "latency_us": latency[0]["value"], "details": record.get("details", {})}))
        return 0
    report = Path("aka-case.ncu-rep")
    if not report.is_file():
        sys.stderr.write(run.stdout)
        raise SystemExit("No Nsight report for the selected aka_case range")
    options = ["--page", "details"] if mode == "profile" else ["--page", "source", "--print-source", "sass"]
    render = ["ncu", "--import", str(report), *options]
    if mode == "profile":
        return subprocess.run(render).returncode
    with open("aka-case.sass.txt", "w+b") as assembly:
        result = subprocess.run(render, stdout=assembly)
        if result.returncode:
            return result.returncode
        if assembly.tell() == 0:
            raise SystemExit("Nsight returned empty SASS")
        assembly.seek(0)
        shutil.copyfileobj(assembly, sys.stdout.buffer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
