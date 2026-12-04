"""Measure or inspect one workload case through the task's research executor."""
import argparse
import json
from pathlib import Path
import sys

from aka.light.execution.package import encode_files
from .content import document, identity, tree
from .runtime import invoke
from .service import TaskService


def case_command(contract, operator, m):
    if "case.json" not in contract:
        raise ValueError("This contract has no single-case entry (contract/case.json)")
    recipe = json.loads(contract["case.json"])
    if not isinstance(recipe, dict) or not isinstance(recipe.get("operators"), dict):
        raise ValueError("case.json requires an operators mapping")
    if not isinstance(operator, str) or not operator or type(m) is not int or m <= 0:
        raise ValueError("Select an operator name and a positive integer M")
    sizes = recipe["operators"].get(operator)
    if not isinstance(sizes, list) or not any(type(size) is int and size == m for size in sizes):
        raise ValueError(f"Unknown case {operator}/M{m}. Supported cases: {document(recipe['operators'])}")
    command = recipe.get("command")
    if not isinstance(command, list) or not command or not all(isinstance(a, str) for a in command):
        raise ValueError("case.json requires a command argv")
    return [arg.replace("{m}", str(m)).replace("{contract}", "contract")
            .replace("{candidate}", "candidate").replace("{scope}", "diagnostic")
            .replace("{operator}", operator) for arg in command]


def run_case(service, task_id, *, operator, m, source="candidate", mode="measure"):
    if source not in ("baseline", "candidate") or mode not in ("measure", "profile", "sass"):
        raise ValueError("Unsupported single-case source or mode")
    task, _, _ = service.bind(task_id)
    root, spec = service.directory(task_id), task["manifest"]
    contract = tree(root / "contract")
    if identity(contract) != spec["content"]["contract"]:
        raise ValueError("Frozen contract content changed")
    command = case_command(contract, operator, m)
    files = tree(root / ("baseline" if source == "baseline" else "workspace"))
    revision = identity(files)
    if source == "baseline" and revision != spec["content"]["baseline"]:
        raise ValueError("Frozen baseline content changed")
    inputs = {"contract/" + k: v for k, v in contract.items()}
    inputs.update({"candidate/" + k: v for k, v in files.items()})
    inputs["aka_case_runner.py"] = Path(__file__).with_name("case_runner.py").read_bytes()
    outputs = [] if mode == "measure" else ["aka-case.ncu-rep"]
    if mode == "sass":
        outputs.append("aka-case.sass.txt")
    environment = {"PYTHONPATH": "candidate", **spec["config"].get("environment", {}),
                   "AKA_CASE_OPERATOR": operator, "AKA_CASE_M": str(m), "AKA_CASE_MODE": mode}
    result = service.command(task_id, argv=["python3", "aka_case_runner.py", *command],
                             files=encode_files(inputs), outputs=outputs, environment=environment,
                             source_mode="explicit")
    receipt = result["receipt"]
    output = receipt["payload"].get("result", receipt["payload"])
    summary = dict(operator=operator, m=m, source=source, source_hash=revision, mode=mode,
                   execution_id=result["execution_id"], job_id=result["job_id"], status=receipt["status"])
    if receipt["status"] != "completed":
        summary.update(stderr=output.get("stderr"), reason=output.get("reason") or receipt["payload"].get("error"),
                       stdout=output.get("stdout"))
    elif mode == "measure":
        prefix = "AKA_CASE_RESULT="
        rows = [line[len(prefix):] for line in output["stdout"].splitlines() if line.startswith(prefix)]
        if len(rows) != 1:
            raise ValueError(f"Missing single-case measurement in execution {result['execution_id']}")
        summary["measurement"] = json.loads(rows[0])
    else:
        summary["output"] = output["stdout"]
        summary["report"] = "aka-case.ncu-rep"
        if mode == "sass":
            summary["sass"] = "aka-case.sass.txt"
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(prog="aka case")
    parser.add_argument("--operator", required=True)
    parser.add_argument("--m", required=True, type=int, help="logical M before harness padding")
    parser.add_argument("--source", choices=("baseline", "candidate"), default="candidate")
    parser.add_argument("--mode", choices=("measure", "profile", "sass"), default="measure")
    parser.add_argument("--task", help="parent-side task ID (default: current bound Agent session)")
    parser.add_argument("--root", type=Path, help="parent-side task ledger")
    args = parser.parse_args(argv)
    if args.root and not args.task:
        parser.error("--root requires --task")
    options = dict(operator=args.operator, m=args.m, source=args.source, mode=args.mode)
    try:
        if args.task:
            service = TaskService(args.root or Path.home() / ".atrex/aka-tasks")
            result = run_case(service, args.task, **options)
        else:
            result = invoke("case", options)
        print(document(result))
        return 0 if result["status"] == "completed" else 1
    except (ValueError, KeyError, RuntimeError, OSError) as error:
        print(document(dict(error=type(error).__name__, message=str(error))), file=sys.stderr)
        return 1
