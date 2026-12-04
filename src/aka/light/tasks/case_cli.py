"""Measure or inspect one workload case through the task's research executor."""
import argparse
import json
from pathlib import Path
import re
import sys

from aka.light.execution.package import encode_files
from .content import document, identity, relative, tree
from .runtime import invoke
from .service import TaskService


def case_recipe(read_file):
    try:
        recipe = json.loads(read_file("case.json"))
    except (FileNotFoundError, KeyError) as error:
        raise ValueError("This contract has no single-case entry (contract/case.json)") from error
    command = recipe.get("command") if isinstance(recipe, dict) else None
    if not isinstance(command, list) or not command or not all(isinstance(a, str) for a in command):
        raise ValueError("case.json requires a command argv")

    if "operators" in recipe:
        if "cases" in recipe or not isinstance(recipe["operators"], dict):
            raise ValueError("Use either a cases catalog or a legacy operators mapping")
        cases = {}
        for name, sizes in recipe["operators"].items():
            if not name or not isinstance(sizes, list) or not all(type(m) is int and m > 0 for m in sizes):
                raise ValueError("Legacy operators must map names to positive integer M values")
            for m in sizes:
                cases[f"{name}/M{m}"] = {"operator": name, "m": m}
        return command, cases, True

    cases = recipe.get("cases", "shapes.json")
    if isinstance(cases, str):
        try:
            cases = json.loads(read_file(relative(cases).as_posix()))
        except (FileNotFoundError, KeyError) as error:
            raise ValueError(f"Missing case catalog in frozen contract: {cases}") from error
    if not isinstance(cases, dict) or not cases or not all(cases):
        raise ValueError("The case catalog must map nonempty case IDs to workload descriptors")
    return command, cases, False


def run_case(service, task_id, *, case_id=None, list_only=False, source="candidate", mode="measure"):
    if source not in ("baseline", "candidate") or mode not in ("measure", "profile", "sass"):
        raise ValueError("Unsupported single-case source or mode")
    task, _, _ = service.bind(task_id)
    root, spec = service.directory(task_id), task["manifest"]
    contract = tree(root / "contract")
    if identity(contract) != spec["content"]["contract"]:
        raise ValueError("Frozen contract content changed")
    template, cases, legacy = case_recipe(contract.__getitem__)
    if list_only:
        if case_id is not None:
            raise ValueError("Listing cases takes no selector")
        return {"cases": cases}
    if not isinstance(case_id, str) or case_id not in cases:
        raise ValueError(f"Unknown case ID {case_id!r}. Use 'aka case --list' to see supported IDs")
    legacy_args = cases[case_id] if legacy else {}
    fields = {"contract": "contract", "candidate": "candidate", "scope": "diagnostic",
              "case_id": case_id, **legacy_args}

    def expand(match):
        return str(fields.get(match[1], match[0]))

    command = [re.sub(r"\{(\w+)\}", expand, arg) for arg in template]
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
                   "AKA_CASE_ID": case_id, "AKA_CASE_MODE": mode}
    if legacy:
        environment.update(AKA_CASE_OPERATOR=legacy_args["operator"], AKA_CASE_M=str(legacy_args["m"]))
    result = service.command(task_id, argv=["python3", "aka_case_runner.py", *command],
                             files=encode_files(inputs), outputs=outputs, environment=environment,
                             source_mode="explicit")
    receipt = result["receipt"]
    output = receipt["payload"].get("result", receipt["payload"])
    summary = dict(case_id=case_id, **legacy_args, source=source, source_hash=revision, mode=mode,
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
    parser = argparse.ArgumentParser(prog="aka case", allow_abbrev=False)
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument("--list", action="store_true", help="list frozen case IDs and workload descriptors")
    selector.add_argument("--case-id", help="exact case ID from --list")
    parser.add_argument("--source", choices=("baseline", "candidate"), help="default: candidate")
    parser.add_argument("--mode", choices=("measure", "profile", "sass"), help="default: measure")
    parser.add_argument("--task", help="parent-side task ID (default: current bound Agent session)")
    parser.add_argument("--root", type=Path, help="parent-side task ledger")
    args = parser.parse_args(argv)
    if args.root and not args.task:
        parser.error("--root requires --task")
    if args.list and (args.source or args.mode):
        parser.error("--list takes no source or mode")
    if args.list:
        options = {"list_only": True}
    else:
        options = {"case_id": args.case_id, "source": args.source or "candidate", "mode": args.mode or "measure"}
    try:
        if args.task:
            service = TaskService(args.root or Path.home() / ".atrex/aka-tasks")
            result = run_case(service, args.task, **options)
        else:
            result = invoke("case", options)
        print(document(result))
        return 0 if args.list or result["status"] == "completed" else 1
    except (ValueError, KeyError, RuntimeError, OSError) as error:
        print(document(dict(error=type(error).__name__, message=str(error))), file=sys.stderr)
        return 1
