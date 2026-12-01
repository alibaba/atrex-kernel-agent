"""Bounded public downloads for evaluated Light Kernel campaign artifacts."""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
import re
import zipfile
from typing import Any

from aka.evaluation.response import result_from_response
from aka.experiment.measurement_store import KERNEL_ID
from aka.workflow.light.support.paths import supervisor_campaign_base_root
from aka.task.source.formats import Artifact
from observability._internal.common import (
    discover_scopes, iter_records, read_json, runtime_audit_paths,
)
from observability._internal.source_export import locate_git_commit


MAX_SOURCE_BYTES = 32 * 1024 * 1024
MAX_EVIDENCE_BYTES = 2 * 1024 * 1024
_ARTIFACT_ID = re.compile(r"(?:source|evaluation)-[0-9a-f]{24}")
_SAFE_ARCHIVE_PATH = re.compile(r"^[A-Za-z0-9_.+/-]{1,240}$")


def _campaign_scopes(workspace: Path):
    root = Path(workspace).expanduser().resolve(strict=True)
    if not root.is_dir() or (root / "campaign.json").is_symlink() or not (root / "campaign.json").is_file():
        raise ValueError("workspace must be a Campaign directory")
    campaign_root = supervisor_campaign_base_root(root).resolve()
    if not _within(campaign_root, root):
        raise ValueError("Campaign state is outside the workspace")
    scopes = discover_scopes(root)
    for scope in scopes:
        scoped_workspace = scope.workspace.resolve()
        if not _within(scoped_workspace, root):
            raise ValueError("Campaign scope is outside the workspace")
        measurement_root = scope.measurement_root
        if measurement_root.is_symlink() or not _within(measurement_root.resolve(), campaign_root):
            raise ValueError("Campaign measurements are outside the Campaign")
        for relative in ("records", "kernels", "executions"):
            candidate = measurement_root / relative
            if candidate.is_symlink() or (candidate.exists() and not _within(candidate.resolve(), campaign_root)):
                raise ValueError("Campaign measurement data contains an unsafe symlink")
        records = measurement_root / "records"
        if records.is_dir() and any(path.is_symlink() for path in records.iterdir()):
            raise ValueError("Campaign records contain an unsafe symlink")
    return root, campaign_root, scopes


def _within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _number(value: object) -> int | float | None:
    if type(value) not in (int, float) or (type(value) is float and not math.isfinite(value)):
        return None
    return value


def _numeric_fields(value: object, keys: tuple[str, ...]) -> dict[str, int | float]:
    if not isinstance(value, dict):
        return {}
    return {key: number for key in keys if (number := _number(value.get(key))) is not None}


def _correctness(result: dict[str, Any]) -> dict[str, Any]:
    verdict = result.get("all_pass")
    summary: dict[str, Any] = {
        "passed": verdict if type(verdict) is bool else None,
        "status": "passed" if verdict is True else "failed" if verdict is False else "unknown",
        **_numeric_fields(result, ("max_abs_err", "max_rel_err", "rel_err")),
    }
    raw_shapes = result.get("correctness_by_shape")
    shapes: dict[str, Any] = {}
    if isinstance(raw_shapes, dict):
        for shape_id, report in raw_shapes.items():
            if not isinstance(shape_id, str) or len(shape_id) > 80 or not isinstance(report, dict):
                continue
            shape: dict[str, Any] = {}
            if report.get("status") in {"passed", "failed", "error", "incomplete"}:
                shape["status"] = report["status"]
            cases = report.get("cases")
            if isinstance(cases, list):
                case_rows = []
                for case in cases[:1000]:
                    if not isinstance(case, dict):
                        continue
                    outputs = case.get("outputs")
                    clean_outputs = []
                    if isinstance(outputs, list):
                        for output in outputs[:256]:
                            if not isinstance(output, dict):
                                continue
                            item = {"passed": output["passed"]} if type(output.get("passed")) is bool else {}
                            item.update(_numeric_fields(output, (
                                "max_elementwise_abs_diff", "max_elementwise_rel_diff", "relative_l2",
                                "mismatched_elements", "allowed_mismatched_elements", "total_elements",
                            )))
                            tolerance = output.get("tolerance")
                            if isinstance(tolerance, dict):
                                item["tolerance"] = _numeric_fields(tolerance, (
                                    "atol", "rtol", "max_rel_l2", "max_mismatch_fraction",
                                )) | ({"mode": tolerance["mode"]} if tolerance.get("mode") in {
                                    "elementwise", "relative_l2", "absolute", "none",
                                } else {})
                            clean_outputs.append(item)
                    row: dict[str, Any] = {"outputs": clean_outputs}
                    if isinstance(case.get("mutated_inputs"), list):
                        row["mutated_input_count"] = len(case["mutated_inputs"])
                    case_rows.append(row)
                shape["cases"] = case_rows
            shapes[shape_id] = shape
    if shapes:
        summary["by_shape"] = shapes
    return summary


def _performance(result: dict[str, Any]) -> dict[str, Any]:
    value = _numeric_fields(result, ("latency_us_geomean", "latency_us_arith_mean"))
    latencies = result.get("latency_us_by_shape")
    if isinstance(latencies, dict):
        value["latency_us_by_shape"] = {
            key: number for key, item in latencies.items()
            if isinstance(key, str) and len(key) <= 80 and (number := _number(item)) is not None
        }
    raw_shapes = result.get("performance_by_shape")
    shapes: dict[str, Any] = {}
    if isinstance(raw_shapes, dict):
        for shape_id, report in raw_shapes.items():
            if not isinstance(shape_id, str) or len(shape_id) > 80 or not isinstance(report, dict):
                continue
            item: dict[str, Any] = {}
            if report.get("benchmark_mode") in {"eager", "cuda_graph", "cudagraph"}:
                item["benchmark_mode"] = report["benchmark_mode"]
            stats = _numeric_fields(report.get("timing_stats"), (
                "runs", "min_ms", "max_ms", "mean_ms", "median_ms", "stddev_ms", "cv", "p20_ms", "p80_ms",
            ))
            if stats:
                item["timing_stats"] = stats
            events = report.get("kernel_events")
            if isinstance(events, list):
                item["kernel_events"] = [
                    _numeric_fields(event, ("calls", "device_time_us"))
                    for event in events[:256] if isinstance(event, dict)
                ]
            shapes[shape_id] = item
    if shapes:
        value["by_shape"] = shapes
    return value


def _evaluation_result(record: dict[str, Any]) -> dict[str, Any] | None:
    response = record.get("response")
    if not isinstance(response, dict):
        return None
    try:
        result = result_from_response(response, "evaluate")
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return None
    return result if isinstance(result, dict) else None


def _scope_has_origin(scope, record: dict[str, Any]) -> bool:
    runtime_request_id = record.get("runtime_request_id")
    record_id = record.get("gateway_record_id")
    for path in runtime_audit_paths(scope):
        audit = read_json(path, default={})
        if not isinstance(audit, dict):
            continue
        if isinstance(runtime_request_id, str) and audit.get("request_id") == runtime_request_id:
            return True
        if isinstance(record_id, str) and audit.get("gateway_record_id") == record_id:
            return True
    return False


def _evaluations(scopes) -> list[dict[str, Any]]:
    candidates_by_record: dict[str, list[dict[str, Any]]] = {}
    for scope in scopes:
        for item in iter_records(scope, include_incomplete=True):
            record = item.get("record")
            request = record.get("request", item.get("request", {})) if isinstance(record, dict) else item.get("request", {})
            operation = request.get("operation") if isinstance(request, dict) else None
            if operation != "evaluate":
                continue
            kernels = record.get("kernels", {}) if isinstance(record, dict) else {}
            if not isinstance(kernels, dict) or "candidate" not in kernels:
                kernels = request.get("kernels", {}) if isinstance(request, dict) else {}
            candidate = kernels.get("candidate", {}) if isinstance(kernels, dict) else {}
            commit = candidate.get("kernel_id") if isinstance(candidate, dict) else None
            if not isinstance(commit, str) or KERNEL_ID.fullmatch(commit) is None:
                continue
            record_id = item.get("gateway_record_id")
            result = _evaluation_result(record) if isinstance(record, dict) else None
            response = record.get("response", {}) if isinstance(record, dict) else {}
            if not item.get("complete") or not isinstance(response, dict):
                status = "incomplete"
            elif response.get("exit_code") != 0 or response.get("truncated"):
                status = "failed"
            elif result is None:
                status = "unknown"
            else:
                verdict = result.get("all_pass")
                status = "passed" if verdict is True else "failed" if verdict is False else "unknown"
            candidates_by_record.setdefault(str(record_id), []).append({
                "record_id": record_id, "commit": commit, "scope": scope,
                "record": record, "result": result, "status": status,
            })
    rows = []
    for record_id, candidates in sorted(candidates_by_record.items()):
        # Pooled Campaigns can expose the same central Store through multiple
        # lineage scopes. Prefer the lineage whose runtime audit names this
        # Record, then use a stable scope ordering as a deterministic fallback.
        candidate = candidates[0] if len(candidates) == 1 else min(candidates, key=lambda value: (
            not _scope_has_origin(value["scope"], value["record"] or {}),
            value["scope"].trajectory is None,
            value["scope"].label,
        ))
        commit = candidate["commit"]
        stable = hashlib.sha256(f"evaluation\0{record_id}\0{commit}".encode()).hexdigest()[:24]
        scope, record = candidate["scope"], candidate["record"]
        rows.append({
            "id": f"evaluation-{stable}", "kind": "evaluation",
            "label": f"{scope.label} evaluation {record_id}",
            "kernel_commit_id": commit, "evaluation_id": record_id,
            "evaluation_status": candidate["status"],
            "evaluated_at": record.get("created_at") if isinstance(record, dict) else None,
            "scope": scope.label, "_result": candidate["result"],
        })
    return rows


def _public_evaluation(row: dict[str, Any]) -> dict[str, Any]:
    result = row.get("_result")
    correctness = _correctness(result) if isinstance(result, dict) else {
        "passed": None, "status": "unknown",
    }
    return {
        "schema_version": 1,
        "kernel_commit_id": row["kernel_commit_id"],
        "evaluation_id": row["evaluation_id"],
        "evaluation_status": row["evaluation_status"],
        "evaluated_at": row.get("evaluated_at"),
        "scope": row["scope"],
        "correctness": correctness,
        "performance": _performance(result) if isinstance(result, dict) else None,
    }


def _source_zip(workspace: Path, campaign_root: Path, commit: str) -> bytes:
    located = locate_git_commit(workspace, campaign_root, commit)
    if len(located.snapshot) > MAX_SOURCE_BYTES:
        raise ValueError("Evaluated source exceeds the download size limit")
    files = Artifact(located.snapshot).files
    if not files or sum(map(len, files.values())) > MAX_SOURCE_BYTES:
        raise ValueError("Evaluated source exceeds the download size limit")
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, content in sorted(files.items()):
            path = Path(name)
            if (not isinstance(content, bytes) or not _SAFE_ARCHIVE_PATH.fullmatch(name)
                    or path.is_absolute() or ".." in path.parts or ".git" in path.parts):
                raise ValueError("Evaluated source contains an unsafe archive path")
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    if output.tell() > MAX_SOURCE_BYTES:
        raise ValueError("Evaluated source exceeds the download size limit")
    return output.getvalue()


def _artifact_rows(workspace: Path) -> tuple[Path, Path, list[dict[str, Any]], dict[str, dict[str, Any]]]:
    root, campaign_root, scopes = _campaign_scopes(workspace)
    evaluations = _evaluations(scopes)
    artifacts = []
    evaluation_by_id = {}
    for evaluation in evaluations:
        artifacts.append({key: value for key, value in evaluation.items() if not key.startswith("_")})
        evaluation_by_id[evaluation["id"]] = evaluation
        source_id = "source-" + hashlib.sha256(
            f"source\0{evaluation['evaluation_id']}\0{evaluation['kernel_commit_id']}".encode()
        ).hexdigest()[:24]
        artifacts.append({
            "id": source_id, "kind": "source", "label": f"Kernel source for {evaluation['evaluation_id']}",
            "kernel_commit_id": evaluation["kernel_commit_id"],
            "evaluation_id": evaluation["evaluation_id"],
            "evaluation_status": evaluation["evaluation_status"],
            "evaluated_at": evaluation.get("evaluated_at"), "scope": evaluation["scope"],
        })
    return root, campaign_root, artifacts, evaluation_by_id


def list_artifacts(workspace: Path) -> list[dict[str, Any]]:
    """List downloadable source and sanitized evaluation evidence in a Campaign."""
    return _artifact_rows(workspace)[2]


def read_artifact(workspace: Path, artifact_id: str) -> tuple[bytes, str, str]:
    """Return (bytes, content type, filename), raising KeyError for unknown IDs."""
    if not isinstance(artifact_id, str) or _ARTIFACT_ID.fullmatch(artifact_id) is None:
        raise KeyError(artifact_id)
    root, campaign_root, artifacts, evaluation_by_id = _artifact_rows(workspace)
    row = next((item for item in artifacts if item["id"] == artifact_id), None)
    if row is None:
        raise KeyError(artifact_id)
    if row["kind"] == "source":
        data = _source_zip(root, campaign_root, row["kernel_commit_id"])
        return data, "application/zip", f"kernel-{row['kernel_commit_id']}.zip"
    evaluation = evaluation_by_id[artifact_id]
    data = json.dumps(_public_evaluation(evaluation), sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
    if len(data) > MAX_EVIDENCE_BYTES:
        raise ValueError("Evaluation evidence exceeds the download size limit")
    return data, "application/json", f"evaluation-{row['evaluation_id']}.json"
