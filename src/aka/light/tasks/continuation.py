"""Summarize measured acceptance latencies for a resumed research session."""
from collections import Counter
import json
from statistics import geometric_mean

from .case_cli import case_recipe
from .objective import MetricObjective
from .service import assessment


MICROSECONDS_PER_UNIT = {"ns": 0.001, "us": 1, "µs": 1, "μs": 1, "ms": 1000, "s": 1_000_000}


def shape_column(contract, contexts):
    """Join opaque metric contexts to the frozen harness's declared cases for display."""
    def read_file(name):
        return (contract / name).read_bytes()

    try:
        shapes = json.loads(read_file("shapes.json"))
        specs = shapes if isinstance(shapes, dict) else {}
    except (OSError, ValueError):
        specs = {}
    if (contract / "case.json").is_file():
        try:
            _, cases, legacy = case_recipe(read_file)
        except (OSError, ValueError):
            pass  # Diagnostics are optional for full-suite acceptance.
        else:
            specs = cases | specs if legacy else specs | cases
    fields = {}
    for key in contexts:
        spec = specs.get(key)
        if not isinstance(spec, dict):
            if spec is not None:
                fields[key] = {("case", "workload"): spec}
            continue
        init = spec.get("init_kwargs")
        inputs = spec.get("input_kwargs")
        if (spec.keys() <= {"input_kwargs", "init_kwargs"} and
                (init is None or isinstance(init, dict)) and isinstance(inputs, dict)):
            # Keep constructor and input arguments distinct even if both use the same name.
            fields[key] = {("init", k): v for k, v in (init or {}).items()}
            fields[key].update({("input", k): v for k, v in inputs.items()})
        else:
            fields[key] = {("case", k): v for k, v in spec.items()}

    axes = next(iter(fields.values()), {})
    shared = bool(axes) and len(fields) == len(contexts) and all(
        args.keys() == axes.keys() for args in fields.values()
    )

    def axis_name(axis):
        scope, name = axis
        return f"init.{name}" if scope == "init" else name

    heading = "(" + ", ".join(map(axis_name, axes)) + ")" if shared else "Shape"
    labels = {}
    for key in contexts:
        args = fields.get(key)
        if not args:
            labels[key] = key
            continue
        parts = []
        for axis in (axes if shared else args):
            value = json.dumps(args[axis], ensure_ascii=False, separators=(",", ":"), sort_keys=True)
            parts.append(value if shared else f"{axis_name(axis)}={value}")
        labels[key] = "(" + ", ".join(parts) + ")"
    counts = Counter(labels.values())
    for key, label in labels.items():
        if counts[label] > 1:
            labels[key] = f"{label} [{key}]"
    return heading, labels


def latencies(record):
    return {m.context: m.value * MICROSECONDS_PER_UNIT[m.unit] for m in record.metrics
            if m.name == "latency" and m.context and m.unit in MICROSECONDS_PER_UNIT and m.value > 0}


def aggregate(record, values):
    for m in record.metrics:
        if m.name in ("geomean", "latency_geomean") and not m.context and m.unit in MICROSECONDS_PER_UNIT:
            return m.value * MICROSECONDS_PER_UNIT[m.unit]
    return geometric_mean(values.values())


def previous_best(db, task_id, candidate, current, values, goal):
    # Publication time matters. A winner published during or after this
    # measurement cannot be its own historical incumbent.
    rows = db.execute("""
        SELECT e.assessment FROM submissions s JOIN evaluations e ON e.id=s.evaluation_id
        WHERE s.task_id=? AND s.created < ? ORDER BY s.created, s.id
    """, (task_id, candidate["created"]))
    best, best_score = None, float("inf")
    for row in rows:
        other = assessment(json.loads(row["assessment"]))
        if other.environment != current.environment or not goal.eligible(other):
            continue
        timings = latencies(other)
        if timings.keys() == values.keys():
            score = aggregate(other, timings)
            if score < best_score:
                best, best_score = other, score
    return best


def comparison_prompt(db, task_id, contract, goal, candidate, full_prompt=None):
    current = assessment(json.loads(candidate["assessment"]))
    values = latencies(current)
    if not values:
        return full_prompt or goal.describe()
    metrics = goal.metrics if isinstance(goal, MetricObjective) else []
    geometric_objective = (len(metrics) == 1 and metrics[0]["name"] in ("geomean", "latency_geomean")
                           and metrics[0]["direction"] == "minimize" and metrics[0]["unit"] in MICROSECONDS_PER_UNIT
                           and not metrics[0].get("context"))
    baseline_only = candidate["role"] == "baseline"
    best = current if baseline_only else previous_best(db, task_id, candidate, current, values, goal)
    reference = "previous best" if geometric_objective else "lowest accepted geomean"
    if baseline_only:
        reference = "baseline"
    elif best is None:
        row = db.execute("""
            SELECT assessment FROM evaluations WHERE task_id=? AND role='baseline' AND scope='acceptance'
            AND state='finished' AND created < ? ORDER BY created DESC LIMIT 1
        """, (task_id, candidate["created"])).fetchone()
        if row and row["assessment"]:
            baseline = assessment(json.loads(row["assessment"]))
            if (baseline.verdict == "pass" and baseline.complete and baseline.environment == current.environment
                    and latencies(baseline).keys() == values.keys()):
                best, reference = baseline, "baseline"
    before = latencies(best) if best is not None else {}
    heading, labels = shape_column(contract, values)
    col_width = max(len(heading), len("Geometric mean"), *(len(label) for label in labels.values())) + 4

    def row(label, old, new):
        left = f"{old:.3f}" if old is not None else "—"
        right = f"{new:.3f}" if new is not None else "—"
        return f"{label:<{col_width}}{left} → {right}"

    instruction = full_prompt or goal.describe()
    if geometric_objective and not full_prompt and not goal.constraints:
        instruction = f"Continue optimizing the kernel to minimize geometric mean latency across all {len(values)} cases."
    lines = [instruction.rstrip(), "", f"{heading:<{col_width}}Latency in µs ({reference} → candidate)",
             row("Geometric mean", aggregate(best, before) if best is not None else None, None if baseline_only else aggregate(current, values))]
    lines.append("")
    for key, latency in values.items():
        lines.append(row(labels[key], before.get(key), None if baseline_only else latency))
    return "\n".join(lines)


def continuation_prompt(service, task_id, goal, full_prompt=None):
    with service.store.connect() as db:
        db.execute("BEGIN")  # Read evaluation and publication records from one snapshot.
        latest = db.execute("""
            SELECT id, state, assessment FROM evaluations WHERE task_id=? AND role='candidate'
            AND scope='acceptance' ORDER BY created DESC, id DESC LIMIT 1
        """, (task_id,)).fetchone()
        candidate = db.execute("""
            SELECT id, role, created, assessment FROM evaluations WHERE task_id=? AND role IN ('candidate','baseline')
            AND scope='acceptance' AND state='finished' AND json_extract(assessment, '$.complete')=1
            AND json_extract(assessment, '$.verdict')='pass'
            ORDER BY (role='candidate') DESC, created DESC, id DESC LIMIT 1
        """, (task_id,)).fetchone()
        message = full_prompt or goal.describe()
        if candidate is not None:
            message = comparison_prompt(db, task_id, service.directory(task_id) / "contract",
                                        goal, candidate, full_prompt)
        if latest is not None and (candidate is None or latest["id"] != candidate["id"]):
            result = json.loads(latest["assessment"] or "{}")
            status = result.get("verdict", latest["state"])
            message += f"\n\nLatest acceptance evaluation {latest['id']}: {status} (no complete passing measurement)."
        return message
