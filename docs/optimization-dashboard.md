# AKA Light read-only dashboard

The dashboard reads the same Campaign snapshots as the eight supported observability commands.
It shows lineage activity, Direction/Experiment state, tokens, passing full Evaluates, submission
reviews, accepted winners, Runtime calls, Agate attempts, and Gateway evidence. It does not launch
jobs, submit Kernels, retry, cancel, or change Campaign state.

The [Dashboard Skill](../skills/atrex-aka-light-dashboard/SKILL.md) provides a local-user workflow,
including a Vector Add example, background startup, verification and captured snapshots in
[Chinese](../skills/atrex-aka-light-dashboard/references/local-dashboard.md) and
[English](../skills/atrex-aka-light-dashboard/references/local-dashboard.en.md).

![Read-only Dashboard observation flow from browser or platform through the HTTP server to Campaign session and measurement data.](assets/dashboard-observation.svg)

## Run locally

Use the merged AKA checkout and the Python environment used by Light:

```bash
python3 /path/to/aka/observability/light_dashboard.py /path/to/campaign --port 8765
```

Open the printed loopback URL. The script uses the checkout's `src/` and `observability/` modules,
including the shared HTTP server and bundled fonts; it does not require the removed Legacy
workflow, observation adapter, or an additional Dashboard wheel. The Campaign must contain
`campaign.json`. A lineage's `agent-workspace/` is not the Campaign root.

From an installed release, use the same viewer through its module entry point:

```bash
python -m pip install atrex-aka-dashboard==0.3.2
python -m aka.dashboard /path/to/campaign --port 8765
```

To watch several Campaigns, start the viewer against their common workspace, even while it is empty:

```bash
python -m aka.dashboard --logdir /path/to/runs
```

The sidebar lists immediate, visible Campaign directories containing `campaign.json`.
New Campaigns appear on refresh. Select one to see its measurements and call details.
If the selected Campaign disappears, its URL stays selected and the viewer waits for it to
return. Choose another Campaign in the sidebar to switch immediately.
Passing a Campaign root to `--logdir` opens that Campaign directly.
Use the positional file argument to reopen a captured JSON snapshot.

The Dashboard package installs matching `0.3.0` Framework and Light packages,
including the observability modules, HTML and fonts. No Dashboard plugin,
`observation_source` provider, or separate startup profile is needed.

| Option | Default | Meaning |
|---|---|---|
| `--logdir DIR` | Alternative to `source` | Watch a Campaign directory or a workspace containing Campaigns |
| `source` | Alternative to `--logdir` | Campaign root, or a previously captured dashboard JSON |
| `--host` | `127.0.0.1` | Loopback only; other hosts are rejected |
| `--port` | `8765` | HTTP port; `0` chooses a free port |
| `--refresh-ms` | `5000` | Positive browser refresh interval in milliseconds |
| `--capture PATH` | None | Capture once to JSON and exit without serving HTTP |

## Observe a remote Campaign

Capture on the machine or Sandbox actually running the Campaign, then download only that JSON:

```bash
python3 /path/to/aka/observability/light_dashboard.py /path/to/campaign \
  --capture /tmp/light-dashboard.json
# After downloading the snapshot:
python3 /path/to/aka/observability/light_dashboard.py /local/light-dashboard.json
```

A capture is a point-in-time observation (`captured_at`), not a live connection. The local viewer
preserves the captured remote liveness instead of inspecting local PIDs or locks. Capture again
to obtain fresh remote state. Private evidence and raw responses may be present in the JSON;
keep it with the Campaign's other audit artifacts.

## Sources and interpretation

- `light_lineage_status.py`: current lineage/Session/Research activity and token attribution.
  Process liveness comes from the actual Campaign writer lease, combined with lineage state and
  active Supervisor requests. A stale checkpoint alone is not proof of a running process.
- `light_kernel_history.py`: passing full Evaluates and nested submission revisions, bound to
  exact Agent Git commits, with performance and cumulative token checkpoints.
- `light_kernel_best.py`: best accepted submissions by GeoMean and individual Shape.
- `light_runtime_calls.py` and `light_agate_calls.py`: logical Runtime calls and physical Agate
  attempts, with explicit success/failure/pending/unknown states and observed timing coverage.
- `export_light_gateway_record.py`: the Gateway Record's request, Runtime audits, raw Agate
  attempts, and Agent-facing response. A Record can be consumed by multiple lineages while its
  canonical evidence stays in the Campaign Measurement Store.

Missing evidence remains unavailable; missing token usage is not zero. Review time is not GPU
queue time. The viewer does not reinterpret an ordinary Episode stop as promotion or rejection.

The HTTP API accepts read-only GET requests. In workspace mode, get Campaign IDs from
`GET /api/runs` and send the selected ID as the URL-encoded `run` query parameter on summary
and detail requests. Each response describes one Campaign. Runtime/Agate detail filters support `kind`,
`status`, `lineage`, and bounded `last` (1–500). Gateway details use a complete Gateway Record ID;
Runtime details use the audited Runtime request ID. POST/PUT/PATCH/DELETE are rejected.

See [中文工具手册](../observability/USAGE.md), [English tool guide](../observability/USAGE.en.md),
and the [observability Skill](../skills/atrex-aka-light-observability/SKILL.md).

## Platform observation API

Dashboard 0.3.2 adds the Sessions tab and platform observations. Start the viewer alongside the Campaign. A platform can forward the loopback HTTP
port through its authenticated Sandbox connection. The browser and platform clients
use the same read-only resources. Neither needs a session upload or an Agent hook.

| GET resource | Returned evidence |
|---|---|
| `/api/runs` | Discovered Campaign IDs and suggested refresh interval |
| `/api/progress` | Observation time, current work and elapsed seconds for each lineage, recorded Episodes, token totals and milestone receipts |
| `/api/sessions` | Session IDs for the selected Campaign, including retained sessions |
| `/api/sessions/{id}/events` | Visible assistant messages, tool activity and lifecycle events, in order |
| `/api/artifacts` | Available source and measurement artifacts with stable IDs and evaluation identity |
| `/api/artifacts/{id}` | Download the selected artifact |
| `/api/summary`, `/api/kernels`, `/api/winners` | Baseline commit, measured candidates and accepted results, including shape-level winners |
| `/api/lineages`, `/api/runtime-calls`, `/api/agate-calls` | Research activity, Runtime requests and GPU execution attempts |
| `/api/runtime-requests/{id}`, `/api/gateway-records/{id}` | Detailed execution evidence for a recorded request or Gateway operation, including raw diagnostics |

For example, a client can discover a Campaign and start following its session:

```bash
base=http://127.0.0.1:8765
curl -fsS "$base/api/runs"
run=my-campaign                    # id returned by /api/runs
curl -fsSG "$base/api/progress" --data-urlencode "run=$run"
curl -fsSG "$base/api/sessions" --data-urlencode "run=$run"
session=SESSION_ID                 # id returned by /api/sessions
curl -fsSG "$base/api/sessions/$session/events" --data-urlencode "run=$run" --data limit=100
```

The first events page returns the latest visible events (default 100, maximum 500).
To backfill the entire retained session, request the first page with `after=start`.
Pass its opaque `next_cursor` as `after` on the next request. Drain pending pages
when `has_more` is true, then poll using the advertised refresh interval.
Keep a cursor per Campaign and session. On HTTP 409 `cursor_expired`, replace the
displayed window with a fresh first page. A partial final record becomes visible
once its writer completes it. The feed omits private reasoning, system prompts
and raw tool payloads. Treat visible assistant text and downloadable source as
Campaign data when granting access.

Reconcile retained Episodes by lineage and Episode number, token milestones by
lineage and checkpoint ID, and measurements by Gateway Record and commit. The
progress response is an observation at a point in time. Polling can miss transient
activity between two observations. A milestone's cumulative token receipt already
includes earlier work. Use the total together with its measurement quality
(`exact`, `estimated`, `partial` or `unavailable`). Missing counters and unknown
stop reasons are JSON null. An active Campaign writer blocks recovery while it
holds the lease. An idle writer leaves recovery eligibility unknown until the
engine checks it. Read requests never run preparation.

For a measured candidate, join the evaluation and source entries in
`artifacts[]` by `evaluation_id` and `kernel_commit_id`. Download the evaluation
ID for JSON containing `evaluation_status`, `correctness` and `performance`;
download the source ID for a ZIP of the evaluated Git revision. Compare that
commit with `baseline_commit_id` in the summary or an accepted commit from
`/api/winners`. Failed measurements may also have source. Use passing results
and matching shapes and measurement conditions when comparing latency.
To explain a pending or failed stage, take the `runtime_request_id` or
`gateway_record_id` from its work or call record and fetch the corresponding
detail in the same Campaign. Restrict those raw diagnostic endpoints to
operators entitled to see the underlying logs.

New observation envelopes include `schema_version` and `run`. JSON snapshots
without the underlying Campaign files return HTTP 409 `not_captured` on these
resources. A missing session or artifact returns HTTP 404 `not_found`. A listed
artifact whose retained source cannot be safely reconstructed returns HTTP 409
`artifact_unavailable`.
