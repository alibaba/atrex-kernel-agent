"""Read-only, privacy-filtered Light Session observations for the Dashboard."""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from collections import deque
from collections import OrderedDict
import threading
from typing import Any, Iterator

from aka.workflow.light.support.paths import supervisor_campaign_base_root


_MAX_LINE_BYTES = 2 * 1024 * 1024
_MAX_LIMIT = 500
_TEXT_LIMIT = 16_000
_CURSOR_EVENT_IDS = 32
_INDEX_LIMIT = 32
_NATIVE_INDEXES: OrderedDict[str, dict[str, Any]] = OrderedDict()
_NATIVE_INDEX_LOCK = threading.Lock()
_STATUS_TAIL_BYTES = 64 * 1024


class CursorExpired(ValueError):
    """The session stream changed since this cursor was issued."""


def _campaign_root(workspace: Path) -> Path:
    workspace = Path(workspace).expanduser().resolve()
    if not workspace.is_dir():
        raise ValueError(f"Campaign workspace does not exist: {workspace}")
    # A direct campaign checkout can be read without requiring a private identity
    # marker. This also makes archived Campaign directories portable.
    if any((workspace / name).exists() for name in ("lineages", "segments", "measurements")):
        return workspace
    return supervisor_campaign_base_root(workspace).resolve()


def _regular_file(path: Path) -> bool:
    try:
        return not path.is_symlink() and stat.S_ISREG(path.stat(follow_symlinks=False).st_mode)
    except OSError:
        return False


def _has_symlink_parent(path: Path, root: Path) -> bool:
    try:
        relative = path.relative_to(root)
    except ValueError:
        return True
    current = root
    if current.is_symlink():
        return True
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            return True
    return False


def _session_directories(root: Path, requested_workspace: Path | None = None) -> list[Path]:
    candidates: set[Path] = set()
    patterns = (
        "segments/episodes/e*/sessions/run-*",
        "lineages/t*/segments/episodes/e*/sessions/run-*",
        "measurements/reviews/*/v*/captures/*/run-*",
        "measurements/reviews/*/attempts/*/captures/*/run-*",
    )
    for pattern in patterns:
        for path in root.glob(pattern):
            if path.name.startswith("run-") and not path.is_symlink():
                conversation = path / "conversation.jsonl"
                if _regular_file(conversation) and not _has_symlink_parent(conversation, root):
                    candidates.add(path)
    # SessionCapture's default is a sibling of the Agent workspace so the
    # observation archive stays outside its checkout. Discover those live
    # runs from the Campaign scopes instead of scanning arbitrary directories.
    workspaces = []
    for path in root.glob("lineages/t*/agent-workspace"):
        if path.is_dir() and not _has_symlink_parent(path, root):
            workspaces.append(path)
    for path in root.glob("measurements/reviews/*/workspace"):
        if path.is_dir() and not _has_symlink_parent(path, root):
            workspaces.append(path)
    for path in root.glob("measurements/reviews/*/attempts/*/workspace"):
        if path.is_dir() and not _has_symlink_parent(path, root):
            workspaces.append(path)
    if requested_workspace is not None:
        requested_workspace = Path(requested_workspace).expanduser().resolve()
        if requested_workspace.is_dir():
            workspaces.append(requested_workspace)
    workspaces.append(root)
    for workspace in workspaces:
        trace_root = workspace.parent / ".atrex-session-traces" / workspace.name
        if trace_root.is_symlink() or not trace_root.is_dir():
            continue
        for path in trace_root.glob("run-*"):
            conversation = path / "conversation.jsonl"
            if (
                path.name.startswith("run-")
                and _regular_file(conversation)
                and not _has_symlink_parent(conversation, workspace.parent)
            ):
                candidates.add(path)
    return sorted(candidates, key=lambda item: str(item))


def _read_metadata(path: Path) -> dict[str, Any]:
    if not _regular_file(path):
        return {}
    try:
        if path.stat().st_size > 1024 * 1024:
            return {}
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _label(relative: str) -> str:
    parts = Path(relative).parts
    if "lineages" in parts:
        index = parts.index("lineages")
        lineage = parts[index + 1] if index + 1 < len(parts) else "campaign"
        episode = next((part for part in parts if re.fullmatch(r"e[0-9]+", part)), "episode")
        return f"{lineage} · {episode} · {parts[-1]}"
    if "reviews" in parts:
        index = parts.index("reviews")
        review = parts[index + 1] if index + 1 < len(parts) else "review"
        return f"Review {review} · {parts[-1]}"
    episode = next((part for part in parts if re.fullmatch(r"e[0-9]+", part)), "episode")
    return f"{episode} · {parts[-1]}"


def _scope_fields(relative: str) -> dict[str, str | int]:
    parts = Path(relative).parts
    fields = {}
    if "lineages" in parts:
        index = parts.index("lineages")
        if index + 1 < len(parts) and re.fullmatch(r"t[0-9]+", parts[index + 1]):
            fields["lineage"] = parts[index + 1]
    episode = next((part for part in parts if re.fullmatch(r"e[0-9]+", part)), None)
    if episode:
        fields["episode"] = int(episode[1:])
    return fields


def _conversation_status(path: Path) -> str:
    """Find the terminal record with a bounded tail read and no-follow open."""
    try:
        descriptor, info = _open_stream(path)
    except (KeyError, OSError):
        return "unknown"

    try:
        start = max(0, info.st_size - _STATUS_TAIL_BYTES)
        try:
            tail = os.pread(descriptor, info.st_size - start, start)
        except OSError:
            return "unknown"
        if start:
            # The first line may start before the bounded window.
            boundary = tail.find(b"\n")
            if boundary < 0:
                return "unknown"
            tail = tail[boundary + 1:]
        # The producer terminates records with newlines; ignore a partial tail row.
        lines = tail.split(b"\n")[:-1]
        for line in reversed(lines):
            try:
                record = json.loads(line)
            except (UnicodeError, json.JSONDecodeError):
                continue
            if isinstance(record, dict) and record.get("type") == "session_end":
                candidate = record.get("state")
                if isinstance(candidate, str) and candidate in {
                    "completed", "failed", "timed_out", "interrupted"
                }:
                    return candidate
                return "unknown"
        return "unknown"
    finally:
        os.close(descriptor)


def list_sessions(workspace: str | os.PathLike[str]) -> list[dict[str, str | int]]:
    """Return managed Light Session summaries without exposing capture bodies."""
    root = _campaign_root(Path(workspace))
    sessions = []
    for directory in _session_directories(root, Path(workspace)):
        try:
            relative = directory.relative_to(root).as_posix()
        except ValueError:
            relative = "live-session-traces/" + directory.name
        # Capture run IDs are UUID-backed and globally unique. Using only the
        # basename also keeps the public identifier URL-safe and path-free.
        session_id = directory.name
        capture = _read_metadata(directory / "token-usage.json")
        state = capture.get("state")
        if isinstance(state, str) and state in {
            "running", "completed", "failed", "timed_out", "interrupted"
        }:
            status = state
        else:
            status = _conversation_status(directory / "conversation.jsonl")
        sessions.append((
            directory / "conversation.jsonl",
            {"id": session_id, "label": _label(relative), "status": status,
             **_scope_fields(relative)},
        ))
    def modified_at(row: tuple[Path, dict[str, str | int]]) -> int:
        try:
            return row[0].stat(follow_symlinks=False).st_mtime_ns
        except OSError:
            return 0

    sessions.sort(key=modified_at, reverse=True)
    return [row for _path, row in sessions]


def _safe_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    return text[:_TEXT_LIMIT]


def _blocks_text(value: object, allowed: frozenset[str]) -> str | None:
    if isinstance(value, str):
        return _safe_text(value)
    if not isinstance(value, list):
        return None
    chunks = []
    for block in value:
        if (
            not isinstance(block, dict)
            or not isinstance(block.get("type"), str)
            or block.get("type") not in allowed
        ):
            continue
        text = _safe_text(block.get("text"))
        if text:
            chunks.append(text)
    return _safe_text("\n".join(chunks))


def _provider_projection(event: object) -> tuple[str, str] | None:
    """Extract assistant prose and bounded tool labels from provider event shapes."""
    if not isinstance(event, dict):
        return None

    # Only conversational channels are displayable, even when a provider uses
    # a generic message/text envelope for private analysis.
    for envelope in (event, event.get("message"), event.get("payload"), event.get("item")):
        if isinstance(envelope, dict):
            if envelope.get("channel") not in (None, "final", "commentary", "assistant"):
                return None
            if envelope.get("phase") in ("analysis", "reasoning", "thinking"):
                return None

    # Claude native JSONL and the stream-json copy.
    event_type = event.get("type")
    if event_type == "assistant":
        message = event.get("message")
        if not isinstance(message, dict):
            return None
        text = _blocks_text(message.get("content"), frozenset({"text", "output_text"}))
        if text:
            return ("assistant", text)
        content = message.get("content")
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_use":
                    name = block.get("name")
                    if isinstance(name, str) and name and all(
                        char.isalnum() or char in "_.:-" for char in name
                    ):
                        return ("tool", "Tool: " + name[:80])
        return None
    if event_type == "user":
        message = event.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict) or block.get("type") != "tool_result":
                    continue
                status = "Tool failed" if block.get("is_error") is True else "Tool finished"
                return ("tool", status)
        return None

    # Codex JSONL has appeared both as response_item payloads and as item
    # lifecycle events. Tool calls, command output, and reasoning items are
    # deliberately excluded by requiring a message/agent_message text item.
    payload = event.get("payload")
    if event_type == "response_item" and isinstance(payload, dict):
        if payload.get("type") == "message" and payload.get("role") == "assistant":
            text = _blocks_text(payload.get("content"), frozenset({"output_text", "text"}))
            return ("assistant", text) if text else None
    item = event.get("item")
    if isinstance(event_type, str) and event_type in {
        "item.started", "item.updated", "item.completed"
    } and isinstance(item, dict):
        if item.get("type") == "agent_message":
            text = _safe_text(item.get("text"))
            return ("assistant", text) if text else None
        if item.get("type") == "command_execution":
            if event_type == "item.started":
                return ("tool", "Tool: command_execution")
            return ("tool", "Tool failed" if item.get("exit_code") not in (None, 0) else "Tool finished")
    if isinstance(event_type, str) and event_type in {
        "response.output_text.delta", "response.output_text.done"
    }:
        text = _safe_text(event.get("delta", event.get("text")))
        return ("assistant", text) if text else None
    return None


def _record_projection(record: object) -> tuple[str, str, str | None] | None:
    if not isinstance(record, dict):
        return None
    record_type = record.get("type")
    if record_type == "session_start":
        at = record.get("started_at")
        return "lifecycle", "Session started", at if isinstance(at, str) else None
    if record_type == "session_end":
        state = record.get("state")
        safe_state = (
            state
            if isinstance(state, str) and state in {
                "completed", "failed", "timed_out", "interrupted"
            }
            else "finished"
        )
        return "lifecycle", "Session " + safe_state.replace("_", " "), None
    if record_type == "provider_event" and record.get("source") == "provider":
        if record.get("path") == "provider/stderr.log":
            return None
        projected = _provider_projection(record.get("event"))
        if projected:
            role, text = projected
            at = record.get("at") or record.get("timestamp")
            event = record.get("event")
            if not isinstance(at, str) and isinstance(event, dict):
                candidate = event.get("timestamp") or event.get("created_at")
                at = candidate if isinstance(candidate, str) else None
            return role, text, at if isinstance(at, str) else None
    return None


def _cursor_encode(value: dict[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(encoded).decode().rstrip("=")


def _cursor_decode(value: str) -> dict[str, Any]:
    try:
        raw = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
        decoded = json.loads(raw)
    except (ValueError, TypeError, json.JSONDecodeError) as error:
        raise CursorExpired("Invalid session cursor") from error
    if not isinstance(decoded, dict):
        raise CursorExpired("Invalid session cursor")
    return decoded


def _open_stream(path: Path) -> tuple[int, os.stat_result]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise KeyError("Unknown session") from error
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise KeyError("Unknown session")
        return descriptor, info
    except BaseException:
        os.close(descriptor)
        raise


def _witness(descriptor: int, position: int) -> str:
    """Hash a bounded head and the bytes immediately before a cursor position."""
    digest = hashlib.sha256()
    head = os.pread(descriptor, min(128, position), 0)
    tail_start = max(0, position - 4096)
    tail = os.pread(descriptor, position - tail_start, tail_start)
    digest.update(head)
    digest.update(b"\0")
    digest.update(tail)
    return digest.hexdigest()


def _token(
    *, session_id: str, campaign: str, info: os.stat_result,
    descriptor: int, position: int, recent_ids: deque[str],
) -> str:
    return _cursor_encode({
        "v": 1,
        "session": session_id,
        "campaign": campaign,
        "dev": info.st_dev,
        "ino": info.st_ino,
        "pos": position,
        "size": info.st_size,
        "mtime": info.st_mtime_ns,
        "witness": _witness(descriptor, position),
        "events": list(recent_ids),
    })


def _validate_cursor(
    cursor: dict[str, Any], *, session_id: str, campaign: str,
    info: os.stat_result, descriptor: int,
) -> tuple[int, bool, list[str]]:
    position = cursor.get("pos")
    previous_size = cursor.get("size")
    previous_mtime = cursor.get("mtime")
    event_ids = cursor.get("events")
    if not isinstance(event_ids, list) or any(not isinstance(value, str) for value in event_ids):
        raise CursorExpired("Invalid session cursor")
    if (
        cursor.get("v") != 1
        or cursor.get("session") != session_id
        or cursor.get("campaign") != campaign
        or cursor.get("dev") != info.st_dev
        or cursor.get("ino") != info.st_ino
        or type(position) is not int
        or type(previous_size) is not int
        or type(previous_mtime) is not int
        or position < 0
        or info.st_size < previous_size
        or (info.st_size == previous_size and info.st_mtime_ns != previous_mtime)
    ):
        raise CursorExpired("Session stream changed; request a fresh snapshot")
    unchanged = (
        info.st_size == previous_size
        and info.st_mtime_ns == previous_mtime
        and position == previous_size
    )
    if unchanged:
        return position, True, event_ids
    if (
        position > info.st_size
        or (position and os.pread(descriptor, 1, position - 1) != b"\n")
        or cursor.get("witness") != _witness(descriptor, position)
    ):
        raise CursorExpired("Session stream changed; request a fresh snapshot")
    return position, False, event_ids


def _jsonl_records(
    descriptor: int, start: int, end_limit: int,
) -> Iterator[tuple[int, object]]:
    """Yield complete JSONL records using bounded chunks."""
    offset = start
    pending = bytearray()
    oversized = False
    while offset < end_limit:
        chunk = os.pread(descriptor, min(64 * 1024, end_limit - offset), offset)
        if not chunk:
            return
        offset += len(chunk)
        cursor = 0
        while cursor < len(chunk):
            newline = chunk.find(b"\n", cursor)
            piece_end = len(chunk) if newline < 0 else newline + 1
            piece = chunk[cursor:piece_end]
            if not oversized:
                if len(pending) + len(piece) > _MAX_LINE_BYTES:
                    oversized = True
                    pending.clear()
                else:
                    pending.extend(piece)
            cursor = piece_end
            if newline < 0:
                break
            end = offset - len(chunk) + cursor
            if not oversized:
                try:
                    record = json.loads(pending)
                except (UnicodeError, json.JSONDecodeError):
                    record = None
                yield end, record
            pending.clear()
            oversized = False


def _event_key(event: object) -> str | None:
    identifier = event.get("uuid") if isinstance(event, dict) else None
    if isinstance(identifier, str) and identifier:
        return hashlib.sha256(identifier.encode("utf-8", errors="surrogatepass")).hexdigest()[:24]
    return None


def _native_event_ids(path: Path, descriptor: int, info: os.stat_result) -> set[str]:
    """Reuse a bounded generation index; append polls scan only their new suffix."""
    key = str(path)
    with _NATIVE_INDEX_LOCK:
        previous = _NATIVE_INDEXES.get(key)
        can_extend = bool(
            previous
            and previous["dev"] == info.st_dev
            and previous["ino"] == info.st_ino
            and previous["offset"] <= info.st_size
            and info.st_size >= previous["size"]
            and _witness(descriptor, previous["offset"]) == previous["witness"]
        )
        if can_extend:
            if info.st_size == previous["size"] and info.st_mtime_ns == previous["mtime"]:
                _NATIVE_INDEXES.move_to_end(key)
                return previous["ids"]
            native_ids = set(previous["ids"])
            start = previous["offset"]
        else:
            native_ids = set()
            start = 0

        for _end, record in _jsonl_records(descriptor, start, info.st_size):
            if not isinstance(record, dict) or record.get("type") != "provider_event":
                continue
            source_path = record.get("path")
            if source_path in {"provider/stdout.stream-json", "provider/stderr.log"}:
                continue
            event = record.get("event")
            identifier = _event_key(event)
            if isinstance(identifier, str):
                native_ids.add(identifier)
        offset = _last_complete_offset(descriptor, info.st_size)
        _NATIVE_INDEXES[key] = {
            "dev": info.st_dev,
            "ino": info.st_ino,
            "size": info.st_size,
            "mtime": info.st_mtime_ns,
            "offset": offset,
            "witness": _witness(descriptor, offset),
            "ids": native_ids,
        }
        _NATIVE_INDEXES.move_to_end(key)
        while len(_NATIVE_INDEXES) > _INDEX_LIMIT:
            _NATIVE_INDEXES.popitem(last=False)
        return native_ids


def _visible_rows(
    descriptor: int, start: int, end_limit: int,
    *, native_ids: set[str],
    seen_ids: set[str], recent_ids: deque[str],
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield safe rows, preferring native records over mirrored stdout events."""
    for end, record in _jsonl_records(descriptor, start, end_limit):
        if isinstance(record, dict) and record.get("type") == "provider_event":
            if record.get("path") == "provider/stderr.log":
                continue
            event = record.get("event")
            identifier = _event_key(event)
            if isinstance(identifier, str):
                if record.get("path") == "provider/stdout.stream-json" and identifier in native_ids:
                    continue
                if identifier in seen_ids:
                    continue
                if len(recent_ids) == recent_ids.maxlen:
                    seen_ids.discard(recent_ids[0])
                recent_ids.append(identifier)
                seen_ids.add(identifier)
        projection = _record_projection(record)
        if projection:
            kind, text, at = projection
            row = {"kind": kind, "text": text, "at": at}
            if isinstance(record, dict) and record.get("type") == "provider_event":
                event = record.get("event")
                if isinstance(event, dict) and isinstance(event.get("uuid"), str):
                    row["_provider_id"] = event["uuid"]
            yield end, row


def _page_rows(
    rows: Iterator[tuple[int, dict[str, Any]]], limit: int,
    recent_ids: deque[str], seen_ids: set[str],
) -> tuple[list[tuple[int, dict[str, Any]]], bool]:
    iterator = iter(rows)
    selected = []
    for _ in range(limit):
        try:
            selected.append(next(iterator))
        except StopIteration:
            return selected, False
    before = list(recent_ids)
    try:
        next(iterator)
    except StopIteration:
        return selected, False
    recent_ids.clear()
    recent_ids.extend(before)
    seen_ids.clear()
    seen_ids.update(before)
    return selected, True


def session_events(
    workspace: str | os.PathLike[str],
    session_id: str,
    *,
    after: str | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    """Read the latest safe events, then resume forward from an opaque cursor."""
    if type(limit) is not int or not 1 <= limit <= _MAX_LIMIT:
        raise ValueError(f"limit must be an integer from 1 to {_MAX_LIMIT}")
    root = _campaign_root(Path(workspace))
    if not isinstance(session_id, str) or not session_id:
        raise KeyError(session_id)
    if not session_id.startswith("run-") or any(
        character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.:-"
        for character in session_id
    ):
        raise KeyError(session_id)
    matches = [
        path for path in _session_directories(root, Path(workspace))
        if path.name == session_id
    ]
    if len(matches) != 1:
        raise KeyError(session_id)
    directory = matches[0]
    try:
        relative = directory.relative_to(root).as_posix()
    except ValueError:
        relative = "live-session-traces/" + directory.name
    path = directory / "conversation.jsonl"
    if not _regular_file(path):
        raise KeyError(session_id)
    descriptor, info = _open_stream(path)
    campaign = hashlib.sha256(str(root).encode()).hexdigest()
    try:
        # Use the fstat boundary so a concurrent append belongs to the next poll.
        end_limit = info.st_size
        if after is None:
            native_ids = _native_event_ids(path, descriptor, info)
            selected = deque(maxlen=limit)
            recent_ids = deque(maxlen=_CURSOR_EVENT_IDS)
            seen_ids: set[str] = set()
            for end, row in _visible_rows(
                descriptor, 0, end_limit, native_ids=native_ids,
                seen_ids=seen_ids, recent_ids=recent_ids,
            ):
                selected.append((end, row))
            # The cursor skips all complete records, including private/invalid
            # rows. Find the last complete line with a bounded reverse scan.
            position = _last_complete_offset(descriptor, info.st_size)
            has_more = False
        elif after == "start":
            native_ids = _native_event_ids(path, descriptor, info)
            recent_ids = deque(maxlen=_CURSOR_EVENT_IDS)
            seen_ids = set()
            selected, has_more = _page_rows(
                _visible_rows(
                    descriptor, 0, end_limit, native_ids=native_ids,
                    seen_ids=seen_ids, recent_ids=recent_ids,
                ), limit, recent_ids, seen_ids,
            )
            position = selected[-1][0] if has_more else _last_complete_offset(descriptor, end_limit)
        else:
            cursor = _cursor_decode(after)
            position, unchanged, cursor_event_ids = _validate_cursor(
                cursor, session_id=session_id,
                campaign=campaign,
                info=info, descriptor=descriptor,
            )
            recent_ids = deque(cursor_event_ids[-_CURSOR_EVENT_IDS:], maxlen=_CURSOR_EVENT_IDS)
            seen_ids = set(recent_ids)
            if unchanged:
                return {
                    "events": [],
                    "next_cursor": after,
                    "has_more": False,
                }
            selected, has_more = _page_rows(
                _visible_rows(
                    descriptor, position, end_limit,
                    native_ids=_native_event_ids(path, descriptor, info),
                    seen_ids=seen_ids, recent_ids=recent_ids,
                ), limit, recent_ids, seen_ids,
            )
            if has_more:
                position = selected[-1][0]
            else:
                position = _last_complete_offset(descriptor, info.st_size)
                if position < cursor["pos"]:
                    raise CursorExpired("Session stream was truncated")

        events = []
        for end, row in selected:
            public_row = {key: value for key, value in row.items() if not key.startswith("_")}
            event_id = hashlib.sha256(
                f"{session_id}\0{end}\0{public_row['kind']}\0{public_row['text']}".encode()
            ).hexdigest()[:24]
            events.append({"id": event_id, **public_row})
        return {
            "events": events,
            "next_cursor": _token(
                session_id=session_id, campaign=campaign,
                info=info, descriptor=descriptor, position=position,
                recent_ids=recent_ids,
            ),
            "has_more": has_more,
        }
    finally:
        os.close(descriptor)


def _last_complete_offset(descriptor: int, size: int) -> int:
    """Return the byte after the last newline, without loading the file."""
    offset = size
    while offset:
        start = max(0, offset - 64 * 1024)
        chunk = os.pread(descriptor, offset - start, start)
        newline = chunk.rfind(b"\n")
        if newline >= 0:
            return start + newline + 1
        offset = start
    return 0
