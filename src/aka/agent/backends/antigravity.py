from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import json
from pathlib import Path

from .base import (
    AgentBackendAdapter,
    BackendFiles,
    _json_events,
    token_usage_from_mapping,
)
from ..markers import phase_marker_receipts
from ..model import (
    AgentRuntimeCapabilities,
    NormalizedAgentEvent,
    TokenUsage,
    sum_token_usages,
)

_ALLOWED_SETTINGS = frozenset({
    "model",
    "agent",
    "mode",
    "disable_slash_commands",
    "print_timeout",
    "add_dir",
    "settings",
})


def antigravity_settings_args(raw: str) -> list[str]:
    """Convert ``ATREX_ANTIGRAVITY_SESSION_SETTINGS`` JSON into CLI flags."""
    if not raw:
        return []
    try:
        settings = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("ATREX_ANTIGRAVITY_SESSION_SETTINGS must be a JSON object") from exc
    if not isinstance(settings, dict):
        raise ValueError("ATREX_ANTIGRAVITY_SESSION_SETTINGS must be a JSON object")
    unknown = set(settings) - _ALLOWED_SETTINGS
    if unknown:
        raise ValueError(
            "unsupported Antigravity session setting(s): " + ", ".join(sorted(unknown))
        )
    arguments: list[str] = []
    for key, flag in (
        ("model", "--model"),
        ("agent", "--agent"),
        ("mode", "--mode"),
        ("print_timeout", "--print-timeout"),
    ):
        value = settings.get(key)
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Antigravity {key} setting must be a non-empty string")
        arguments += [flag, value.strip()]
    disable_slash = settings.get("disable_slash_commands")
    if disable_slash is not None:
        if not isinstance(disable_slash, bool):
            raise ValueError("Antigravity disable_slash_commands setting must be a boolean")
        if disable_slash:
            arguments.append("--disable-slash-commands")
    add_dir = settings.get("add_dir")
    if add_dir is not None:
        if not isinstance(add_dir, list) or any(
            not isinstance(item, str) or not item.strip() for item in add_dir
        ):
            raise ValueError("Antigravity add_dir setting must be a list of non-empty strings")
        for item in add_dir:
            arguments += ["--add-dir", item.strip()]
    session_settings = settings.get("settings")
    if session_settings is not None:
        if isinstance(session_settings, dict):
            arguments += ["--settings", json.dumps(session_settings, ensure_ascii=False)]
        elif isinstance(session_settings, str) and session_settings.strip():
            arguments += ["--settings", session_settings.strip()]
        else:
            raise ValueError(
                "Antigravity settings option must be a JSON object or non-empty path string"
            )
    return arguments


def antigravity_conversation_id_from_stream(stdout: str) -> str:
    """Return the Antigravity ``conversation_id`` announced in stream-json output."""
    for event in _json_events(stdout):
        conversation_id = event.get("conversation_id")
        if isinstance(conversation_id, str) and conversation_id.strip():
            return conversation_id.strip()
        for nested_key in ("result", "step_update", "init"):
            nested = event.get(nested_key)
            if isinstance(nested, Mapping):
                nested_id = nested.get("conversation_id")
                if isinstance(nested_id, str) and nested_id.strip():
                    return nested_id.strip()
    return ""


class AntigravityAdapter(AgentBackendAdapter):
    id = "antigravity"
    settings_variable = "ATREX_ANTIGRAVITY_SESSION_SETTINGS"
    supports_resume = True
    environment_variables = (
        "ATREX_ANTIGRAVITY_SESSION_SETTINGS",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "CLOUDSDK_CONFIG",
    )
    files = BackendFiles(
        (
            ".gemini/settings.json",
            ".gemini/config/config.json",
            ".gemini/antigravity-cli/jetski_state.pbtxt",
            ".gemini/antigravity/antigravity_state.pbtxt",
        ),
        (".gemini",),
        (),
        (),
    )
    capabilities = AgentRuntimeCapabilities(
        terminal_usage=True,
        usage_delta=True,
        phase_marker_receipt=True,
    )

    def __init__(self, runtime_assets_dir: Path | None = None) -> None:
        del runtime_assets_dir

    def build_command(
        self,
        prompt: str,
        session_id: str,
        reasoning_effort: str,
        settings: str,
    ) -> list[str]:
        del session_id
        command = [
            "antigravity",
            "--output-format",
            "stream-json",
            "--dangerously-skip-permissions",
            "--effort",
            reasoning_effort,
        ]
        command += antigravity_settings_args(settings)
        command.append(f"--print={prompt}")
        return command

    def resume_command(self, command, session_id: str) -> list[str]:
        if not session_id:
            raise RuntimeError("Antigravity resume requires a conversation id")
        command = list(command)
        for flag in ("--resume", "--conversation", "-r"):
            if flag in command:
                index = command.index(flag)
                command[index : index + 2] = ["--resume", session_id]
                return command
        return [*command[:-1], "--resume", session_id, command[-1]]

    def normalize_stream(
        self, stdout: str
    ) -> tuple[tuple[NormalizedAgentEvent, ...], TokenUsage]:
        normalized: list[NormalizedAgentEvent] = []
        deltas: list[TokenUsage] = []
        settled = False
        result_usage = TokenUsage.unavailable()
        result_num_turns: int | None = None

        for event in _json_events(stdout):
            kind = event.get("event")
            if kind == "step_update":
                update = event.get("step_update")
                if not isinstance(update, Mapping):
                    continue
                if update.get("state") == "DONE":
                    usage = token_usage_from_mapping(update.get("usage"))
                    if usage.total_tokens is not None:
                        deltas.append(usage)
                        normalized.append(
                            NormalizedAgentEvent(
                                sequence=len(normalized),
                                kind="usage_delta",
                                usage=usage,
                            )
                        )
                    if not update.get("is_error", False):
                        for field in ("output", "tool_output", "result", "text_delta"):
                            value = update.get(field)
                            if value is not None:
                                for action, phase, marker_id in phase_marker_receipts(value):
                                    normalized.append(
                                        NormalizedAgentEvent(
                                            sequence=len(normalized),
                                            kind="phase_marker",
                                            phase=phase,
                                            action=action,
                                            marker_id=marker_id,
                                        )
                                    )
            elif kind == "result":
                result = event.get("result")
                if not isinstance(result, Mapping):
                    continue
                if result.get("status") == "SUCCESS":
                    settled = True
                parsed = token_usage_from_mapping(result.get("usage"))
                if parsed.total_tokens is not None:
                    result_usage = parsed
                turns = result.get("num_turns")
                if isinstance(turns, int) and not isinstance(turns, bool):
                    result_num_turns = turns

        # Antigravity's `result.usage` is cumulative across resumed turns, while
        # completed `step_update` rows report per-step deltas for this invocation.
        terminal = sum_token_usages(deltas)
        if terminal.total_tokens is None and result_num_turns in (None, 1):
            terminal = result_usage

        if terminal.total_tokens is not None:
            if settled:
                normalized.append(
                    NormalizedAgentEvent(
                        sequence=len(normalized),
                        kind="terminal_usage",
                        usage=terminal,
                    )
                )
            else:
                terminal = replace(terminal, measurement="partial")
        return tuple(normalized), terminal

    def classify_terminal_failure(self, stdout: str, session_id: str):
        del session_id
        failure: tuple[str | None, str | None] = (None, None)
        for event in _json_events(stdout):
            if event.get("event") != "result":
                continue
            result = event.get("result")
            if not isinstance(result, Mapping):
                continue
            status = result.get("status")
            if status == "SUCCESS":
                failure = (None, None)
            elif isinstance(status, str) and status:
                text = " ".join(
                    str(result.get(key, ""))
                    for key in ("error", "error_message", "message", "response")
                ).lower()
                if any(token in text for token in ("rate limit", "quota", "429", "resource_exhausted")):
                    failure = ("rate_limit", "antigravity_rate_limit")
                else:
                    failure = ("provider_error", "antigravity_" + status.lower())
        return failure

    def validated_exit_status(self, stdout: str, exit_status: int) -> int:
        return exit_status or (1 if self.classify_terminal_failure(stdout, "")[0] else 0)

    def auth_hint(self) -> str:
        return 'run `antigravity models` and `antigravity --output-format stream-json --print="test"` to diagnose'
