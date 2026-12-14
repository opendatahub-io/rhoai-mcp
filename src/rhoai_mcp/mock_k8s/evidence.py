"""Opt-in write evidence from the mock stdio Kubernetes client."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections.abc import Mapping
from contextvars import ContextVar
from pathlib import Path
from threading import Lock
from typing import Any

from rhoai_mcp.config import TransportMode

CAPTURE_PATH_ENV = "RHOAI_EVAL_MOCK_EVIDENCE_PATH"
CAPTURE_ATTEMPT_ENV = "RHOAI_EVAL_MOCK_EVIDENCE_ATTEMPT"
CALL_METADATA_KEY = "rhoai.eval/call-digest"
COMPLETE_METADATA_KEY = "rhoai.eval/capture-complete"
CAPTURE_SCHEMA_VERSION = 1
logger = logging.getLogger(__name__)
_tool_call: ContextVar[tuple[str, str] | None] = ContextVar("mock_evidence_call", default=None)
_lock = Lock()

_SENSITIVE_KEY = re.compile(r"password|secret|token|authorization|api.?key|credential", re.I)
_PRIVATE_STRING = re.compile(r"://|\bBearer\s|\b(?:sk|ghp|gho|ghe|xoxb)[_-][\w-]+", re.I)


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _text(value: Any) -> str | None:
    return digest(value) if isinstance(value, str) else None


def _sanitize(value: Any, key: str = "") -> Any:
    if isinstance(value, dict):
        return {k: _sanitize(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize(v, key) for v in value]
    if isinstance(value, str) and (
        key in {"value", "storageUri", "command", "args"}
        or _SENSITIVE_KEY.search(key)
        or _PRIVATE_STRING.search(value)
    ):
        return "sha256:" + digest(value)
    return value


def _object_snapshot(obj: Mapping[str, Any]) -> dict[str, Any]:
    # Omit status, annotations and labels. Only the declaration and object identity
    # participate in structural validation, and readiness is outside the oracle.
    metadata = obj["metadata"]
    return {
        "apiVersion": obj["apiVersion"],
        "kind": obj["kind"],
        "metadata": {
            "name": _text(metadata["name"]),
            "namespace": _text(metadata["namespace"]),
        },
        "spec": _sanitize(obj["spec"]),
    }


def spec_digest(spec: dict[str, Any]) -> str:
    return digest(json.dumps(_sanitize(spec), sort_keys=True, separators=(",", ":")))


async def correlate_mock_write(ctx: Any, call_next: Any) -> Any:
    """Attach an opaque transcript call digest to mock reads and writes."""
    if ctx.method != "tools/call" or not isinstance(ctx.params, Mapping):
        return await call_next(ctx)
    metadata = ctx.params.get("_meta")
    call_digest = metadata.get(CALL_METADATA_KEY) if isinstance(metadata, Mapping) else None
    name = ctx.params.get("name")
    if (
        not isinstance(name, str)
        or not isinstance(call_digest, str)
        or not re.fullmatch(r"[0-9a-f]{64}", call_digest)
    ):
        return await call_next(ctx)
    token = _tool_call.set((name, call_digest))
    try:
        return await call_next(ctx)
    finally:
        _tool_call.reset(token)


class MockWriteCapture:
    """Serialize ordered events into a runner-owned private file."""

    def __init__(self, path: Path, attempt_id: str) -> None:
        self.path = path
        self.attempt_id = attempt_id
        self.sequence = 0
        self.failed = False

    @classmethod
    def from_env(cls, transport: TransportMode) -> MockWriteCapture | None:
        if transport != TransportMode.STDIO:
            return None
        path = os.getenv(CAPTURE_PATH_ENV)
        attempt_id = os.getenv(CAPTURE_ATTEMPT_ENV)
        return cls(Path(path), attempt_id) if path and attempt_id else None

    def append(self, operation: str, **data: Any) -> None:
        with _lock:
            if self.failed:
                return
            self.sequence += 1
            try:
                with self.path.open("a", encoding="utf-8") as stream:
                    stream.write(
                        json.dumps(
                            {
                                "sequence": self.sequence,
                                "attempt_id": self.attempt_id,
                                "operation": operation,
                                **data,
                            }
                        )
                        + "\n"
                    )
            except (OSError, TypeError, ValueError):
                self.failed = True
                logger.warning("Mock write evidence is unavailable")

    async def middleware(self, ctx: Any, call_next: Any) -> Any:
        metadata = ctx.params.get("_meta") if isinstance(ctx.params, Mapping) else None
        if (
            ctx.method == "tools/list"
            and isinstance(metadata, Mapping)
            and metadata.get(COMPLETE_METADATA_KEY) is True
        ):
            response = await call_next(ctx)
            self.append("complete")
            return response
        return await correlate_mock_write(ctx, call_next)

    def observe(
        self,
        operation: str,
        kind: str,
        name: str,
        namespace: str | None,
        *,
        origin: str | None = None,
        obj: Mapping[str, Any] | None = None,
        template_runtime: Mapping[str, Any] | None = None,
    ) -> None:
        call = _tool_call.get()
        event: dict[str, Any] = {
            "kind": kind,
            "name_digest": _text(name),
            "namespace_digest": _text(namespace),
            "origin": origin,
            "tool": call[0] if call else None,
            "call_digest": call[1] if call else None,
        }
        if obj is not None:
            event["object"] = _object_snapshot(obj)
            event["spec_digest"] = spec_digest(obj["spec"])
            event["metadata_valid"] = (
                _valid_dns_name(name, 253)
                and namespace is not None
                and _valid_dns_name(namespace, 63, single_label=True)
            )
        if template_runtime is not None:
            event["template_spec_digest"] = spec_digest(template_runtime.get("spec", {}))
        self.append(operation, **event)


def _valid_dns_name(value: str, limit: int, *, single_label: bool = False) -> bool:
    pattern = r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?"
    if not single_label:
        pattern += rf"(?:\.{pattern})*"
    return len(value) <= limit and re.fullmatch(pattern, value) is not None
