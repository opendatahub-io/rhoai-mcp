"""Redact eval payloads before they become artifacts or telemetry."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from contextlib import suppress
from typing import Any

_BEARER = re.compile(r"(?i)(\bbearer[ \t]+)([A-Za-z0-9._~+/=:-]+)")
_WORKFLOW_TOKEN = re.compile(r"\beyJ[A-Za-z0-9_-]+={0,2}\.[0-9a-f]{64}\b")
_CREDENTIAL_FIELD = re.compile(
    r"^(?:authorization|api[-_]?key|access[-_]?token|workflow[-_]?token|password|client[-_]?secret)$",
    re.I,
)
_REDACTED = re.compile(r"\[redacted:[a-f0-9]{12}\]")


class EvalRedactor:
    """Give identical sensitive values the same label within an eval attempt."""

    def __init__(self, *credentials: str | None) -> None:
        self.values = {value for value in credentials if value and value != "local"}

    @staticmethod
    def _label(value: str) -> str:
        if _REDACTED.fullmatch(value):
            return value
        return f"[redacted:{hashlib.sha256(value.encode()).hexdigest()[:12]}]"

    def _remember(self, value: Any) -> None:
        if isinstance(value, str) and value and not _REDACTED.fullmatch(value):
            self.values.add(value)
        elif isinstance(value, dict):
            for child in value.values():
                self._remember(child)
        elif isinstance(value, list):
            for child in value:
                self._remember(child)

    def collect(self, payload: Any) -> None:
        """Learn structured credentials before sanitizing any related text."""
        if isinstance(payload, dict):
            if payload.get("kind") == "Secret":
                data = payload.get("data")
                self._remember(data)
                if isinstance(data, dict):
                    for encoded in data.values():
                        if not isinstance(encoded, str):
                            continue
                        with suppress(ValueError):
                            self._remember(base64.b64decode(encoded, validate=True).decode())
                self._remember(payload.get("stringData"))
            for key, value in payload.items():
                if isinstance(key, str) and _CREDENTIAL_FIELD.fullmatch(key):
                    if key.casefold() == "authorization" and isinstance(value, str):
                        match = _BEARER.fullmatch(value)
                        self._remember(match[2] if match else value)
                    else:
                        self._remember(value)
                self.collect(value)
        elif isinstance(payload, list | tuple):
            for value in payload:
                self.collect(value)
        elif isinstance(payload, str):
            for match in _BEARER.finditer(payload):
                self._remember(match[2])
            if (parsed := _embedded_json(payload)) is not None:
                self.collect(parsed)

    def text(self, value: str) -> str:
        if (parsed := _embedded_json(value)) is not None:
            self.collect(parsed)
            cleaned = self.sanitize(parsed)
            return value if cleaned == parsed else json.dumps(cleaned, ensure_ascii=False)
        # Provider errors often prefix a structured response with an error type.
        start = value.find("{")
        if start >= 0:
            try:
                payload, end = json.JSONDecoder().raw_decode(value, start)
            except ValueError:
                pass
            else:
                value = value[:start] + self.text(value[start:end]) + value[end:]
        return self._redact_text(value)

    def _redact_text(self, value: str) -> str:
        value = _BEARER.sub(lambda m: m[1] + self._label(m[2]), value)
        value = _WORKFLOW_TOKEN.sub(lambda m: self._label(m[0]), value)
        if self.values:
            secrets = "|".join(
                re.escape(secret) if len(secret) >= 8 else rf"(?<!\w){re.escape(secret)}(?!\w)"
                for secret in sorted(self.values, key=len, reverse=True)
            )
            # Preserve labels when cleaning an already-redacted replay.
            value = re.sub(rf"{_REDACTED.pattern}|{secrets}", lambda m: self._label(m[0]), value)
        return value

    def sanitize(self, payload: Any) -> Any:
        if isinstance(payload, dict):
            return {
                self._redact_text(key) if isinstance(key, str) else key: self.sanitize(value)
                for key, value in payload.items()
            }
        if isinstance(payload, list):
            return [self.sanitize(value) for value in payload]
        if isinstance(payload, tuple):
            return tuple(map(self.sanitize, payload))
        if isinstance(payload, str):
            return self.text(payload)
        return payload


def _embedded_json(value: str) -> dict[str, Any] | list[Any] | None:
    if not value.lstrip().startswith(("{", "[")):
        return None
    try:
        return json.loads(value)
    except ValueError:
        return None
