"""Spool completed spans and publish MLflow trace artifacts through the EvalHub sidecar."""

from __future__ import annotations

import json
import logging
import os
from base64 import b64encode
from collections.abc import Sequence
from pathlib import PurePosixPath
from threading import Lock
from time import sleep
from typing import Any, BinaryIO
from urllib.parse import quote, unquote, urlsplit

import httpx2
from google.protobuf.duration_pb2 import Duration
from google.protobuf.timestamp_pb2 import Timestamp
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import SpanContext

from evals.agent.redaction import EvalRedactor

logger = logging.getLogger(__name__)

_REGISTER_TRACE = "/api/3.0/mlflow/traces"
_ARTIFACT_ROOT = "/api/2.0/mlflow-artifacts/artifacts"
_SPAN_INPUTS = "mlflow.spanInputs"
_SPAN_OUTPUTS = "mlflow.spanOutputs"
_SPAN_TYPES = {"chat": "CHAT_MODEL", "invoke_agent": "AGENT", "execute_tool": "TOOL"}
_INPUT_ATTRIBUTES = {"chat": "gen_ai.input.messages", "execute_tool": "gen_ai.tool.call.arguments"}
_OUTPUT_ATTRIBUTES = {
    "chat": "gen_ai.output.messages",
    "execute_tool": "gen_ai.tool.call.result",
}


def _encode_id(value: int, size: int) -> str:
    return b64encode(value.to_bytes(size, "big")).decode("ascii")


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _serialize_span(span: ReadableSpan, context: SpanContext, trace_id: str) -> dict[str, Any]:
    """Encode a finished OTel span as MLflow 3.15's Span.to_dict payload."""
    attributes = span.attributes or {}
    encoded = {key: _dump(value) for key, value in attributes.items()}
    operation = str(attributes.get("gen_ai.operation.name", ""))
    span_type = _SPAN_TYPES.get(operation, "CHAIN" if span.parent is None else "UNKNOWN")
    encoded.setdefault("mlflow.spanType", _dump(span_type))
    encoded["mlflow.traceRequestId"] = _dump(trace_id)

    # The runner and GenAI semantic conventions supply JSON strings for structured content.
    # MLflow stores JSON text per attribute and decodes it once when displaying the span.
    for target, source in (
        (_SPAN_INPUTS, _INPUT_ATTRIBUTES.get(operation, "")),
        (_SPAN_OUTPUTS, _OUTPUT_ATTRIBUTES.get(operation, "")),
    ):
        value = attributes.get(target, attributes.get(source))
        if isinstance(value, str):
            try:
                json.loads(value)
            except ValueError:
                encoded[target] = _dump(value)
            else:
                encoded[target] = value
    if operation == "invoke_agent" and "final_result" in encoded:
        encoded.setdefault(_SPAN_OUTPUTS, encoded["final_result"])

    return {
        "trace_id": _encode_id(context.trace_id, 16),
        "span_id": _encode_id(context.span_id, 8),
        "parent_span_id": _encode_id(span.parent.span_id, 8) if span.parent else None,
        "name": span.name,
        "start_time_unix_nano": span.start_time,
        "end_time_unix_nano": span.end_time,
        "events": [
            {
                "name": event.name,
                "time_unix_nano": event.timestamp,
                "attributes": dict(event.attributes or {}),
            }
            for event in span.events
        ],
        "status": {
            "code": f"STATUS_CODE_{span.status.status_code.name}",
            "message": span.status.description or "",
        },
        "attributes": encoded,
        "links": [
            {
                "trace_id": f"tr-{link.context.trace_id:032x}",
                "span_id": f"{link.context.span_id:016x}",
                "attributes": dict(link.attributes) if link.attributes else None,
            }
            for link in span.links
        ],
    }


def _trace_info(
    trace_id: str, experiment_id: str, run_id: str, root: dict[str, Any]
) -> dict[str, Any]:
    start = Timestamp()
    start.FromNanoseconds(root["start_time_unix_nano"])
    duration = Duration()
    duration.FromNanoseconds(root["end_time_unix_nano"] - root["start_time_unix_nano"])
    attrs = root["attributes"]
    tags = {key: str(json.loads(value)) for key, value in attrs.items() if key.startswith("rhoai.")}
    tags["mlflow.traceName"] = root["name"]
    info = {
        "trace_id": trace_id,
        "trace_location": {
            "type": "MLFLOW_EXPERIMENT",
            "mlflow_experiment": {"experiment_id": experiment_id},
        },
        "request_time": start.ToJsonString(),
        "execution_duration": duration.ToJsonString(),
        "state": "ERROR" if root["status"]["code"] == "STATUS_CODE_ERROR" else "OK",
        "trace_metadata": {
            "mlflow.trace.session": json.loads(attrs["session.id"]),
            "mlflow.sourceRun": run_id,
        },
        "tags": tags,
    }
    for field, key in (("request_preview", _SPAN_INPUTS), ("response_preview", _SPAN_OUTPUTS)):
        if preview := attrs.get(key):
            info[field] = preview if len(preview) <= 1000 else preview[:997] + "..."
    return info


def _artifact_path(location: str) -> str:
    uri = urlsplit(location)
    path = PurePosixPath(unquote(uri.path))
    if (
        uri.scheme != "mlflow-artifacts"
        or uri.netloc
        or uri.query
        or uri.fragment
        or path.anchor != "/"
        or len(path.parts) < 2
        or ".." in path.parts
    ):
        raise ValueError("MLflow did not return a tracking-server trace artifact location")
    return f"{_ARTIFACT_ROOT}{quote((path / 'traces.json').as_posix(), safe='/')}"


def _request(client: httpx2.Client, method: str, path: str, **kwargs: Any) -> httpx2.Response:
    for delay in (0.5, 1.0):
        try:
            response = client.request(method, path, **kwargs)
        except httpx2.TransportError:
            pass
        else:
            if response.status_code not in {408, 429} and response.status_code < 500:
                return response.raise_for_status()
        sleep(delay)
    return client.request(method, path, **kwargs).raise_for_status()


class MlflowTraceExporter(SpanExporter):
    def __init__(self, spool: BinaryIO, tracking_uri: str, workspace: str) -> None:
        self._spool = spool
        self._tracking_uri = tracking_uri
        self._headers = {"X-MLFLOW-WORKSPACE": workspace} if workspace else {}
        self._offsets: dict[str, list[int]] = {}
        self._capture_errors: dict[str, str] = {}
        self._lock = Lock()
        self._closed = False

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        result = SpanExportResult.SUCCESS
        with self._lock:
            if self._closed:
                return SpanExportResult.FAILURE
            for span in spans:
                context = span.get_span_context()
                if context is None:
                    continue
                trace_id = f"tr-{context.trace_id:032x}"
                try:
                    line = (_dump(_serialize_span(span, context, trace_id)) + "\n").encode()
                    offset = self._spool.tell()
                    if self._spool.write(line) != len(line):
                        raise OSError("Incomplete span spool write")
                    self._offsets.setdefault(trace_id, []).append(offset)
                except (OSError, TypeError, ValueError) as exc:
                    self._capture_errors[trace_id] = str(exc)
                    result = SpanExportResult.FAILURE
        return result

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True

    def _read_tree(self, offsets: list[int]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        spans = []
        for offset in offsets:
            self._spool.seek(offset)
            spans.append(json.loads(self._spool.readline()))
        roots = [span for span in spans if span["parent_span_id"] is None]
        span_ids = {span["span_id"] for span in spans}
        if len(roots) != 1 or any(
            parent_id not in span_ids
            for span in spans
            if (parent_id := span["parent_span_id"]) is not None
        ):
            raise ValueError("Missing root or parent span")
        # Children usually finish before their parents. Store the root first for trace readers.
        spans.sort(
            key=lambda span: (span["parent_span_id"] is not None, span["start_time_unix_nano"])
        )
        return roots[0], spans

    def publish(self, run_id: str) -> list[dict[str, str]]:
        """After the provider drains, publish each complete trace for the saved run."""
        failures = []
        redactor = EvalRedactor(os.environ.get("MLFLOW_TRACKING_TOKEN"))

        def report(trace_id: str, operation: str, error: str) -> None:
            error = redactor.text(error)
            logger.warning("MLflow trace %s failed during %s: %s", trace_id, operation, error)
            failures.append({"trace_id": trace_id, "operation": operation, "error": error})

        for trace_id, error in self._capture_errors.items():
            report(trace_id, "spool spans", error)
        trace_ids = [trace_id for trace_id in self._offsets if trace_id not in self._capture_errors]
        if not trace_ids:
            return failures

        with httpx2.Client(
            base_url=self._tracking_uri, headers=self._headers, trust_env=False, timeout=30
        ) as client:
            try:
                run = _request(client, "GET", "/api/2.0/mlflow/runs/get", params={"run_id": run_id})
                experiment_id = run.json()["run"]["info"]["experiment_id"]
                if not isinstance(experiment_id, str) or not experiment_id:
                    raise ValueError("MLflow run does not have an experiment ID")
            except (httpx2.HTTPError, KeyError, TypeError, ValueError) as exc:
                for trace_id in trace_ids:
                    report(trace_id, "get evaluation run", str(exc))
                return failures

            for trace_id in trace_ids:
                operation = "read spooled spans"
                try:
                    root, spans = self._read_tree(self._offsets[trace_id])
                    info = _trace_info(trace_id, experiment_id, run_id, root)
                    for span in spans:
                        span["attributes"]["mlflow.experimentId"] = _dump(experiment_id)
                    data = _dump({"spans": spans}).encode()
                    operation = "register trace"
                    response = _request(
                        client, "POST", _REGISTER_TRACE, json={"trace": {"trace_info": info}}
                    )
                    registered = response.json()["trace"]["trace_info"]
                    if registered["trace_id"] != trace_id:
                        raise ValueError("MLflow returned a different trace ID")
                    operation = "upload trace artifact"
                    path = _artifact_path(registered["tags"]["mlflow.artifactLocation"])
                    _request(
                        client,
                        "PUT",
                        path,
                        content=data,
                        headers={"Content-Type": "application/octet-stream"},
                    )
                except (httpx2.HTTPError, KeyError, OSError, TypeError, ValueError) as exc:
                    report(trace_id, operation, str(exc))

        return failures
