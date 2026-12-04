"""Check MLflow artifact encoding against the deployed server's serializer."""

import json
from pathlib import Path

import httpx2
import pytest

pytest.importorskip("opentelemetry.sdk.trace")

from evals.evalhub.mlflow_traces import MlflowTraceExporter  # noqa: E402
from opentelemetry.sdk.trace import Event, ReadableSpan  # noqa: E402
from opentelemetry.sdk.trace.export import SpanExportResult  # noqa: E402
from opentelemetry.trace import Link, SpanContext, Status, StatusCode, TraceFlags  # noqa: E402

START = 1796114392133135722
TRACE_ID = 0x00112233445566778899AABBCCDDEEFF


def context(trace_id, span_id):
    return SpanContext(trace_id, span_id, is_remote=False, trace_flags=TraceFlags.SAMPLED)


def example_tree():
    root = ReadableSpan(
        "eval.turn[0] example",
        context=context(TRACE_ID, 0x123),
        attributes={
            "session.id": "attempt-1",
            "rhoai.turn_index": 0,
            "rhoai.skill": "navigator",
            "mlflow.spanInputs": '{"user": "café"}',
            "mlflow.spanOutputs": '{"assistant": "done"}',
        },
        start_time=START,
        end_time=START + 10_000_000,
    )
    child = ReadableSpan(
        "execute_tool read_state",
        context=context(TRACE_ID, 0x234),
        parent=root.get_span_context(),
        attributes={
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.call.arguments": '{"name": "example"}',
            "gen_ai.tool.call.result": "tool failed",
            "test.sequence": ("one", "two"),
        },
        start_time=START + 1_000_000,
        end_time=START + 8_000_000,
        status=Status(StatusCode.ERROR, "tool failed"),
        events=[Event("exception", {"exception.message": "tool failed"}, START + 4_000_000)],
        links=[Link(context(42, 123), {"related": True})],
    )
    return root, child


def test_interleaved_batches_match_server_trace_data(monkeypatch, tmp_path):
    root, child = example_tree()
    other = ReadableSpan(
        "eval.turn[1] example",
        context=context(TRACE_ID + 1, 0x345),
        attributes={"session.id": "attempt-1", "rhoai.turn_index": 1},
        start_time=START + 20_000_000,
        end_time=START + 30_000_000,
    )
    uploads = {}

    def handle(request):
        if request.method == "GET":
            return httpx2.Response(200, json={"run": {"info": {"experiment_id": "2"}}})
        if request.method == "POST":
            info = json.loads(request.content)["trace"]["trace_info"]
            trace_id = info["trace_id"]
            assert info["trace_metadata"] == {
                "mlflow.trace.session": "attempt-1",
                "mlflow.sourceRun": "saved-run",
            }
            info["tags"]["mlflow.artifactLocation"] = f"mlflow-artifacts:/space/2/traces/{trace_id}"
            return httpx2.Response(200, json={"trace": {"trace_info": info}})
        assert request.method == "PUT"
        uploads[request.url.path.split("/")[-2]] = json.loads(request.content)
        return httpx2.Response(200)

    client = httpx2.Client
    monkeypatch.setattr(
        httpx2, "Client", lambda **kwargs: client(transport=httpx2.MockTransport(handle), **kwargs)
    )
    with (tmp_path / "span-spool").open("w+b") as spool:
        exporter = MlflowTraceExporter(spool, "http://localhost:8080", "space")
        assert exporter.export((child, other)) is SpanExportResult.SUCCESS
        assert exporter.export((root,)) is SpanExportResult.SUCCESS
        exporter.shutdown()
        assert exporter.publish("saved-run") == []

    # Generated with TraceData([Span(...) ...]).to_dict() from EA2 MLflow 9883016.
    expected = Path(__file__).with_name("fixtures") / "mlflow-3.15.2-trace-data.json"
    assert uploads[f"tr-{TRACE_ID:032x}"] == json.loads(expected.read_text())
    assert len(uploads[f"tr-{TRACE_ID + 1:032x}"]["spans"]) == 1
