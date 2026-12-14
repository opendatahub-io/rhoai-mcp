"""Optional OpenTelemetry tracing for live skill evaluations."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from evals.agent.redaction import EvalRedactor

if TYPE_CHECKING:
    from opentelemetry.sdk.trace.export import SpanExporter

logger = logging.getLogger(__name__)
_attempt_id: ContextVar[str] = ContextVar("eval_attempt_id", default="")


def otlp_endpoint() -> str:
    return os.environ.get("RHOAI_EVAL_OTLP_ENDPOINT", "").strip()


def setup_tracing(*, exporter: SpanExporter | None = None) -> TracingSession:
    """Use a private provider; failure to configure tracing must not stop evals."""
    endpoint = otlp_endpoint()
    if not endpoint and exporter is None:
        return TracingSession()
    try:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import Event, ReadableSpan, SpanProcessor, TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
        from opentelemetry.trace import Status

        processor: SpanProcessor
        if endpoint:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            processor = BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint, timeout=5))
        else:
            # The injected exporter writes to disk. Synchronous delivery avoids queue drops.
            assert exporter is not None
            processor = SimpleSpanProcessor(exporter)

        class SessionProcessor(SpanProcessor):
            def on_start(self, span: Any, parent_context: Any = None) -> None:  # noqa: ARG002
                if attempt_id := _attempt_id.get():
                    span.set_attribute("session.id", attempt_id)

            def on_end(self, span: ReadableSpan) -> None:
                attributes = dict(span.attributes or {})
                redactor = EvalRedactor()
                redactor.collect(attributes)
                events = []
                for event in span.events:
                    details = dict(event.attributes or {})
                    details.pop("exception.message", None)
                    details.pop("exception.stacktrace", None)
                    events.append(Event(event.name, redactor.sanitize(details), event.timestamp))
                status = span.status
                if not span.name.startswith("eval."):
                    status = Status(status.status_code)
                processor.on_end(
                    ReadableSpan(
                        name=span.name,
                        context=span.context,
                        parent=span.parent,
                        resource=span.resource,
                        attributes=redactor.sanitize(attributes),
                        events=events,
                        links=span.links,
                        kind=span.kind,
                        status=status,
                        start_time=span.start_time,
                        end_time=span.end_time,
                        instrumentation_scope=span.instrumentation_scope,
                    )
                )

            def shutdown(self) -> None:
                processor.shutdown()

            def force_flush(self, timeout_millis: int = 30000) -> bool:
                return processor.force_flush(timeout_millis)

        provider = TracerProvider(resource=Resource.create({"service.name": "rhoai-skill-evals"}))
        provider.add_span_processor(SessionProcessor())
        return TracingSession(provider)
    except Exception as exc:  # noqa: BLE001 - tracing is optional
        logger.warning("Could not configure tracing (install the trace group): %s", exc)
        return TracingSession()


@dataclass
class TracingSession:
    provider: Any = None

    def instrumentation(self) -> list[Any]:
        if self.provider is None:
            return []
        from pydantic_ai import InstrumentationSettings
        from pydantic_ai.capabilities import Instrumentation

        return [
            Instrumentation(
                settings=InstrumentationSettings(
                    tracer_provider=self.provider, include_content=False, version=5
                )
            )
        ]

    def shutdown(self) -> None:
        if self.provider is None:
            return
        try:
            # OpenTelemetry's batch processor exports queued spans during shutdown.
            self.provider.shutdown()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Tracing shutdown failed: %s", exc)

    @contextmanager
    def span(self, *, attempt_id: str, name: str, attributes: dict[str, Any]) -> Iterator[Any]:
        if self.provider is None:
            yield None
            return
        from opentelemetry.context import Context

        token = _attempt_id.set(attempt_id)
        try:
            with self.provider.get_tracer("rhoai-skill-evals").start_as_current_span(
                name,
                context=Context(),
                record_exception=False,
                set_status_on_exception=False,
            ) as span:
                # Set explicitly as well, so injected providers used by callers work.
                span.set_attribute("session.id", attempt_id)
                for key, value in attributes.items():
                    span.set_attribute(key, value)
                yield span
        finally:
            _attempt_id.reset(token)


def content(value: str, role: str) -> str:
    return json.dumps({role: value}, ensure_ascii=False)


def mark_error(span: Any, error: str) -> None:
    if span is not None:
        from opentelemetry.trace import Status, StatusCode

        span.set_status(Status(StatusCode.ERROR, error))
