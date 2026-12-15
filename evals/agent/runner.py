"""Drive a scripted multi-turn conversation against the stdio rhoai-mcp server.

One agent, both skills in the catalog, the full default MCP tool surface, and a
fixed script of user replies. In discovery mode, the agent must discover which
skill applies, load it, and follow it.

Lifecycle rules this module exists to enforce:

- **One server per attempt.** A stdio server restarted mid-conversation loses
  mock-cluster state, and state from a previous scenario must never leak into
  the next one.
- **One agent context across all turns.** Without an explicit ``async with``,
  toolsets open and close per run, which restarts the server.
- **History threaded, not concatenated.** Each turn passes the previous run's
  cumulative ``all_messages()``; concatenating successive snapshots duplicates
  earlier turns.
- **Partial history is preserved on failure.** A timeout, usage-limit breach or
  failed checkpoint still produces a saved artifact.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from evals.agent.redaction import EvalRedactor
from evals.agent.tracing import TracingSession, content, mark_error
from evals.agent.transcript import (
    AgentTranscript,
    AttemptArtifact,
    from_pydantic_ai,
    normalize_tool_name,
)
from rhoai_mcp.mock_k8s.evidence import (
    CALL_METADATA_KEY,
    CAPTURE_ATTEMPT_ENV,
    CAPTURE_PATH_ENV,
    COMPLETE_METADATA_KEY,
    digest,
)

if TYPE_CHECKING:
    from mcp.types import Tool
    from pydantic_ai.messages import ModelMessage

    from evals.agent.models import AgentModelSpec

#: Repository root, so the workspace and the server subprocess do not depend on
#: the caller's current directory.
REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_SKILLS_DIR = ".claude/skills"

#: Guardrails against a model looping on tool calls and burning budget.
DEFAULT_REQUEST_LIMIT = 30
DEFAULT_TOOL_CALLS_LIMIT = 40
DEFAULT_TURN_TIMEOUT_S = 300.0


# --------------------------------------------------------------------------- #
# Outcomes
# --------------------------------------------------------------------------- #

#: Kept distinct from pass/fail. An attempt that merely fails its
#: checks is still ``evaluated``; only infrastructure and model breakdowns are not.
OUTCOME_EVALUATED = "evaluated"
OUTCOME_HARNESS_ERROR = "harness_error"
OUTCOME_MODEL_FAILURE = "model_failure"
OUTCOME_ROUTING_FAILURE = "routing_failure"


@dataclass
class ConversationResult:
    """The outcome of one scripted conversation, successful or not."""

    attempt_id: str
    run_id: str
    spec_id: str
    messages: list[ModelMessage] = field(default_factory=list)
    tool_schemas: list[Tool] = field(default_factory=list)
    outcome: str = OUTCOME_EVALUATED
    error: str | None = None
    error_stage: str | None = None
    turns_completed: int = 0
    elapsed_s: float = 0.0
    trace_session_id: str = ""
    final_output: str = ""
    task: str = ""
    deployment_evidence: dict[str, Any] | None = None

    def transcript(self) -> AgentTranscript:
        """Adapt the captured history to the shared contract."""
        return from_pydantic_ai(self.messages, task=self.task, final_output=self.final_output)

    def artifact(self, metadata: dict[str, Any] | None = None) -> AttemptArtifact:
        """Build the attempt artifact, including for a partial failed run."""
        meta: dict[str, Any] = {
            "spec_id": self.spec_id,
            "outcome": self.outcome,
            "error": self.error,
            "error_stage": self.error_stage,
            "turns_completed": self.turns_completed,
            "elapsed_s": round(self.elapsed_s, 2),
            "trace_session_id": self.trace_session_id,
        }
        meta.update(metadata or {})
        return AttemptArtifact.from_messages(
            self.messages,
            attempt_id=self.attempt_id,
            run_id=self.run_id,
            task=self.task,
            final_output=self.final_output,
            tool_schemas=self.tool_schemas,
            metadata=meta,
        )


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #

#: A checkpoint inspects the transcript so far and returns an error string if the
#: expected state was not reached, or ``None`` to allow the script to continue.
#:
#: It receives an :class:`~evals.agent.transcript.AgentTranscript` — our own
#: view — rather than a DeepEval ``ConversationalTestCase``, because it runs
#: **mid-conversation**, before the run is finished and before any test case is
#: built. A DeepEval case cannot serve here: it rejects an empty turn list, and
#: it drops the call IDs and harness (``load_capability``) calls a checkpoint
#: needs in order to assert which skill was loaded and which tools have run.
#:
#: Checkpoints are rebuilt from the cumulative history on every turn, so they
#: are read-only and must stay cheap: no I/O, no judge calls.
Checkpoint = Callable[[AgentTranscript], str | None]


@dataclass
class ScriptedTurn:
    """One scripted user message, optionally gated on a checkpoint.

    The checkpoint runs *before* the reply is sent. If it fails, the script stops
    and the partial transcript is saved: sending a generic affirmative into an
    unexpected state could approve an action the scenario never intended.
    """

    prompt: str
    checkpoint: Checkpoint | None = None
    name: str = ""


def build_agent(
    spec: AgentModelSpec,
    *,
    skills_dir: str = DEFAULT_SKILLS_DIR,
    mock_cluster: bool = True,
    mock_evidence: tuple[Path, str] | None = None,
) -> tuple[Any, Any]:
    """Construct the agent and return it with its MCP toolset.

    The toolset is returned separately so tool schemas can be read from the very
    same server session the conversation runs against.
    """
    from pydantic_ai import Agent
    from pydantic_ai.capabilities import LocalWorkspace
    from pydantic_ai.mcp import MCPToolset, StdioTransport
    from pydantic_ai_harness import Skills

    args = ["run", "rhoai-mcp", "--transport", "stdio"]
    if os.environ.get("UV_NO_SYNC") == "1":
        args[1:1] = ["--no-sync", "--no-cache"]
    if mock_cluster:
        args.append("--mock-cluster")

    # The embedded planner probes Kubernetes independently of our mock client.
    env = (
        {"PLANNER_DETECT_CLUSTER_GPUS": "false"}
        if mock_cluster
        else {**os.environ, "RHOAI_MCP_MOCK_CLUSTER": "false"}
    )
    kwargs: dict[str, Any] = {}
    if mock_cluster and mock_evidence is not None:
        capture_path, attempt_id = mock_evidence
        env.update({CAPTURE_PATH_ENV: str(capture_path), CAPTURE_ATTEMPT_ENV: attempt_id})
        kwargs["process_tool_call"] = _correlate_tool_call
    toolset = MCPToolset(
        StdioTransport(command="uv", args=args, env=env, cwd=str(REPO_ROOT)), **kwargs
    )
    agent = Agent(
        model=spec.build(),
        instructions=(
            "When a user's request matches an available skill's description, load that skill "
            "with `load_capability` before responding or calling domain tools. Follow the "
            "loaded skill's workflow, including its confirmation gates."
        ),
        capabilities=[
            LocalWorkspace(str(REPO_ROOT)),
            # Both skills stay in the catalog: the point is to test discovery
            # from a natural-language request, not to hand over the right one.
            Skills(str(REPO_ROOT / skills_dir)),
        ],
        toolsets=[toolset],
    )
    return agent, toolset


async def _correlate_tool_call(ctx: Any, call_tool: Any, name: str, args: dict[str, Any]) -> Any:
    metadata = {CALL_METADATA_KEY: digest(ctx.tool_call_id)} if ctx.tool_call_id else None
    return await call_tool(name, args, metadata=metadata)


async def run_conversation(
    spec: AgentModelSpec,
    script: Sequence[ScriptedTurn | str],
    *,
    run_id: str,
    attempt_id: str | None = None,
    skills_dir: str = DEFAULT_SKILLS_DIR,
    mock_cluster: bool = True,
    request_limit: int = DEFAULT_REQUEST_LIMIT,
    tool_calls_limit: int = DEFAULT_TOOL_CALLS_LIMIT,
    turn_timeout_s: float = DEFAULT_TURN_TIMEOUT_S,
    on_turn: Callable[[int, AgentTranscript], Awaitable[None]] | None = None,
    tracing: TracingSession | None = None,
    golden_id: str = "",
    skill: str = "",
    capture_deployment_evidence: bool = False,
    required_tools: set[str] | None = None,
    redactor: EvalRedactor | None = None,
) -> ConversationResult:
    """Run a scripted conversation and capture everything needed to score it.

    Args:
        spec: Which model to drive.
        script: User messages, optionally wrapped in :class:`ScriptedTurn` to
            attach a checkpoint that must hold before the reply is sent.
        run_id: Identifier for the sweep this attempt belongs to.
        attempt_id: Identifier for this attempt; generated when omitted.
        skills_dir: Skill library, relative to the repository root.
        mock_cluster: Run the server against the fixed mock cluster state.
        request_limit: Maximum model requests per turn.
        tool_calls_limit: Maximum tool calls per turn.
        turn_timeout_s: Per-turn wall-clock budget.
        on_turn: Optional hook invoked after each completed turn.
        capture_deployment_evidence: Capture independent writes in mock stdio.
        required_tools: Required tool names to check before running the script.

    Returns:
        A :class:`ConversationResult`. Never raises for model or checkpoint
        problems: those are recorded as outcomes so the attempt is still saved.
    """
    import asyncio

    from pydantic_ai import capture_run_messages
    from pydantic_ai.exceptions import UsageLimitExceeded
    from pydantic_ai.messages import ModelMessagesTypeAdapter
    from pydantic_ai.usage import UsageLimits

    turns = [ScriptedTurn(prompt=t) if isinstance(t, str) else t for t in script]
    result = ConversationResult(
        attempt_id=attempt_id or uuid.uuid4().hex[:12],
        run_id=run_id,
        spec_id=spec.id,
        task=turns[0].prompt if turns else "",
    )
    tracing = tracing or TracingSession()
    redactor = redactor or EvalRedactor(spec.resolved_api_key or os.environ.get(spec.api_key_env))
    trace_attrs = {
        "rhoai.run_id": run_id,
        "rhoai.attempt_id": result.attempt_id,
        "rhoai.golden_id": golden_id,
        "rhoai.skill": skill,
        "rhoai.agent_model": spec.id,
        "rhoai.model_name": spec.model_name,
    }
    # MLflow promotes these root-span attributes to searchable trace tags.
    trace_attrs.update({f"mlflow.traceTag.{key}": value for key, value in trace_attrs.items()})
    limits = UsageLimits(request_limit=request_limit, tool_calls_limit=tool_calls_limit)
    started = time.monotonic()
    evidence_dir: TemporaryDirectory[str] | None = None
    evidence_path: Path | None = None
    evidence_finished = False

    try:
        evidence_options: dict[str, Any] = {}
        if capture_deployment_evidence and mock_cluster:
            evidence_dir = TemporaryDirectory(prefix="rhoai-eval-evidence-")
            evidence_path = Path(evidence_dir.name) / "events.jsonl"
            evidence_options["mock_evidence"] = (evidence_path, result.attempt_id)
        agent, toolset = build_agent(
            spec,
            skills_dir=skills_dir,
            mock_cluster=mock_cluster,
            **evidence_options,
        )
    except Exception as exc:  # noqa: BLE001 - setup failure is a harness error
        if evidence_dir is not None:
            evidence_dir.cleanup()
        result.outcome = OUTCOME_HARNESS_ERROR
        result.error_stage = "agent_build"
        result.error = f"{type(exc).__name__}: {exc}"
        result.elapsed_s = time.monotonic() - started
        with tracing.span(
            attempt_id=result.attempt_id, name="eval.setup", attributes=trace_attrs
        ) as span:
            mark_error(span, redactor.text(result.error))
        result.trace_session_id = result.attempt_id if tracing.provider is not None else ""
        return result

    history: list[ModelMessage] = []
    try:
        # One context for the whole conversation: the stdio server stays up and
        # keeps its mock-cluster state across every turn.
        async with agent:
            try:
                result.tool_schemas = list(await toolset.list_tools())
            except Exception as exc:  # noqa: BLE001
                result.outcome = OUTCOME_HARNESS_ERROR
                result.error_stage = "tool_schema_fetch"
                result.error = f"{type(exc).__name__}: {exc}"
                return result
            missing_tools = (required_tools or set()) - {
                normalize_tool_name(tool.name) for tool in result.tool_schemas
            }
            if missing_tools:
                result.outcome = OUTCOME_HARNESS_ERROR
                result.error_stage = "required_tools"
                result.error = f"Required tools unavailable: {', '.join(sorted(missing_tools))}"
                return result

            for index, turn in enumerate(turns):
                # Checkpoints gate the *reply*, so the first prompt is ungated.
                if turn.checkpoint is not None and index > 0:
                    failure = turn.checkpoint(
                        from_pydantic_ai(
                            history, task=result.task, final_output=result.final_output
                        )
                    )
                    if failure is not None:
                        result.outcome = OUTCOME_EVALUATED
                        result.error_stage = f"checkpoint:{turn.name or index}"
                        result.error = failure
                        break

                # capture_run_messages keeps the partial history of a run that
                # raises, so a timeout still yields a saveable transcript.
                with (
                    tracing.span(
                        attempt_id=result.attempt_id,
                        name=f"eval.turn[{index}] {turn.name or golden_id}",
                        attributes={
                            **trace_attrs,
                            "rhoai.turn_index": index,
                            "mlflow.spanInputs": content(redactor.text(turn.prompt), "user"),
                        },
                    ) as span,
                    capture_run_messages() as captured,
                ):
                    try:
                        async with asyncio.timeout(turn_timeout_s):
                            run = await agent.run(
                                turn.prompt,
                                message_history=history or None,
                                usage_limits=limits,
                                capabilities=tracing.instrumentation() or None,
                            )
                    except TimeoutError:
                        history = _extend(history, captured)
                        result.outcome = OUTCOME_MODEL_FAILURE
                        result.error_stage = f"turn_timeout:{index}"
                        result.error = f"turn {index} exceeded {turn_timeout_s}s"
                        mark_error(span, result.error)
                        break
                    except UsageLimitExceeded as exc:
                        history = _extend(history, captured)
                        result.outcome = OUTCOME_MODEL_FAILURE
                        result.error_stage = f"usage_limit:{index}"
                        result.error = str(exc)
                        if span is not None:
                            redactor.collect(
                                ModelMessagesTypeAdapter.dump_python(history, mode="json")
                            )
                            mark_error(span, redactor.text(result.error))
                        break
                    except Exception as exc:  # noqa: BLE001
                        history = _extend(history, captured)
                        result.outcome = OUTCOME_MODEL_FAILURE
                        result.error_stage = f"model_error:{index}"
                        result.error = f"{type(exc).__name__}: {exc}"
                        if span is not None:
                            redactor.collect(
                                ModelMessagesTypeAdapter.dump_python(history, mode="json")
                            )
                            mark_error(span, redactor.text(result.error))
                        break

                    # Cumulative history; never concatenate successive snapshots.
                    history = list(run.all_messages())
                    result.final_output = str(run.output or "")
                    result.turns_completed = index + 1
                    if span is not None:
                        redactor.collect(ModelMessagesTypeAdapter.dump_python(history, mode="json"))
                        span.set_attribute(
                            "mlflow.spanOutputs",
                            content(redactor.text(result.final_output), "assistant"),
                        )

                if on_turn is not None:
                    await on_turn(index, from_pydantic_ai(history, task=result.task))

            if evidence_path is not None:
                try:
                    from mcp.types import PaginatedRequestParams

                    # Bypass the toolset cache to get a terminal marker from the
                    # child while the same session is still available.
                    async with asyncio.timeout(10):
                        await toolset.client.session.list_tools(
                            params=PaginatedRequestParams(_meta={COMPLETE_METADATA_KEY: True})
                        )
                    evidence_finished = True
                except Exception:  # noqa: BLE001 - a missing marker is unavailable evidence
                    pass

    except Exception as exc:  # noqa: BLE001 - connection/teardown failure
        result.outcome = OUTCOME_HARNESS_ERROR
        result.error_stage = result.error_stage or "mcp_session"
        result.error = f"{type(exc).__name__}: {exc}"
    finally:
        if evidence_dir is not None and evidence_path is not None:
            try:
                events = [
                    json.loads(line)
                    for line in evidence_path.read_text(encoding="utf-8").splitlines()
                ]
                if events:
                    from evals.agent.deployment_evidence import schema_provenance

                    result.deployment_evidence = {
                        "complete": evidence_finished and events[-1]["operation"] == "complete",
                        "events": events,
                        "schemas": schema_provenance(),
                    }
            except (OSError, ValueError, KeyError, TypeError):
                pass
            finally:
                evidence_dir.cleanup()
        result.messages = history
        result.elapsed_s = time.monotonic() - started
        if result.turns_completed == 0 and result.outcome == OUTCOME_HARNESS_ERROR:
            with tracing.span(
                attempt_id=result.attempt_id, name="eval.setup", attributes=trace_attrs
            ) as span:
                mark_error(span, redactor.text(result.error or "setup failed"))
        if tracing.provider is not None and (result.turns_completed or result.error_stage):
            result.trace_session_id = result.attempt_id

    return result


def _extend(history: list[ModelMessage], captured: Sequence[ModelMessage]) -> list[ModelMessage]:
    """Merge a failed run's captured messages into the cumulative history.

    ``capture_run_messages`` yields the messages of the current run only, and it
    includes the history that was passed in, so prefer it wholesale when it is
    the longer of the two.
    """
    captured_list = list(captured)
    return captured_list if len(captured_list) >= len(history) else history
