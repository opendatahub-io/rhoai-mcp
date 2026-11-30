# Run the RHOAI skill evaluations with EvalHub

Add one EvalHub provider, `rhoai-skills`, in this repository. Give it two benchmarks so a reviewer can launch either skill or submit both in one job. The first release runs the existing Pydantic AI agent against a fresh `rhoai-mcp --transport stdio --mock-cluster` subprocess per attempt. Both skills stay available for discovery. The agent calls the submitted model in both modes. Judged mode uses DeepEval to score the recorded conversation. The separate Lightspeed/Compose suite under `evals/scenarios/` is outside this adapter. [Make targets](Makefile#L197-L212) · [Skill evaluation guide](docs/EVALS.md#replayable-skill-evaluations)

| Benchmark ID | Goldens shipped with the suite |
|---|---|
| `navigator` | Model selection with complete and vague requirements |
| `navigator-deploy` | Approved deployment and withheld consent. The latter requires zero writes. |

## 1. Wrap the existing runner

- Add `evals/evalhub/` with a `FrameworkAdapter` and a module entry point. Read `EVALHUB_JOB_SPEC_PATH` (cluster default `/meta/job.json`), create `DefaultCallbacks.from_adapter(adapter)`, and implement `run_benchmark_job(spec, callbacks)`. Emit `INITIALIZING`, `RUNNING_EVALUATION`, then `POST_PROCESSING`. Report final results once after persistence. [EvalHub adapter contract](https://eval-hub.github.io/guides/bring-your-own-framework/) · [Contrib adapter entry point](https://github.com/eval-hub/eval-hub-contrib/blob/8da5cbe96146d2a686f49dbb31c090254e7fab0f/adapters/deepeval/main.py)
- Select `goldens_for(spec.benchmark_id)` in registry order. Honor a positive `spec.num_examples` as a cap. Run one submitted model per job and await `run_attempt()` once per selected golden. Reuse `SkillEvalConfig`, `EvalRecorder`, and the existing judge factory. Apply the Make/pytest DeepEval telemetry and timeout defaults before importing DeepEval. [Goldens](evals/skills/goldens.py) · [Attempt and scoring path](evals/skills/attempt.py) · [Fixture wiring](evals/skills/conftest.py) · [Startup defaults](evals/pytest_defaults.py)
- Translate `spec.model.name` and `spec.model.url` into an `AgentModelSpec`. Expose `agent_api` with the existing `responses` default and explicit `chat` and `messages` choices. Use the SDK’s `resolve_model_credentials()` and preserve the supplied base URL, including any sidecar prefix. [Model spec](evals/agent/models.py) · [EvalHub model auth](https://eval-hub.github.io/guides/model-authentication/)
- Default `judge` to false. For `judge: true`, require a `judge_model` and pass the resolved URL and credential to the existing OpenAI-compatible judge factory. The tenant Secret referenced by `model.auth.secret_ref` supports `api-key`, `judge_api-key` and `judge_url`. Follow EvalHub’s target fallback for shared connections. Keep credentials out of parameters and artifacts. [Judge factory](evals/providers/factory.py) · [Judge routing](https://eval-hub.github.io/guides/judge-and-scorer-models/)

## 2. Define what a result means

| EvalHub metric | Definition per benchmark |
|---|---|
| `checks_pass_rate` | Fraction of attempts satisfying `eligible and routing_ok and report.passed`. Always present. Provider’s default primary metric. |
| `judged_pass_rate` | Judged mode only. Fraction satisfying the harness’s `AttemptOutcome.passed`, which also requires MCP use, task completion and skill fidelity. For each judged benchmark set `primary_score.metric: judged_pass_rate` and `pass_criteria.threshold: 1.0` to require every golden to pass. |

Use all recorded attempts as the denominator, including routing and model failures. Preserve per-golden check statuses, raw judge scores, missing evidence and error details in the JSONL. A checks-only run has no judged pass rate. Fill `JobResults` with job ID, benchmark ID/index, model name, numeric metrics, attempt count and elapsed time. A failed consent check yields a completed evaluation with a lower score. Report invalid configuration, a broken harness or a failed required export as job errors and retain available evidence. [Scoring implementation](evals/skills/attempt.py) · [Deploy assertions](evals/skills/test_navigator_deploy.py) · [EvalHub primary scores](https://eval-hub.github.io/guides/results-and-scoring/)

## 3. Package and launch

- Build a dedicated adapter image from the repo root. Lock a cluster-compatible `eval-hub-sdk[adapter]` alongside the `skill-eval` group. Include the installed MCP server, `evals/` source, and both `SKILL.md` files at their expected paths. Add exceptions for the two skill files to both build ignore files. Exclude prior results and local credentials. The runner invokes `uv run rhoai-mcp`. Use the preinstalled environment for that child without syncing at runtime, and provide writable scratch space for an arbitrary OpenShift UID. Stamp the source revision into the recorder’s provenance because the image lacks `.git`. [Runner](evals/agent/runner.py) · [Dependencies](pyproject.toml) · [Podman rules](.containerignore) · [Docker rules](.dockerignore) · [Recorder](evals/reporting/recorder.py)
- Ship `provider.yaml` with the two benchmark IDs, metrics, parameters, a pinned `runtime.k8s.image` and its module entry point. Supply a `runtime.local.command` pointing to the prepared checkout for local development. Register with `evalhub providers create --file provider.yaml`. Publish checks-only and judged job examples using the returned provider ID. From the examples directory, launch with `evalhub eval run --config skills.yaml --wait`. [Local runtime and registration](https://eval-hub.github.io/guides/local-mode/)

Example `skills.yaml` for a checks-only run on the cluster. Replace the endpoint, model, Secret and provider ID with deployment values.

```yaml
name: rhoai-skills-checks
model:
  url: https://model.example/v1
  name: tool-capable-model
  auth: {secret_ref: skill-model-auth}
benchmarks:
  - {id: navigator, provider_id: <provider-id>}
  - {id: navigator-deploy, provider_id: <provider-id>}
experiment: {name: rhoai-skills}
```

## 4. Connect cluster MLflow

Configure EvalHub’s `mlflow.tracking_uri` for the cluster service, its trusted CA, and the tenant workspace and service-account permissions required there. With `experiment.name` in the submission, EvalHub resolves the experiment. The adapter uses the job sidecar’s `MLFLOW_TRACKING_URI` for authenticated tracking. [EvalHub MLflow configuration](https://eval-hub.github.io/guides/mlflow/)

Give each benchmark execution a fresh writable results root. Pass it to both `run_attempt(results_root=…)` and `EvalRecorder(path=…/skill_history.jsonl)`. Keep the replay layout `<run-id>/<attempt-id>/{artifact.json,messages.json}` and correlate the run with the EvalHub job ID and benchmark index. Call `callbacks.mlflow.save(results, spec, artifacts=…)` with the JSONL and replay files, assign the returned `results.mlflow_run_id`, then call `report_results`. This produces one MLflow run per benchmark. Optional turn traces use the suite’s separate OTLP endpoint, experiment header and `trace` dependency group. [Replay](evals/skills/rescore.py) · [Existing MLflow trace configuration](docs/EVALS.md#optional-mlflow-traces)

## Acceptance and live-cluster follow-up

Start the OpenShift AI 3.5 smoke test with the checks-only `navigator` benchmark in `evalhub-evaluations`, using the existing model Secret by reference. Use that run to verify model routing, replay artifacts and MLflow before adding judged mode. The separate live MCP milestone also starts with Navigator in an isolated namespace. See the [adapter runbook](evals/evalhub/README.md).

1. Run `make test-evals` plus adapter tests with fixture outcomes and fake callbacks. Cover both modes, a wrong skill, a missing judge score, a setup error and a failed MLflow save. Verify the checks-only and judged metrics against the same attempt records used by the Make targets.
2. Submit both benchmarks through local EvalHub, then through cluster EvalHub with mock MCP state. Expect two benchmark results covering four attempts. Exercise the approved and withheld-consent paths. Verify each advertised wire API through the sidecar and the independent judge connection. Check for two linked cluster MLflow runs and checks-only replay of a downloaded attempt with `make eval-rescore ARGS="--results-root <download-dir> --attempt <id>"`.
3. Enable live infrastructure as a separate milestone. Start with the existing `ClusterMode.LIVE` stdio path in an isolated namespace. Establish live fixtures, scoped read/write RBAC and cleanup for approved deployments before running the consent goldens. A separately deployed MCP service will need an authenticated remote transport in the skill runner. [Cluster modes](evals/config.py) · [Transport and mock isolation](evals/agent/runner.py)
