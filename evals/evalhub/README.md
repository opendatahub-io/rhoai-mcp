# RHOAI MCP skills in EvalHub

The `rhoai-skills` provider exposes `navigator` and `navigator-deploy`. Each
benchmark runs its two bundled goldens in registry order, with a new mock MCP
server per attempt. A positive `num_examples` caps the number of goldens.
Both skills are offered to the model for discovery. Checks-only and judged jobs
both call the target model.

`checks_pass_rate` counts attempts that complete the scripted turns, route to
the expected skill and pass the deterministic checks. `judged_pass_rate` also
requires passing MCP use, MCP task completion and skill fidelity scores. Both
rates include model and routing failures in the denominator. The judged example
sets a threshold of 1.0 for each benchmark.

## Build and register

From the repository root, build for the architecture of your cluster nodes and
publish to a repository that the EvalHub job service account can pull from.
For reproducible provenance, build from the source revision you pass to the
build argument.

```sh
image=quay.io/your-org/rhoai-skills:0.1.0
podman build --platform linux/amd64 -f evals/evalhub/Containerfile \
  --build-arg SOURCE_REVISION="$(git rev-parse HEAD)" -t "$image" .
podman push --digestfile /tmp/rhoai-skills-image.digest "$image"
```

For a Quay.io hosted build, use a source archive with the adapter Containerfile named `Dockerfile` at its
root and set the `SOURCE_REVISION` argument default in that staged Dockerfile.
Keep the original repository layout in the archive so the `COPY` paths resolve.
[Quay.io build documentation](https://docs.redhat.com/en/documentation/red_hat_quay/3.13/html/about_quay_io/building-dockerfiles).

Use the pushed image digest in `runtime.k8s.image` in a copy of
`provider.yaml`. Configure the EvalHub CLI with the cluster route,
authentication and tenant, then register the provider. The adapter uses
`eval-hub-sdk[adapter]==1.0.7`; use a CLI release with `providers create`,
such as `eval-hub-sdk[cli]==1.0.7`.

```sh
evalhub providers create --file provider.yaml --format json
```

Set both `provider_id` values in each example to the returned
`resource.id`. Set `model.name`, `model.url` and `model.auth.secret_ref` for
the tenant. For the first OpenShift smoke test, keep only `navigator` in the
checks-only example and use the existing model Secret in
`evalhub-evaluations`.

```sh
cd evals/evalhub/examples
evalhub eval run --config skills.yaml --wait
evalhub eval run --config skills-judged.yaml --wait
```

`agent_api` selects OpenAI Responses (default), OpenAI Chat Completions, or
Anthropic Messages. Use the API base URL expected by the client, typically
`https://host/v1` for OpenAI and `https://host` for Anthropic, and retain any
gateway prefix. A proxied Messages endpoint must accept the bearer token
injected by EvalHub's sidecar. Verify the endpoint and wire API together on the
installed EvalHub release.

For a judged run, set `judge_model` to an OpenAI Chat Completions model. The
judge reuses the target URL and key by default. Put `judge_api-key` in the
model Secret to use a separate key, and add `judge_url` for a separate
endpoint. A Messages target typically needs a separate OpenAI-compatible
judge URL. Keep keys in the Secret or local auth directory. See
[EvalHub model authentication](https://eval-hub.github.io/guides/model-authentication/).

## Local EvalHub

From the checkout, run
`uv sync --locked --group skill-eval --group evalhub`. Install the EvalHub CLI
with its local server extra in a separate environment, for example
`uv tool install 'eval-hub-sdk[cli,server]==1.0.7'`. Start the server with
`evalhub server start` and point the CLI at its local URL. Set
`runtime.local.command` in `provider.yaml` to the absolute checkout path and
register it with this server. If authentication is needed, set `secret_ref` to a
`file:///absolute/path/to/auth-directory` URL. This directory uses the same
key names as the cluster Secret.

For jobs with tracking, configure `mlflow.tracking_uri` on the local server and
set `MLFLOW_TRACKING_URI` in `runtime.local.env`. Remove `experiment` from the
examples for a local smoke test without MLflow.

## MLflow and replay

On OpenShift, configure EvalHub's `mlflow.tracking_uri` and service CA. Grant
the EvalHub service and job accounts access to the tenant workspace. The
adapter uses the sidecar's tracking URI and reports the MLflow run ID after
uploading the evidence. See
[EvalHub MLflow configuration](https://eval-hub.github.io/guides/mlflow/).

The job ID and benchmark index identify each MLflow run. Download
`skill_history.jsonl` and the `<run-id>/<attempt-id>/` directories with their
`artifact.json` and `messages.json` files. Use an attempt ID from the JSONL to
replay the deterministic checks.

```sh
make eval-rescore ARGS="--results-root <download-dir> --attempt <id>"
```

When no export is configured, the adapter logs the results directory in the
benchmark runtime. Local EvalHub retains it under its benchmark job directory.
On OpenShift, use MLflow for evidence that needs to survive pod cleanup.

To export optional turn traces, configure a separate OTLP endpoint with
`RHOAI_EVAL_OTLP_ENDPOINT` and set the experiment header in
`OTEL_EXPORTER_OTLP_TRACES_HEADERS`. The image includes the `trace` group.
For local EvalHub, add `--group trace` to the checkout's sync command. See the
[skill trace setup](../../docs/EVALS.md#optional-mlflow-traces).

Live MCP cluster state is a follow-up for Navigator. Use a separate namespace
with live model-selection fixtures and scoped read access before adapting the
goldens to it. Live deployment runs also need write permissions and cleanup for
their approved changes.
