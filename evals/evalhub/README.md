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

## OpenShift AI demo

This walkthrough starts with a fresh OpenShift AI 3.6 EA2 installation. It
deploys EvalHub in `evalhub`, runs the Navigator benchmark in
`evalhub-evaluations`, and stores the run artifacts in MLflow. Run the commands
from the repository root.

### 1. Check the cluster prerequisites

Make sure the `DataScienceCluster` is ready with TrustyAI and the MLflow
operator set to `Managed`. Use a cluster admin account for installation.
The demo needs a storage class that supports ReadWriteOnce claims and
outbound access to EnMaaS and the image registries. If the cluster has no
default storage class, set `spec.storage.storageClassName` in `mlflow.yaml`
and `spec.storageClassName` on the PVC in `cluster/postgresql.yaml`.

### 2. Start MLflow and EvalHub

If the cluster has no MLflow instance, create it from
[`config/mlflow.yaml`](config/mlflow.yaml). This cluster-scoped resource
uses a 10 GiB PVC for its SQLite database and serves files from the same
volume through the MLflow API. If there is already an MLflow instance, use
its artifact-serving endpoint and set `MLFLOW_TRACKING_URI` in
[`config/cluster/evalhub.yaml`](config/cluster/evalhub.yaml) to its in-cluster
tracking URL.

```sh
# Run the create command only when there is no MLflow instance.
oc create -f evals/evalhub/config/mlflow.yaml
oc wait mlflow/mlflow --for=condition=Available --timeout=300s
```

Create the namespaces, then generate the PostgreSQL credentials once. Keep
the existing `evalhub-db` Secret when reapplying the manifests.

```sh
oc apply -f evals/evalhub/config/cluster/namespaces.yaml

(
  pg_password=$(openssl rand -hex 32) || exit 1
  printf '%s\n' \
    'POSTGRESQL_DATABASE=evalhub' \
    'POSTGRESQL_USER=evalhub' \
    "POSTGRESQL_PASSWORD=${pg_password}" \
    "db-url=postgresql://evalhub:${pg_password}@postgresql.evalhub.svc:5432/evalhub?sslmode=disable" |
    oc -n evalhub create secret generic evalhub-db --from-env-file=/dev/stdin
)

oc apply -k evals/evalhub/config/cluster
oc -n evalhub rollout status deployment/postgresql --timeout=300s
oc -n evalhub wait evalhub/evalhub --for=condition=Ready --timeout=300s
```

The [cluster manifests](config/cluster) deploy PostgreSQL with a 5 GiB PVC
for EvalHub's provider registrations and job records. PostgreSQL uses
password authentication over an internal service with TLS disabled. A
NetworkPolicy limits database ingress to the EvalHub pods. TrustyAI creates
the EvalHub route, tenant permissions, and MLflow service CA bundle.

### 3. Build and register the adapter

Build from the revision you plan to evaluate and publish the image to a
registry the EvalHub job pods can pull from. Match the platform to your
cluster nodes.

```sh
image=quay.io/your-org/rhoai-skills:0.1.0
podman build --platform linux/amd64 -f evals/evalhub/Containerfile \
  --build-arg SOURCE_REVISION="$(git rev-parse HEAD)" -t "$image" .
podman push --digestfile /tmp/rhoai-skills-image.digest "$image"
```

For a hosted Quay build, point a GitHub push trigger at
`/evals/evalhub/Containerfile` with build context `/`. On this trigger,
`^heads/<branch>$` matches pushes to the named branch. If the hosted build
doesn't set `SOURCE_REVISION`, set `RHOAI_EVAL_SOURCE_REVISION` under
`runtime.k8s.env` in the provider copy to the commit SHA Quay built.
[Quay build triggers](https://docs.redhat.com/en/documentation/red_hat_quay/3.13/html/builders_and_image_automation/build-trigger-overview).

Install the EvalHub CLI and copy the provider and job definitions to a
working directory. Set `runtime.k8s.image` in the copy of
[`provider.yaml`](provider.yaml) to the published `repository@sha256:…`
reference.

```sh
uv tool install 'eval-hub-sdk[cli]==1.0.7'

demo_dir=$(mktemp -d)
cp evals/evalhub/provider.yaml evals/evalhub/config/navigator-enmaas.yaml "$demo_dir/"
```

Register the edited provider in the demo tenant. Use the same shell for the
remaining EvalHub CLI commands.

```sh
export EVALHUB_BASE_URL="https://$(oc -n evalhub get route evalhub -o jsonpath='{.spec.host}')"
export EVALHUB_TOKEN="$(oc whoami -t)"
evalhub --profile rhoai-demo config set tenant evalhub-evaluations
evalhub --profile rhoai-demo providers create --file "$demo_dir/provider.yaml" --format json
```

### 4. Run Navigator against EnMaaS

Set `enmaas_key_file` to a protected file containing the exact API key bytes
without a trailing newline. Create the model Secret in the demo tenant.

```sh
oc -n evalhub-evaluations create secret generic enmaas-key \
  --from-file=api-key="$enmaas_key_file"
```

In the copy of [`navigator-enmaas.yaml`](config/navigator-enmaas.yaml), replace
`REPLACE_WITH_PROVIDER_ID` with the provider's returned `resource.id`. The demo
calls GLM via OpenAI Responses and runs both Navigator goldens with
deterministic checks. To also run the judge, set `judge: true` and add an
OpenAI-compatible `judge_model` under `parameters`. Set the benchmark's
`primary_score.metric` to `judged_pass_rate` to report that score as primary.

```sh
evalhub --profile rhoai-demo eval run --config "$demo_dir/navigator-enmaas.yaml" \
  --wait --timeout 3600 --format json
```

The output includes the job ID at `resource.id` and the MLflow run ID at
`results.benchmarks[].mlflow_run_id`. In the `evalhub-evaluations` MLflow
workspace, open the `rhoai-skills` experiment to find the run and download its
replay files.

## Run both skill benchmarks

Copy [the checks-only job](examples/skills.yaml) or
[the judged job](examples/skills-judged.yaml). Set both `provider_id` values
to the registered provider ID and fill in `model.name`, `model.url`, and
`model.auth.secret_ref`. For the judged job, set `judge_model` for both
benchmarks. Submit the edited file with `evalhub eval run --config <file> --wait`
using your EvalHub profile. Clear the shell token with `unset EVALHUB_TOKEN`
after the last CLI command.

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

### Agent turn and model proxy timeouts

Both EvalHub skill benchmarks allow 600 seconds per agent turn by default.
A turn can include multiple model requests and tool calls. Set
`benchmarks[].parameters.turn_timeout_s` to a positive integer to override
that budget. A `turn_timeout:<index>` outcome means the runner exhausted
the budget for that turn. Allow enough time in the overall EvalHub job for
all turns, both goldens, judging, and artifact export.

EvalHub 1.0.2 introduced a separate five-minute sidecar deadline per model
HTTP request. When a model request fails with HTTP 502, look for
`Client.Timeout exceeded while awaiting headers` in the job pod's `sidecar`
logs. [EvalHub sidecar timeout change](https://github.com/eval-hub/eval-hub/pull/1014).

To inspect the generated deadline in seconds, set `job_id` to the Navigator
job ID and run the following while its ConfigMap exists.

```sh
oc -n evalhub-evaluations get configmap -l "job_id=$job_id,benchmark_id=navigator" \
  -o jsonpath='{.items[0].data.sidecar_config\.json}' |
  jq '.model.http_timeout / 1000000000'
```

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
