# RHOAI MCP skills in EvalHub

The `wfnav-skill-evals` provider exposes `navigator` and `navigator-deploy`. Each
benchmark runs its two bundled goldens in registry order, with a new mock MCP
server per attempt. A positive `num_examples` caps the number of goldens.
Both skills are offered to the model for discovery. Checks-only and judged jobs
both call the target model.

`checks_pass_rate` counts attempts that complete the scripted turns, route to
the expected skill and pass the deterministic checks. `judged_pass_rate` also
requires passing MCP use, MCP task completion and skill fidelity scores. Both
rates include model and routing failures in the denominator. Both benchmarks
also publish separate deterministic `goal_pass_rate` and `tool_pass_rate` over
known verdicts. See `goal_result_n`, `tool_result_n`, and `selected_example_n`
in the result metadata for coverage. Navigator's goal covers the selected
recommendation and its handoff. Navigator Deploy's goal covers its deployment
or withheld-consent scenario.

The judged sweep manifests use `skill_score_v1` as their primary score. For
each attempt, average the final MCP Use, MCP Task Completion, and skill
fidelity scores. Give this mean full credit for a passing attempt and half
credit for a failing attempt, then average across selected attempts. The
result is stored at full precision on a 0–1 scale. The judge-only mean and
three component means are available alongside the total. All selected
attempts need valid scores on all three dimensions. If rubric coverage is
incomplete, the adapter keeps the artifacts and reports a scoring error when
`skill_score_v1` was requested as primary.

The graded score measures partial credit. Release and deployment decisions
continue to use their existing verdicts. Register the updated provider with
the new adapter image and canary one judged job per benchmark to check the
dashboard label and percentage rounding. To restore the original judged
headline for future jobs, set the sweep manifests' `primary_score.metric`
back to `judged_pass_rate`.

## OpenShift AI demo

This walkthrough starts with a fresh OpenShift AI 3.6 EA2 installation. It
deploys EvalHub in `evalhub`, runs the Navigator benchmark in
`wfnav-skill-evals`, and stores the run artifacts in MLflow. Run the commands
from the repository root.

### 1. Check the cluster prerequisites

Make sure the `DataScienceCluster` is ready with TrustyAI and the MLflow
operator set to `Managed`. Use a cluster admin account for installation.
The demo needs a storage class that supports ReadWriteOnce claims and
outbound access to EnMaaS and the image registries. If the cluster has no
default storage class, set `spec.storage.storageClassName` in `mlflow.yaml`
and `spec.storageClassName` on the PVC in `cluster/postgresql.yaml`.

### 2. Start MLflow and EvalHub

For the standard configuration, run `make -C evals/evalhub cluster-setup`.
It uses the active OpenShift context, preserves existing database and EnMaaS
Secrets, and waits for MLflow, PostgreSQL, and EvalHub. If the EnMaaS Secret
is missing, export `ENMAAS_API_KEY` or `ENMAAS_KEY`.
Use `make -C evals/evalhub cluster-ready` to repeat the readiness checks.
Set `READY_TIMEOUT` to override the five-minute timeout for each check.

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

### 3. Publish and register the adapter

The skill eval workflow uses Docker Buildx to build `linux/amd64` and
`linux/arm64`, with QEMU for ARM64. It pulls the pinned Open Data Hub Python
base from Quay and publishes the image to
`ghcr.io/<owner>/rhoai-mcp-evals-skills-evalhub`. A push to `main` that changes
build inputs publishes the same image under `:main`, `:latest`, and
`:sha-<full-commit-sha>`. The image also records the full source commit.
[Skill eval workflow](../../.github/workflows/container-build-evals-skills-evalhub.yml).

To build feature branches in a fork, enable Actions there and set
`on.push.branches` to `['**']` in the fork's workflow. A build from a branch
such as `feature/evalhub` publishes `:feature-evalhub` and
`:sha-<full-commit-sha>` in the fork owner's GHCR namespace. The workflow
reserves `:latest` for the default branch. A feature branch literally named
`latest` gets only the commit SHA tag.

GHCR packages start private. Make the package public if your cluster will pull
anonymously, or configure a GHCR image pull secret for the EvalHub job pods.
[GitHub Container Registry documentation](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry).

Install the EvalHub CLI and copy the provider and job definitions to a working
directory. The provider specifies an image with an always-pull policy;
alternatively, set `runtime.k8s.image` to the `ghcr.io/…@sha256:…` reference
from the workflow run summary to pin a build. If the provider already sets
`RHOAI_EVAL_SOURCE_REVISION` from a previous build, remove that override so the
run records the revision baked into the image.

```sh
uv tool install 'eval-hub-sdk[cli]==1.0.7'

demo_dir=$(mktemp -d)
cp evals/evalhub/provider.yaml evals/evalhub/config/navigator-enmaas.yaml "$demo_dir/"
```

Register the edited provider in the evaluation tenant. The Makefile defaults
to the `wfnav-skill-evals` CLI profile for submitting, monitoring, and
downloading runs. Set `EVALHUB_PROFILE` to use another configured profile. Use the same shell for the
remaining EvalHub CLI commands.

```sh
export EVALHUB_BASE_URL="https://$(oc -n evalhub get route evalhub -o jsonpath='{.spec.host}')"
export EVALHUB_TOKEN="$(oc whoami -t)"
export EVALHUB_TENANT=wfnav-skill-evals
evalhub --profile wfnav-skill-evals config set tenant wfnav-skill-evals
evalhub --profile wfnav-skill-evals providers create --file "$demo_dir/provider.yaml" --format json
```

To update an existing provider, preserve any tenant-specific settings in the
edited spec and run the command below with its current `resource.id`. Your job
manifests can keep using that ID.

```sh
evalhub --profile wfnav-skill-evals providers update '<provider-id>' --file "$demo_dir/provider.yaml"
```

### 4. Run Navigator against EnMaaS

For a new installation, export `ENMAAS_API_KEY` or `ENMAAS_KEY` before
running `make -C evals/evalhub cluster-setup` to create the shared model and
judge Secret in the demo tenant.

If `enmaas-key` already exists, add the judge fields to it instead of creating
another Secret. Both API-key entries contain the same EnMaaS key; `judge_url`
routes the OpenAI-compatible GLM judge separately from Anthropic Messages.
A [Secret template](config/enmaas-key.example.yaml) shows the same fields; fill
in a private copy rather than saving credentials in the checkout.

In the copy of [`navigator-enmaas.yaml`](config/navigator-enmaas.yaml), replace
`REPLACE_WITH_PROVIDER_ID` with the provider's returned `resource.id`. The demo
calls GLM via OpenAI Responses and runs both Navigator goldens with
deterministic checks. To also run the judge, set `judge: true` and add an
OpenAI-compatible `judge_model` under `parameters`. Set the benchmark's
`primary_score.metric` to `judged_pass_rate` to report that score as primary.

```sh
export EVALHUB_PROFILE=wfnav-skill-evals
make -C evals/evalhub run CONFIG="$demo_dir/navigator-enmaas.yaml"
```

Copy the printed job ID into `JOB_IDS` to follow the run.

```sh
make -C evals/evalhub monitor JOB_IDS='<job-id>'
```

The monitor prints the job state, benchmark phases, and MLflow run IDs when
available. Use the same job ID to download its artifacts.

```sh
make -C evals/evalhub download JOB_IDS='<job-id>'
```

### Run and monitor a sweep

The `run` target defaults to `SKILL=navigator`, which uses the two model
recommendation goldens. Use `SKILL=navigator-deploy` to select approved
deployment and withheld consent. Both mock-cluster rosters submit one job each
for Sol, GLM and Opus. Set `ADDITIONAL_MODELS="ergo muse-spark"` to extend
either roster. Each ID matches a manifest filename without its `.yaml`
extension in the selected roster directory. Each job uses both goldens
for the selected Skill. All jobs
use the GLM judge through the `enmaas-key` Secret described above, including
GLM's self-judged attempts. The provider sets the judge's reasoning effort to
low. Deployment jobs use the matching standalone profiles' sampling settings,
including adaptive thinking for Opus. The Recommendation Opus job also
enables adaptive thinking through `extra_settings`. See the
[recommendation manifests](config/navigator-sweep) and
[deployment manifests](config/navigator-deploy-sweep).

The Makefile uses `evalhub` and `jq` from `PATH` and the CLI's current
connection settings. Set `EVALHUB=../../.venv/bin/evalhub` if you installed
the CLI in the checkout's virtual environment. Use the registered provider's
`resource.id` as `PROVIDER_ID`.

```sh
export EVALHUB_PROFILE=wfnav-skill-evals
provider_id='<registered-provider-id>'
make -C evals/evalhub run PROVIDER_ID="$provider_id"
make -C evals/evalhub run \
  SKILL=navigator-deploy PROVIDER_ID="$provider_id"
make -C evals/evalhub monitor \
  JOB_IDS='<sol-deploy-job-id> <glm-deploy-job-id> <opus-deploy-job-id>' POLL_INTERVAL=30
make -C evals/evalhub download \
  JOB_IDS='<sol-deploy-job-id> <glm-deploy-job-id> <opus-deploy-job-id>'
```

For explicit manifest submission, set `CONFIG=job.yaml` or
`CONFIGS="first.yaml second.yaml"`. These paths take precedence over roster
selection. Provide absolute paths or paths relative to `evals/evalhub`. Use
`CONFIG` for a path containing spaces. The monitor checks every submitted ID
until it reaches a terminal state. It exits with an error if any job fails,
is partially failed or is cancelled. Use `evalhub eval status <job-id>
--format json` for benchmark scores and run IDs.

`run` submits the manifests sequentially and prints each job ID and manifest.
Keep those IDs: if a later submission fails, earlier jobs remain submitted and
should not be submitted again. The jobs may run concurrently after submission.

Use one `--download-root` per selected `<job-id>/<mlflow-run-id>` directory.
The downloaded histories supply the run IDs. The comparison CLI rejects a
command that combines `--download-root` with `--run-id` or `--cohort`.
Use available downloads from partial jobs in the same cohort and retain the
reason for each missing run. The card marks missing cells incomplete. Generate
the same Markdown comparison for each Skill; also save each Skill's card as
JSON and generate Markdown from that file.

```sh
artifacts=evals/results/evalhub-artifacts
sol="$artifacts/<sol-deploy-job-id>/<sol-mlflow-run-id>"
glm="$artifacts/<glm-deploy-job-id>/<glm-mlflow-run-id>"
opus="$artifacts/<opus-deploy-job-id>/<opus-mlflow-run-id>"
make eval-compare SKILL=navigator-deploy \
  ARGS="--download-root $sol --download-root $glm --download-root $opus --format markdown --output evals/results/deployment-comparison.md"
make eval-compare SKILL=navigator-deploy \
  ARGS="--download-root $sol --download-root $glm --download-root $opus --card --format json --output evals/results/deployment-evalhub.json"
uv run --group eval python -m evals.reporting.cli render-card \
  evals/results/deployment-evalhub.json --output evals/results/deployment-evalhub.md
```

Pass the download roots for all models in the sweep. For model recommendation,
use `make eval-compare` with its download roots and `--format markdown`. Select a
single compatible cohort per report. The comparison requires balanced data;
the Deployment card can represent missing cells.
[Standalone comparison and card workflow](../../docs/EVALS.md#tier-a-deployment-card).

Alternatively, use the EvalHub Makefile to generate the reports. Give it
absolute download paths, one per job, and an absolute output directory:

```sh
make -C evals/evalhub report SKILL=navigator-deploy CONCURRENT=1 \
  REPORT_DIR=/absolute/path/to/report \
  REPORT_ARGS="--download-root /absolute/path/to/sol --download-root /absolute/path/to/glm --download-root /absolute/path/to/opus --download-root /absolute/path/to/ergo"
```

Within `REPORT_ARGS`, quote each download path that contains spaces.

The target writes `deployment-comparison.md`, `deployment-card.json`, and
`deployment-card.md`. Use `SKILL=navigator` with the recommendation downloads
to produce `navigator-comparison.md`, `navigator-card.json`, and
`navigator-card.md`. Each card is generated first, so it remains available if
an incomplete cohort prevents a balanced comparison. Set `CONCURRENT=1` when
jobs ran concurrently.

If submission fails because MLflow requires a workspace, inspect the EvalHub
startup logs for a failed workspace-support probe. Ensure MLflow is available
and EvalHub has successfully detected workspace support before retrying.

## Run both skill benchmarks

Copy [the checks-only job](examples/skills.yaml) or
[the judged job](examples/skills-judged.yaml). Set both `provider_id` values
to the registered provider ID and fill in `model.name`, `model.url`, and
`model.auth.secret_ref`. For the judged job, set `judge_model` for both
benchmarks. Submit the edited file with `make -C evals/evalhub run CONFIG=<file>`
using your EvalHub profile. Clear the shell token with `unset EVALHUB_TOKEN`
after the last CLI command.

`agent_api` selects OpenAI Responses (default), OpenAI Chat Completions, or
Anthropic Messages. `extra_settings` passes additional pydantic-ai
`ModelSettings` to the target model verbatim, such as the Anthropic
adaptive-thinking setting used by the local Opus roster.
Use the API base URL expected by the client, typically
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
oc -n wfnav-skill-evals get configmap -l "job_id=$job_id,benchmark_id=navigator" \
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

The `download` target reads each benchmark's MLflow run ID from EvalHub and
uses the MLflow Python client from the uv `eval` environment to download the
complete artifact tree to `evals/results/evalhub-artifacts/<job-id>/<mlflow-run-id>/`.
Set `EVALHUB_BASE_URL` and `EVALHUB_TENANT` to look up the selected jobs through
one shared `httpx2` client in the uv `eval` environment. Set `EVALHUB_TOKEN`
when the endpoint requires bearer authentication. Without both the URL and
tenant, lookups use the configured EvalHub CLI profile.
Override the root with `ARTIFACTS_DIR=/absolute/path`. In the OpenShift demo
the downloader uses the current `oc` login,
the job tenant's service CA, and a temporary port-forward to `service/mlflow`
in `redhat-ods-applications`. Set `MLFLOW_NAMESPACE` if that service runs in
another namespace. For a directly reachable artifact-serving MLflow server,
set `MLFLOW_TRACKING_URI` and, if required, `MLFLOW_TRACKING_TOKEN`,
`MLFLOW_WORKSPACE`, or `MLFLOW_TRACKING_SERVER_CERT_PATH`. The workspace defaults
to each job's tenant. Set `MLFLOW_WORKSPACE` only when downloading jobs from a
single tenant.

Each benchmark's download includes `skill_history.jsonl` and the
`<skill-run-id>/<attempt-id>/` directories with `artifact.json` and
`messages.json` when the run saved attempt evidence. The downloader writes
`evalhub_download.json` with the job, benchmark and MLflow run IDs, plus the
Skill run ID when EvalHub returned it. The history links the Skill run to
its attempts and scoring records. If a selected job lacks an MLflow run ID,
the downloader retains the other available runs and reports the missing ID.
Use an attempt ID from the JSONL to replay deterministic checks.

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
