EVALHUB ?= evalhub
EVALHUB_PROFILE ?= wfnav-skill-evals
PYTHON ?= python3
OC ?= oc
READY_TIMEOUT ?= 300s
POLL_INTERVAL ?= 15
ARTIFACTS_DIR ?= ../results/evalhub-artifacts
SKILL ?= navigator

export CONFIG CONFIGS JOB_IDS POLL_INTERVAL ARTIFACTS_DIR EVALHUB_PROFILE
export SKILL PROVIDER_ID ADDITIONAL_MODELS
# Pass caller-supplied report arguments as data, including literal dollar signs.
ifeq ($(origin REPORT_DIR),undefined)
REPORT_DIR := $(abspath ../results/evalhub-report)
else
override REPORT_DIR := $(value REPORT_DIR)
endif
override REPORT_ARGS := $(value REPORT_ARGS)
export REPORT_DIR REPORT_ARGS CONCURRENT
export MLFLOW_TRACKING_URI MLFLOW_TRACKING_TOKEN MLFLOW_TRACKING_SERVER_CERT_PATH MLFLOW_WORKSPACE MLFLOW_NAMESPACE

.PHONY: help cluster-setup cluster-ready run monitor download report

help:
	@printf '%s\n' \
	  'make cluster-setup [READY_TIMEOUT=300s] (uses exported ENMAAS_API_KEY or ENMAAS_KEY for a new tenant)' \
	  'make cluster-ready [READY_TIMEOUT=300s]' \
	  'make run PROVIDER_ID=registered-id [SKILL=navigator|navigator-deploy] [ADDITIONAL_MODELS="ergo muse-spark"]' \
	  'make run CONFIG=job.yaml' \
	  'make run CONFIGS="first.yaml second.yaml"' \
	  'make monitor JOB_IDS="first-id second-id" [POLL_INTERVAL=15]' \
	  'make download JOB_IDS="first-id second-id" [ARTIFACTS_DIR=../results/evalhub-artifacts]' \
	  'make report SKILL=navigator|navigator-deploy REPORT_ARGS="--download-root /path/to/run ..." [CONCURRENT=1] [REPORT_DIR=/path/to/output]' \
	  '  Produces a Markdown comparison and JSON/Markdown card for either Skill.'

cluster-setup:
	@OC="$(OC)" bash ./setup-cluster.sh
	@$(MAKE) cluster-ready
	@set -eu; \
	provider=$$(yq -o=json 'del(.id)' provider.yaml); \
	name=$$(printf '%s\n' "$$provider" | jq -er '.name | strings | select(length > 0)'); \
	host=$$("$(OC)" -n evalhub get route evalhub -o jsonpath='{.spec.host}'); \
	token=$$("$(OC)" whoami -t); \
	url="https://$$host/api/v1/evaluations/providers"; \
	request() { \
	  printf 'header = "Authorization: Bearer %s"\n' "$$token" | \
	    curl --config - --fail-with-body --silent --show-error --max-time 30 \
	      --header 'X-Tenant: wfnav-skill-evals' "$$@"; \
	}; \
	query='scope=tenant&benchmarks=false'; \
	while [ -n "$$query" ]; do \
	  providers=$$(request "$$url?$$query"); \
	  id=$$(printf '%s\n' "$$providers" | jq -r --arg name "$$name" \
	    'first(.items[] | select(.name == $$name) | .resource.id) // empty'); \
	  if [ -n "$$id" ]; then \
	    printf 'Provider %s is already registered (ID %s).\n' "$$name" "$$id"; \
	    exit 0; \
	  fi; \
	  next=$$(printf '%s\n' "$$providers" | jq -r '.next.href // empty'); \
	  query=$${next#*\?}; \
	done; \
	created=$$(request --header 'Content-Type: application/json' --data-binary "$$provider" "$$url"); \
	id=$$(printf '%s\n' "$$created" | jq -er '.resource.id'); \
	printf 'Registered provider %s (ID %s).\n' "$$name" "$$id"

cluster-ready:
	"$(OC)" wait mlflow/mlflow --for=condition=Available --timeout="$(READY_TIMEOUT)"
	"$(OC)" -n evalhub rollout status deployment/postgresql --timeout="$(READY_TIMEOUT)"
	"$(OC)" -n evalhub wait evalhub/evalhub --for=condition=Ready --timeout="$(READY_TIMEOUT)"

# The PROVIDER_ID allowlist excludes sed replacement metacharacters.
# set -f lets CONFIGS split on whitespace without globbing.
run:
	@set -efu; \
	command -v jq >/dev/null || { echo 'Install jq before submitting jobs.' >&2; exit 2; }; \
	set --; \
	if [ -n "$$CONFIG" ]; then set -- "$$CONFIG"; fi; \
	set -- "$$@" $$CONFIGS; \
	rendered_dir=; \
	if [ "$$#" -eq 0 ]; then \
	  case "$$SKILL" in \
	    navigator|navigator-deploy) ;; \
	    *) printf 'Unsupported SKILL: %s. Use navigator or navigator-deploy.\n' "$$SKILL" >&2; exit 2 ;; \
	  esac; \
	  case "$$PROVIDER_ID" in \
	    ''|REPLACE_WITH_PROVIDER_ID|*[!a-zA-Z0-9._-]*) echo 'Set PROVIDER_ID to the registered EvalHub provider ID.' >&2; exit 2 ;; \
	  esac; \
	  roster="config/$$SKILL-sweep"; \
	  set -- "$$roster/openai.yaml" "$$roster/glm.yaml" "$$roster/anthropic.yaml"; \
	  models="$$ADDITIONAL_MODELS"; \
	  while [ -n "$$models" ]; do \
	    models="$${models#"$${models%%[!$$IFS]*}"}"; \
	    [ -n "$$models" ] || break; \
	    model="$${models%%[$$IFS]*}"; \
	    models="$${models#"$$model"}"; \
	    case "$$model" in \
	      *[!a-z0-9-]*) printf 'Invalid model ID: %s\n' "$$model" >&2; exit 2 ;; \
	    esac; \
	    manifest="$$roster/$$model.yaml"; \
	    case " $$* " in \
	      *" $$manifest "*) ;; \
	      *) set -- "$$@" "$$manifest" ;; \
	    esac; \
	  done; \
	  rendered_dir=$$(mktemp -d "$${TMPDIR:-/tmp}/rhoai-evalhub.XXXXXXXX"); \
	  trap 'rm -rf -- "$$rendered_dir"' EXIT; \
	  trap 'exit 1' HUP INT TERM; \
	fi; \
	for config do \
	  if [ ! -f "$$config" ]; then printf 'Manifest not found: %s\n' "$$config" >&2; exit 2; fi; \
	  if [ -n "$$rendered_dir" ]; then \
	    rendered="$$rendered_dir/$${config##*/}"; \
	    sed "s/REPLACE_WITH_PROVIDER_ID/\"$$PROVIDER_ID\"/g" "$$config" > "$$rendered"; \
	    if grep -q 'REPLACE_WITH_' "$$rendered"; then \
	      printf 'Unresolved placeholder in roster manifest: %s\n' "$$config" >&2; exit 2; \
	    fi; \
	  fi; \
	done; \
	for config do \
	  submission="$$config"; \
	  if [ -n "$$rendered_dir" ]; then submission="$$rendered_dir/$${config##*/}"; fi; \
	  response=$$("$(EVALHUB)" eval run --config "$$submission" --format json); \
	  id=$$(printf '%s\n' "$$response" | jq -er '.[0].resource.id | strings | select(length > 0)'); \
	  printf '%s\t%s\n' "$$id" "$$config"; \
	done

monitor:
	@set -efu; \
	set -- $$JOB_IDS; \
	if [ "$$#" -eq 0 ]; then echo 'Set JOB_IDS to the submitted job IDs.' >&2; exit 2; fi; \
	case "$$POLL_INTERVAL" in \
	  ''|*[!0-9]*) echo 'POLL_INTERVAL must be a positive integer.' >&2; exit 2;; \
	esac; \
	if [ "$$POLL_INTERVAL" -le 0 ]; then echo 'POLL_INTERVAL must be a positive integer.' >&2; exit 2; fi; \
	tab=$$(printf '\t'); \
	failed=0; \
	while [ "$$#" -gt 0 ]; do \
	  pending=; \
	  for id do \
	    response=$$("$(EVALHUB)" eval status "$$id" --format json); \
	    summary=$$(printf '%s\n' "$$response" | jq -er --arg id "$$id" \
	      '.[0] | select(.resource.id == $$id and (.status.state | type) == "string") | \
	       [.status.state, .name, ([.status.benchmarks[]? | .phase // .state] | join(", ")), \
	        ([.results.benchmarks[]? | .mlflow_run_id // empty] | join(", "))] | @tsv'); \
	    printf '%s\t%s\t%s\n' "$$(date -u '+%FT%TZ')" "$$id" "$$summary"; \
	    case "$${summary%%"$$tab"*}" in \
	      completed) ;; \
	      failed|cancelled|partially_failed) failed=1 ;; \
	      *) pending="$$pending $$id" ;; \
	    esac; \
	  done; \
	  set -- $$pending; \
	  if [ "$$#" -gt 0 ]; then sleep "$$POLL_INTERVAL"; fi; \
	done; \
	exit "$$failed"

download:
	@set -efu; \
	uv run --group eval "$(PYTHON)" download_artifacts.py --evalhub "$(EVALHUB)" --output "$$ARTIFACTS_DIR" $$JOB_IDS

report:
	@"$(PYTHON)" report.py
