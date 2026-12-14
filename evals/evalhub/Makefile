EVALHUB ?= evalhub
PYTHON ?= python3
POLL_INTERVAL ?= 15
ARTIFACTS_DIR ?= ../results/evalhub-artifacts
REPORT_DIR ?= $(abspath ../results/evalhub-report)
SKILL ?= navigator

export CONFIG CONFIGS JOB_IDS POLL_INTERVAL ARTIFACTS_DIR
export SKILL PROVIDER_ID INCLUDE_DEEPSEEK
export REPORT_DIR REPORT_ARGS CONCURRENT
export MLFLOW_TRACKING_URI MLFLOW_TRACKING_TOKEN MLFLOW_TRACKING_SERVER_CERT_PATH MLFLOW_WORKSPACE MLFLOW_NAMESPACE

.PHONY: help run monitor download report

help:
	@printf '%s\n' \
	  'make run PROVIDER_ID=registered-id [SKILL=navigator] [INCLUDE_DEEPSEEK=1]' \
	  'make run PROVIDER_ID=registered-id SKILL=navigator-deploy [INCLUDE_DEEPSEEK=1]' \
	  'make run CONFIG=job.yaml' \
	  'make run CONFIGS="first.yaml second.yaml"' \
	  'make monitor JOB_IDS="first-id second-id" [POLL_INTERVAL=15]' \
	  'make download JOB_IDS="first-id second-id" [ARTIFACTS_DIR=../results/evalhub-artifacts]' \
	  'make report SKILL=navigator|navigator-deploy REPORT_ARGS="--download-root /path/to/run ..." [INCLUDE_DEEPSEEK=1] [CONCURRENT=1] [REPORT_DIR=/path/to/output]' \
	  '  Produces a Markdown comparison and JSON/Markdown card for either Skill.'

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
	  if [ "$$INCLUDE_DEEPSEEK" = 1 ]; then \
	    set -- "$$@" "$$roster/deepseek.yaml"; \
	  fi; \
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
	"$(PYTHON)" download_artifacts.py --evalhub "$(EVALHUB)" --output "$$ARTIFACTS_DIR" $$JOB_IDS

report:
	@set -efu; \
	case "$$SKILL" in navigator|navigator-deploy) ;; *) echo 'Unsupported SKILL.' >&2; exit 2;; esac; \
	if [ -z "$$REPORT_ARGS" ]; then echo 'Set REPORT_ARGS to the selected --download-root arguments.' >&2; exit 2; fi; \
	mkdir -p "$$REPORT_DIR"; \
	concurrent=; if [ "$$CONCURRENT" = 1 ]; then concurrent=--concurrent; fi; \
	if [ "$$SKILL" = navigator-deploy ]; then \
	  prefix=deployment; \
	else \
	  prefix=navigator; \
	fi; \
	extra=; if [ "$$INCLUDE_DEEPSEEK" = 1 ]; then extra=--include-deepseek; fi; \
	$(MAKE) -C ../.. eval-compare SKILL="$$SKILL" ARGS="$$REPORT_ARGS $$concurrent --card $$extra --format json --output $$REPORT_DIR/$$prefix-card.json"; \
	(cd ../.. && uv run --group eval python -m evals.reporting.cli render-card "$$REPORT_DIR/$$prefix-card.json" --output "$$REPORT_DIR/$$prefix-card.md"); \
	$(MAKE) -C ../.. eval-compare SKILL="$$SKILL" ARGS="$$REPORT_ARGS $$concurrent --format markdown --output $$REPORT_DIR/$$prefix-comparison.md"
