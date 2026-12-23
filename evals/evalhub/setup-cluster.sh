#!/usr/bin/env bash
set -euo pipefail

mlflow=$("$OC" get mlflow -o name)
case "$mlflow" in
  '') "$OC" create -f config/mlflow.yaml ;;
  mlflow.mlflow.opendatahub.io/mlflow) ;;
  *) echo 'For a custom MLflow instance, follow the EvalHub runbook.' >&2; exit 2 ;;
esac

"$OC" apply -f config/cluster/namespaces.yaml
db_secret=$("$OC" -n evalhub get secret evalhub-db --ignore-not-found -o name)
if [ -z "$db_secret" ]; then
  pg_password=$(openssl rand -hex 32)
  printf '%s\n' 'POSTGRESQL_DATABASE=evalhub' 'POSTGRESQL_USER=evalhub' \
    "POSTGRESQL_PASSWORD=$pg_password" \
    "db-url=postgresql://evalhub:$pg_password@postgresql.evalhub.svc:5432/evalhub?sslmode=disable" |
    "$OC" -n evalhub create secret generic evalhub-db --from-env-file=/dev/stdin
fi
"$OC" apply -k config/cluster

enmaas_secret=$("$OC" -n wfnav-skill-evals get secret enmaas-key --ignore-not-found -o name)
if [ -z "$enmaas_secret" ]; then
  key="${ENMAAS_API_KEY:-${ENMAAS_KEY:-}}"
  if [ -z "$key" ]; then
    echo 'Export ENMAAS_API_KEY or ENMAAS_KEY to initialize enmaas-key.' >&2
    exit 2
  fi
  key_file=$(mktemp)
  trap 'rm -f "$key_file"' EXIT
  trap 'exit 1' HUP INT TERM
  printf '%s' "$key" > "$key_file"
  "$OC" -n wfnav-skill-evals create secret generic enmaas-key \
    --from-file="api-key=$key_file" --from-file="judge_api-key=$key_file" \
    --from-literal=judge_url=https://api.enmaas.devshift.net/v1
fi
