"""Download MLflow-served artifacts for EvalHub jobs."""

import argparse
import json
import os
import re
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from urllib.parse import quote, urlsplit


def download_run(client, metadata, destination):
    run_id = metadata["mlflow_run_id"]
    if destination.is_dir():
        print(f"MLflow run {run_id} already downloaded to {destination}", flush=True)
        # Older downloads may have been interrupted before their index was written.
        with tempfile.TemporaryDirectory(dir=destination) as staging:
            index = Path(staging) / "evalhub_download.json"
            index.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            index.replace(destination / index.name)
        return

    uri = client.get_run(run_id).info.artifact_uri
    if not uri.startswith("mlflow-artifacts:/") or uri.startswith("mlflow-artifacts://"):
        raise ValueError(f"MLflow run {run_id} requires an artifact-serving tracking server")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        staged = Path(staging) / "artifacts"
        staged.mkdir()
        client.download_artifacts(run_id, "", str(staged))
        index = staged / "evalhub_download.json"
        index.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        staged.rename(destination)
    print(f"MLflow run {run_id} downloaded to {destination}", flush=True)


@contextmanager
def connect(tenant):
    from mlflow import MlflowClient

    url = os.environ.get("MLFLOW_TRACKING_URI")
    workspace = os.environ.get("MLFLOW_WORKSPACE") or tenant
    if url:
        if urlsplit(url).scheme not in {"http", "https"}:
            raise ValueError("MLFLOW_TRACKING_URI must be an HTTP or HTTPS URL")
        with patch.dict(os.environ, {"MLFLOW_WORKSPACE": workspace or ""}):
            # Make exports an unset CA path as an empty string, which requests treats as false.
            if not os.environ.get("MLFLOW_TRACKING_SERVER_CERT_PATH"):
                os.environ.pop("MLFLOW_TRACKING_SERVER_CERT_PATH", None)
            yield MlflowClient(tracking_uri=url)
        return

    namespace = os.environ.get("MLFLOW_NAMESPACE") or "redhat-ods-applications"
    if not workspace:
        raise ValueError("Set MLFLOW_TRACKING_URI for a local MLflow server")
    token = subprocess.check_output(["oc", "whoami", "-t"], text=True).strip()
    ca = subprocess.check_output(
        [
            "oc",
            "-n",
            workspace,
            "get",
            "configmap",
            "evalhub-service-ca",
            "-o",
            r"jsonpath={.data.service-ca\.crt}",
        ]
    )
    with tempfile.TemporaryDirectory() as tmp:
        cert = Path(tmp) / "service-ca.crt"
        cert.write_bytes(ca)
        command = [
            "oc",
            "-n",
            namespace,
            "port-forward",
            "--address=127.0.0.1",
            "service/mlflow",
            ":8443",
        ]
        log = Path(tmp) / "port-forward.log"
        with log.open("wb") as output, subprocess.Popen(command, stdout=output) as tunnel:
            try:
                for _ in range(80):
                    match = re.search(
                        r"^Forwarding from 127\.0\.0\.1:(\d+) -> 8443$",
                        log.read_text(),
                        re.MULTILINE,
                    )
                    if match:
                        break
                    if tunnel.poll() is not None:
                        raise ValueError("Could not open the MLflow port-forward")
                    time.sleep(0.25)
                else:
                    raise ValueError("Timed out opening the MLflow port-forward")
                port = int(match.group(1))
                host = f"mlflow.{namespace}.svc"
                resolve = socket.getaddrinfo

                def resolve_tunnel(name, service, *args, **kwargs):
                    # Route this service through the tunnel while retaining its TLS hostname.
                    if name == host and service == port:
                        name = "127.0.0.1"
                    return resolve(name, service, *args, **kwargs)

                no_proxy = os.environ.get("no_proxy") or os.environ.get("NO_PROXY") or ""
                settings = {
                    "MLFLOW_WORKSPACE": workspace,
                    "MLFLOW_TRACKING_TOKEN": token,
                    "MLFLOW_TRACKING_SERVER_CERT_PATH": str(cert),
                    "MLFLOW_TRACKING_INSECURE_TLS": "false",
                    "no_proxy": ",".join(filter(None, (no_proxy, host))),
                }
                with (
                    patch.dict(os.environ, settings),
                    patch.object(socket, "getaddrinfo", resolve_tunnel),
                ):
                    yield MlflowClient(tracking_uri=f"https://{host}:{port}/mlflow")
            finally:
                tunnel.terminate()


def evalhub_jobs(job_ids, cli):
    base_url = os.environ.get("EVALHUB_BASE_URL")
    tenant = os.environ.get("EVALHUB_TENANT")
    if not (base_url and tenant):
        for job_id in job_ids:
            response = subprocess.check_output([cli, "eval", "status", job_id, "--format", "json"])
            yield json.loads(response)[0]
        return

    import httpx2

    token = os.environ.get("EVALHUB_TOKEN")
    headers = {"X-Tenant": tenant}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    endpoint = base_url.rstrip("/") + "/api/v1/evaluations/jobs"
    with httpx2.Client(headers=headers, timeout=httpx2.Timeout(30.0, connect=3.0)) as client:
        for job_id in job_ids:
            try:
                response = client.get(f"{endpoint}/{quote(job_id, safe='')}")
                response.raise_for_status()
            except httpx2.HTTPError as exc:
                raise ValueError(f"EvalHub status lookup failed for {job_id}: {exc}") from exc
            yield response.json()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evalhub", default="evalhub")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("job_ids", metavar="JOB_ID", nargs="+")
    args = parser.parse_args()

    id_pattern = re.compile(r"[\w-]+")
    if not all(id_pattern.fullmatch(job_id) for job_id in args.job_ids):
        parser.error("Invalid EvalHub job ID")

    jobs_by_tenant = {}
    missing_runs = []
    for job_id, job in zip(args.job_ids, evalhub_jobs(args.job_ids, args.evalhub), strict=True):
        if job["resource"]["id"] != job_id:
            raise ValueError(f"EvalHub returned a different ID for job {job_id}")
        status = job.get("status") or {}
        benchmarks = (job.get("results") or {}).get("benchmarks", [])
        reported = {(item.get("id"), item.get("benchmark_index")) for item in benchmarks}
        missing_benchmarks = []
        for item in status.get("benchmarks") or []:
            key = (item.get("id"), item.get("benchmark_index"))
            # Some EvalHub releases omit the benchmark index in status.
            if key not in reported and not (
                key[0] and key[1] is None and any(existing[0] == key[0] for existing in reported)
            ):
                missing_benchmarks.append(item)
        if not benchmarks and not missing_benchmarks:
            missing_runs.append(job_id)
        tenant = job["resource"].get("tenant")
        for item in [*benchmarks, *missing_benchmarks]:
            benchmark_id = item.get("id")
            run_id = item.get("mlflow_run_id")
            if not run_id:
                missing_runs.append(f"{job_id}/{benchmark_id or 'unknown benchmark'}")
                continue
            if not isinstance(run_id, str) or not id_pattern.fullmatch(run_id):
                raise ValueError(f"Invalid MLflow run ID for EvalHub job {job_id}")
            info = item.get("additional_info") or {}
            jobs_by_tenant.setdefault(tenant, []).append(
                {
                    "job_id": job_id,
                    "job_state": status.get("state"),
                    "benchmark_id": benchmark_id,
                    "benchmark_index": item.get("benchmark_index"),
                    "mlflow_run_id": run_id,
                    "skill_run_id": info.get("skill_run_id"),
                }
            )

    if len(jobs_by_tenant) > 1 and os.environ.get("MLFLOW_WORKSPACE"):
        raise ValueError("MLFLOW_WORKSPACE can only be set for jobs from a single tenant")

    for tenant, jobs in jobs_by_tenant.items():
        with connect(tenant) as mlflow:
            for metadata in jobs:
                job_id, run_id = metadata["job_id"], metadata["mlflow_run_id"]
                destination = args.output.resolve() / job_id / run_id
                download_run(mlflow, metadata, destination)
    if missing_runs:
        raise ValueError("No MLflow run ID for " + ", ".join(missing_runs))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, subprocess.CalledProcessError, OSError) as exc:
        raise SystemExit(str(exc)) from None
