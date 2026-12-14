"""Download MLflow-served artifacts for EvalHub jobs."""

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlencode, urlsplit


def relative_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if not path.parts or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid artifact path {value!r}")
    return path


class MLflow:
    def __init__(self, url, token, workspace, tls=()):
        if urlsplit(url).scheme not in {"http", "https"}:
            raise ValueError("MLFLOW_TRACKING_URI must be an HTTP or HTTPS URL")
        self.url = url.rstrip("/")
        self.headers = ""
        if token:
            self.headers += f"Authorization: Bearer {token}\n"
        if workspace:
            self.headers += f"X-MLFLOW-WORKSPACE: {workspace}\n"
        self.curl = ["curl", "-qfsS", "--connect-timeout", "15", "--speed-time", "60", *tls]

    def _get(self, path, output=subprocess.PIPE):
        result = subprocess.run(
            [*self.curl, "--header", "@-", "--url", self.url + path],
            input=self.headers.encode(),
            stdout=output,
            check=True,
        )
        return result.stdout

    def _files(self, run_id, directory=""):
        params = {"run_id": run_id, "path": directory}
        while True:
            response = json.loads(self._get("/api/2.0/mlflow/artifacts/list?" + urlencode(params)))
            for entry in response.get("files", []):
                path = relative_path(entry["path"])
                if path.parent != PurePosixPath(directory):
                    raise ValueError(f"Unexpected path {path} under {directory or '/'}")
                if entry.get("is_dir"):
                    yield from self._files(run_id, path.as_posix())
                else:
                    yield path
            if not response.get("next_page_token"):
                break
            params["page_token"] = response["next_page_token"]

    def download(self, run_id, destination):
        if destination.is_dir():
            print(f"MLflow run {run_id} already downloaded to {destination}")
            return
        params = urlencode({"run_id": run_id})
        run = json.loads(self._get(f"/api/2.0/mlflow/runs/get?{params}"))["run"]
        uri = run["info"]["artifact_uri"]
        if not uri.startswith("mlflow-artifacts:/") or uri.startswith("mlflow-artifacts://"):
            raise ValueError(
                f"MLflow run {run_id} requires an artifact-serving tracking server (got {uri!r})"
            )
        root = relative_path(uri.removeprefix("mlflow-artifacts:/"))
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
            staged = Path(staging) / "artifacts"
            staged.mkdir()
            for path in self._files(run_id):
                target = staged / path
                target.parent.mkdir(parents=True, exist_ok=True)
                remote = quote((root / path).as_posix(), safe="/")
                with target.open("wb") as output:
                    self._get("/api/2.0/mlflow-artifacts/artifacts/" + remote, output=output)
            staged.rename(destination)
        print(f"MLflow run {run_id} downloaded to {destination}")


@contextmanager
def connect(tenant):
    url = os.environ.get("MLFLOW_TRACKING_URI")
    workspace = os.environ.get("MLFLOW_WORKSPACE") or tenant
    if url:
        token = os.environ.get("MLFLOW_TRACKING_TOKEN")
        cert = os.environ.get("MLFLOW_TRACKING_SERVER_CERT_PATH")
        yield MLflow(url, token, workspace, ("--cacert", cert) if cert else ())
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
                port = match.group(1)
                host = f"mlflow.{namespace}.svc"
                tls = (
                    "--noproxy",
                    "*",
                    "--resolve",
                    f"{host}:{port}:127.0.0.1",
                    "--cacert",
                    str(cert),
                )
                yield MLflow(f"https://{host}:{port}/mlflow", token, workspace, tls)
            finally:
                tunnel.terminate()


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
    for job_id in args.job_ids:
        response = subprocess.check_output(
            [args.evalhub, "eval", "status", job_id, "--format", "json"]
        )
        job = json.loads(response)[0]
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
                mlflow.download(run_id, destination)
                with tempfile.TemporaryDirectory(dir=destination) as staging:
                    index = Path(staging) / "evalhub_download.json"
                    index.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
                    index.replace(destination / index.name)
    if missing_runs:
        raise ValueError("No MLflow run ID for " + ", ".join(missing_runs))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, subprocess.CalledProcessError, OSError) as exc:
        raise SystemExit(str(exc)) from None
