"""Entrypoint executed once per EvalHub benchmark."""

import logging

from evalhub.adapter import DefaultCallbacks

from evals.evalhub.adapter import SkillAdapter


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    adapter = SkillAdapter()
    callbacks = DefaultCallbacks.from_adapter(adapter)
    results = adapter.run_benchmark_job(adapter.job_spec, callbacks)
    callbacks.report_results(results)


if __name__ == "__main__":
    main()
