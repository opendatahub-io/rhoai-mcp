# KServe structural schemas

These fixtures contain the structural schemas from the full KServe v0.15.2
CRDs. Each fixture records its upstream file, KServe release and resource API
version from the CRD. The InferenceService schema uses `serving.kserve.io/v1beta1`
and the ServingRuntime schema uses `serving.kserve.io/v1alpha1`. Each fixture
preserves the selected version's `openAPIV3Schema` as published.

The upstream schemas are distributed under the [Apache License 2.0](LICENSE).

The source CRDs come from KServe commit
`d623ea29e4a7312e509829f9104209cd6f820268` (`v0.15.2`).

| Source CRD under `config/crd/full` | SHA-256 |
| --- | --- |
| `serving.kserve.io_inferenceservices.yaml` | `43bcb3aef9c6308135ef122f48800230058b710eae98c26ff03da29940525e4e` |
| `serving.kserve.io_servingruntimes.yaml` | `361eb7b56c3335e114cec9edc22ca1b40029cf0d487dad5a366baccaf3c66cd6` |

With those upstream files available locally, verify the source hashes and
byte-for-byte fixture reproducibility with:

```sh
uv run --group eval python evals/agent/kserve_schemas/regenerate.py --check /path/to/kserve/config/crd/full
```

Omit `--check` to regenerate the JSON fixtures.

Mock evidence validates the captured resource spec and independently checks
the write, identity and reviewed settings. The GPU count is serialized as
`nvidia.com/gpu` in both resource requests and limits. The requested GPU SKU
influences the memory size and is not serialized as a node selector. This
proof uses structural validation. Kubernetes admission and KServe controller
behavior require a separate cluster test.
