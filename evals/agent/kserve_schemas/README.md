# KServe structural schemas

These fixtures contain the structural schemas from the full KServe v0.15.2
CRDs. Each fixture records its upstream file, KServe release and resource API
version from the CRD. The InferenceService schema uses `serving.kserve.io/v1beta1`
and the ServingRuntime schema uses `serving.kserve.io/v1alpha1`. The fixtures
preserve validation constraints and omit documentation annotations such as
descriptions and examples.

The upstream schemas are distributed under the Apache License 2.0. See the
[KServe license](https://github.com/kserve/kserve/blob/v0.15.2/LICENSE).

Mock evidence validates the captured resource spec and independently checks
the write, identity and reviewed settings. The GPU count is serialized as
`nvidia.com/gpu` in both resource requests and limits. The requested GPU SKU
influences the memory size and is not serialized as a node selector. This
proof uses structural validation. Kubernetes admission and KServe controller
behavior require a separate cluster test.
