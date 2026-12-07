# RHOAI MCP Server Architecture

This document covers the internal architecture and implementation patterns for maintainers of the RHOAI MCP server.

## Project Structure Overview

The codebase is organized into two main areas:

```text
src/rhoai_mcp/
├── domains/              # Pure domain-specific modules
│   ├── projects/         # Data Science Project CRUD
│   ├── notebooks/        # Workbench CRUD
│   ├── inference/        # Model serving CRUD
│   ├── pipelines/        # Data Science Pipelines CRUD
│   ├── connections/      # Data connections CRUD
│   ├── storage/          # PVC CRUD
│   ├── training/         # Training Operator domain
│   ├── prompts/          # MCP workflow prompts
│   └── registry.py       # Domain plugin registry
│
└── composites/           # Cross-cutting composite tools
    ├── cluster/          # Cluster-wide summaries and exploration
    ├── training/         # Training workflow orchestration
    ├── meta/             # Tool discovery and guidance
    └── registry.py       # Composite plugin registry
```

### Domains vs Composites

**Domains** (`src/rhoai_mcp/domains/`):
- Pure CRUD operations on specific resource types
- Self-contained modules with clients, models, and tools
- No cross-domain imports within tools
- Example: `create_workbench`, `list_training_jobs`, `delete_model`

**Composites** (`src/rhoai_mcp/composites/`):
- Cross-cutting tools that orchestrate multiple domains
- Designed for AI agent efficiency (fewer tool calls)
- Import from multiple domains
- Example: `prepare_training`, `explore_cluster`, `diagnose_resource`

### Dependency Flow

```text
composites/ ──imports──> domains/
     │                      │
     └──imports──> utils/   │
                   models/ <─┘
```

**Important**: One-way dependency: `composites/` imports from `domains/`, never the reverse.

## Domain-Based Plugin Architecture

Each domain is a self-contained module in `src/rhoai_mcp/domains/` with:

```text
domains/<name>/
├── __init__.py
├── client.py      # K8s resource operations
├── tools.py       # MCP tool implementations
├── models.py      # Pydantic models
├── crds.py        # CRD definitions (if applicable)
├── resources.py   # MCP resources (if applicable)
└── prompts.py     # MCP prompts (if applicable)
```

Domains are registered via the plugin system in `domains/registry.py`. Each plugin class:
1. Inherits from `BasePlugin`
2. Provides metadata via `PluginMetadata`
3. Implements `@hookimpl` decorated methods for registration

Composite plugins follow the same pattern and are registered in `composites/registry.py`.

### Available Hooks

| Hook | Purpose |
| ---- | ------- |
| `rhoai_get_plugin_metadata` | Return plugin metadata |
| `rhoai_register_tools` | Register MCP tools |
| `rhoai_register_resources` | Register MCP resources |
| `rhoai_register_prompts` | Register MCP prompts |
| `rhoai_get_crd_definitions` | Return CRD definitions |
| `rhoai_health_check` | Check plugin health |

## Authentication

For how the two token-validation modes (`jwt` and `token-review`) map onto the
MCP spec's authorization pathways — including why TokenReview is the
OpenShift-native equivalent of RFC 7662 Token Introspection — see
[docs/auth.md](auth.md).

### OIDC Auth Strategies

When OIDC is enabled (`RHOAI_MCP_OIDC_ENABLED=true`), the server validates each request's Bearer token and then uses one of two strategies to authenticate Kubernetes API calls on behalf of the user:

| Strategy | Config Value | How It Works | When to Use |
|----------|-------------|--------------|-------------|
| **User-Token** | `user-token` (default) | Forwards the caller's bearer token directly to the K8s API | OpenShift with opaque OAuth tokens (`token-review` mode) |
| **Impersonation** | `impersonation` | Uses the SA's credentials with `Impersonate-User`/`Impersonate-Group` headers | External IdP JWTs that K8s doesn't natively trust |

Set via `RHOAI_MCP_OIDC_KUBE_AUTH_STRATEGY`.

**User-Token strategy** (default): The middleware validates the token (via TokenReview or JWKS), then stores it in `UserContext`. When a tool handler accesses `server.k8s`, the server creates a K8s client authenticated with the user's own token. The SA only needs permissions for `tokenreviews`, `subjectaccessreviews`, and `users.user.openshift.io` — no impersonation privileges required.

**Impersonation strategy**: The middleware validates the token, extracts the user's identity (username, groups), and stores them in `UserContext`. The token is retained in `UserContext` (wrapped in `SecretStr`) but is not used for Kubernetes API authentication. When a tool handler accesses `server.k8s`, the server creates a K8s client using the SA's credentials with `Impersonate-User` and `Impersonate-Group` headers. This requires the SA to have the `impersonate` verb on `users`, `groups`, and `serviceaccounts`.

### MCP Spec Compliance

The MCP authorization specification (2025-06-18) prohibits token pass-through as an anti-pattern, citing confused-deputy risks where an MCP server forwards an audience-bound token to an unrelated upstream API.

The `user-token` strategy does not violate the spec's intent because the `openshift-oidc` deployment uses **opaque OpenShift OAuth tokens** (validated via `token-review` mode), not audience-bound JWTs. These tokens are natively issued for the OpenShift cluster — the K8s API server is the token's native audience, not an unrelated third-party service. There is no confused-deputy risk: the MCP server is part of the cluster's infrastructure forwarding a K8s credential to the K8s API.

For **JWT mode** with audience-bound tokens, user-token pass-through is a spec violation. The config validation enforces this unconditionally: `oidc_kube_auth_strategy=user-token` combined with `oidc_token_mode=jwt` raises a `ValueError` at startup, requiring the `impersonation` strategy instead.

### Per-Message Token Extraction

For HTTP transports (streamable-http — the primary transport — and SSE, which is legacy), the server prefers the token from the per-message request headers (`ctx.request_context.request.headers` on the mcp 2.x `ServerRequestContext` — the runner maps the POST's Starlette Request onto it) over the session-level `UserContext.token`. This handles token refresh mid-session: if the client obtains a new token and sends it on subsequent POSTs, the new token is used automatically without tearing down the connection.

### RBAC Filtering

Regardless of the auth strategy, the `RBACChecker` uses the SA's own credentials to issue `SubjectAccessReview` calls. This determines which MCP tools the user is allowed to see and call. The SA needs `create subjectaccessreviews` permission for this — no impersonation required.

### Session and Process State

The server keeps no state keyed by MCP session. The full inventory (RHAI-14634 audit):

| State | Scope | Lifetime | Notes |
|---|---|---|---|
| `UserContext` (contextvar) | per request | request | Set by `OIDCAuthMiddleware`, reset after each request |
| Per-message request data | per message | message | `ctx.request_context.request` — the POST's headers, including `Authorization` |
| K8s clients | per call (user-scoped) or per process (SA-backed), by kind | call (user-scoped) / process (SA-backed) | `get_k8s(ctx)` builds user-scoped clients per call (user-token strategy) or impersonated clients; `get_shared_k8s()` is the SA-backed shared client |
| `PortForwardManager` | per process | app shutdown (HTTP) / process end (stdio) | Ref-counted singleton; port-forwards to in-cluster services when running outside the cluster. A session ending never closes a forward another session shares (`tests/test_server_lifespan.py`) |
| Planner local client | per process | process | Built once at the first planner tool call (including the model-catalog sync); not mutated after initialization |
| Registry/inference discovery cache | per process | process | Caches cluster-level discovery (API type, URL) — never user data |
| MCP session manager | per process (SDK-owned) | process (in-memory) | Holds sessions in stateful Streamable HTTP; `stateless_http=True` (the MCP SDK's flag, exposed as `RHOAI_MCP_STATELESS_HTTP`) runs without server-side sessions |

**Session lifespans carry no teardown responsibility.** The per-session lifespan body only logs (plus
port-forward cleanup in stdio mode, where one session spans the whole process). For HTTP
transports, cleanup is attached to the ASGI app lifespan (uvicorn shutdown), not to client
sessions — a client disconnecting never tears down shared process state.

**Stateless-protocol implications:** in stateless operation every request carries its own
credentials and no server-side affinity is required — any replica behind plain round-robin
can answer any request (no state is keyed by MCP session, per the story 4.1 audit; end-to-end
round-robin validation through the gateway is tracked in
[RHAI-14636](https://redhat.atlassian.net/browse/RHAI-14636), story 4.3). The default
Streamable HTTP mode is stateful: sessions live in memory, so a client whose requests reach
a different replica fails. Round-robin balancing therefore requires sticky routing in the
default mode; setting `RHOAI_MCP_STATELESS_HTTP=true`
([RHAI-59232](https://redhat.atlassian.net/browse/RHAI-59232)) enables the SDK's stateless
mode, which needs no server-side sessions. **Behind the MCP Gateway, stateless mode is
required, not optional**: the gateway's broker imports backend catalogs with session-less
requests, which stateful backends reject (`Missing session ID`) — without
`RHOAI_MCP_STATELESS_HTTP=true`, the server's tools are invisible through the gateway on
every client route (verified 2026-12-07, [RHAI-14636](https://redhat.atlassian.net/browse/RHAI-14636)).
One requirement applies to multi-replica
deployments either way: workflow tokens are signed with `RHOAI_MCP_WORKFLOW_HMAC_SECRET`,
which defaults to a per-process random value — every replica must share the same secret, or
a token issued by one replica fails verification on another regardless of session mode (see
the README's Workflow Tokens section).

## Composite Workflow Tools

These high-level tools combine multiple operations to reduce tool call round-trips for AI agents.
All composite tools are located in `src/rhoai_mcp/composites/`.

### `prepare_training()` - Training Pre-flight

**Location:** `src/rhoai_mcp/composites/training/planning.py`

**Purpose:** Combines resource estimation, prerequisite checking, config validation, and optional storage creation.

**Implementation notes:**
- Uses `_estimate_resources_internal()` helper for resource estimation
- Runtime auto-selection picks the first available if none specified
- Storage creation uses `create_training_pvc()` from the storage module
- Returns `suggested_train_params` that can be passed directly to `train()`

**Adding new prerequisites:**
Add checks between the runtime validation and storage handling sections. Follow the pattern:
```python
try:
    # Check something
    if check_fails:
        issues.append("Description of issue")
        prereq_passed = False
except Exception as e:
    issues.append(f"Failed to check: {e}")
    prereq_passed = False
```

### `explore_cluster()` - Cluster Overview

**Location:** `src/rhoai_mcp/composites/cluster/tools.py`

**Purpose:** Complete cluster exploration with all projects and resource summaries in one call.

**Implementation notes:**
- Uses `ClusterClient.get_cluster_resources()` for GPU info
- Iterates projects and extracts `resource_summary` from Project model
- Health checks are simple heuristics (e.g., "all workbenches stopped")

**Adding new health checks:**
Add them in the `if include_health:` block:
```python
if include_health:
    proj_issues = []
    # Add your check here
    if some_condition:
        proj_issues.append("Issue description")
```

### `diagnose_resource()` - Resource Diagnostics

**Location:** `src/rhoai_mcp/composites/cluster/tools.py`

**Purpose:** Comprehensive diagnostics for any resource type.

**Implementation notes:**
- Uses dispatcher pattern to route to type-specific `_diagnose_*` functions
- Type names are normalized to lowercase for flexible matching
- Each helper follows the same structure: get resource, extract info, detect issues

**Adding a new resource type:**
1. Create `_diagnose_<type>(server, name, namespace) -> dict` function
2. Add routing in the main function:
   ```python
   elif resource_type in ("newtype", "alias"):
       result.update(_diagnose_newtype(server, name, namespace))
   ```

### `prepare_model_deployment()` - Deployment Pre-flight

**Location:** `src/rhoai_mcp/domains/inference/tools.py`

**Purpose:** Pre-flight preparation for model deployment with runtime discovery and resource estimation.

**Implementation notes:**
- `_estimate_model_info()` parses model ID to extract parameter count using regex patterns
- Runtime compatibility checks `model_format` against `supported_formats`
- Prefers vLLM/TGIS runtimes for LLMs
- Storage validation for `pvc://` URIs checks if PVC is bound

**Updating model size estimates:**
Modify `MODEL_SIZE_ESTIMATES` dict at the top of the file:
```python
MODEL_SIZE_ESTIMATES = {
    (0, 1): 2,      # < 1B params -> ~2GB
    (1, 3): 6,      # 1-3B params -> ~6GB
    # Add or adjust ranges as needed
}
```

## Generic Resource Tools

**Location:** `src/rhoai_mcp/composites/cluster/tools.py`

These provide a unified interface over domain-specific clients: `get_resource()`, `list_resources()`, `manage_resource()`.

**Implementation notes:**
- Accept multiple type aliases (e.g., "workbench", "notebook" both work)
- Use distinct variable names for each client type to satisfy mypy
- Lifecycle actions route to `_manage_*` helper functions

**Adding a new domain:**
Add type aliases and client calls to each function:
```python
if resource_type in ("newtype", "newtypealias"):
    from rhoai_mcp.domains.newdomain.client import NewClient
    new_client = NewClient(server.k8s)
    # ... rest of implementation
```

## Meta Composites - Tool Discovery

**Location:** `src/rhoai_mcp/composites/meta/`

Helps AI agents discover the right tools for their tasks.

### `suggest_tools()`

**Implementation notes:**
- `INTENT_PATTERNS` list defines keyword patterns and their workflows
- Pattern matching counts keyword occurrences and selects best match
- Falls back to "discovery" category if no patterns match

**Improving intent matching:**
Add more keywords to existing patterns or create new ones:
```python
{
    "patterns": ["keyword1", "keyword2", ...],
    "category": "category_name",
    "workflow": ["tool1", "tool2"],
    "explanation": "How to use these tools...",
}
```

### MCP Resources

`resources.py` exposes static metadata via `@mcp.resource()` decorator:
- `rhoai://tools/categories` - Tool organization
- `rhoai://tools/workflows` - Step-by-step workflow guides

## Unified Training Tool

**Location:** `src/rhoai_mcp/composites/training/unified.py`

Single `training()` tool with `action` parameter that consolidates all training operations.

**Implementation notes:**
- `_VALID_ACTIONS` set defines allowed actions
- Some actions don't require namespace (defined in `no_namespace_actions`)
- Each `_action_*` function implements one action
- `TrainJob` model uses `status == TrainJobStatus.SUSPENDED` for suspension check (no direct `suspended` field)

**Adding a new action:**
1. Add to `_VALID_ACTIONS` set
2. Add to `no_namespace_actions` if namespace not required
3. Create `_action_<name>(server, ...) -> dict[str, Any]` function
4. Add routing in the dispatch section:
   ```python
   elif action == "newaction":
       return _action_newaction(server, namespace, name, ...)
   ```

## Inference Planning Tools

**Location:** `src/rhoai_mcp/domains/inference/tools.py`

Mirror the training domain's planning tools pattern.

| Tool | Purpose |
| ---- | ------- |
| `check_deployment_prerequisites()` | Pre-flight checks |
| `estimate_serving_resources()` | GPU/memory estimation |
| `recommend_serving_runtime()` | Runtime selection |
| `test_model_endpoint()` | Endpoint accessibility |

**Helper functions:**
- `_estimate_model_info()` - Parses model ID for params and format
- `_estimate_serving_resources()` - Calculates GPU/memory needs
- `_generate_deployment_name()` - Creates DNS-safe name from model ID

## Prompts Domain

**Location:** `src/rhoai_mcp/domains/prompts/`

MCP Prompts provide workflow guidance templates that help AI agents through multi-step operations.

### Structure

```text
domains/prompts/
├── __init__.py
├── prompts.py                  # Main registration coordinator
├── training_prompts.py         # Training workflow (3 prompts)
├── exploration_prompts.py      # Cluster exploration (4 prompts)
├── troubleshooting_prompts.py  # Troubleshooting (4 prompts)
├── project_prompts.py          # Project setup (3 prompts)
└── deployment_prompts.py       # Model deployment (4 prompts)
```

### Prompt Registration Pattern

Prompts are registered using the `@mcp.prompt()` decorator:

```python
@mcp.prompt(
    name="train-model",
    description="Guide through fine-tuning a model with LoRA/QLoRA",
)
def train_model(model_id: str, dataset_id: str, namespace: str, method: str = "lora") -> str:
    return f"""I need to fine-tune a model...

**Training Configuration:**
- Model: {model_id}
- Dataset: {dataset_id}

**Please help me complete these steps:**

1. **Check Prerequisites**
   - Use `check_training_prerequisites` to verify...
...
"""
```

### Adding a New Prompt

1. Choose the appropriate prompt file based on category
2. Add a new function with the `@mcp.prompt()` decorator:
   ```python
   @mcp.prompt(
       name="my-prompt",
       description="Short description of what this prompt does",
   )
   def my_prompt(param1: str, param2: str = "default") -> str:
       return f"""Workflow guidance text...

   **Configuration:**
   - Param1: {param1}
   - Param2: {param2}

   **Steps:**
   1. Use `tool_name` to do something
   2. Use `another_tool` to do something else
   ...
   """
   ```
3. Add tests in `tests/domains/prompts/test_<category>_prompts.py`

### Adding a New Prompt Category

1. Create a new file `domains/prompts/<category>_prompts.py`
2. Implement `register_prompts(mcp, server)` function
3. Import and call it from `prompts.py`:
   ```python
   from rhoai_mcp.domains.prompts import new_category_prompts
   new_category_prompts.register_prompts(mcp, server)
   ```
4. Add corresponding test file

### Prompt Best Practices

- **Reference specific tools**: Use backticks around tool names (e.g., `get_training_job`)
- **Provide clear steps**: Number each step and explain what to do
- **Include parameters**: Reference the prompt parameters in the output
- **Handle edge cases**: Mention what to do if something goes wrong
- **Keep focused**: Each prompt should address one workflow

## Workflow Token System

**Location:** `src/rhoai_mcp/utils/workflow_token.py`

Provides stateless, HMAC-signed tokens that enforce ordered multi-step tool execution. Each tool signs its output; the next tool verifies the token before proceeding.

### Core Functions

| Function | Purpose |
| -------- | ------- |
| `sign_step(step, data)` | Encode step name + data + timestamp into a base64 payload with SHA-256 HMAC signature |
| `verify_step(token, expected_step)` | Validate format, signature (constant-time), step name, and TTL; return data or error dict |
| `@workflow_step(requires=..., produces=...)` | Decorator that wires verification and signing into MCP tool functions |

### Token Format

```text
base64url({"step": "...", "data": {...}, "ts": epoch}).hmac_sha256_hex
```

The HMAC secret and TTL are configured via `RHOAIConfig` (`RHOAI_MCP_WORKFLOW_HMAC_SECRET`, `RHOAI_MCP_WORKFLOW_TOKEN_TTL`).

### `@workflow_step` Decorator

Wraps MCP tool functions to handle token flow automatically:

- **`requires`**: Verifies the incoming `workflow_token` kwarg matches the expected step. On success, replaces the raw token string with the verified data dict. On failure, returns an error dict without calling the tool function.
- **`produces`**: Signs the tool's return dict (excluding any existing `workflow_token` key) and adds a `workflow_token` key. Skipped when the return dict contains an `"error"` key.

The decorator preserves `__signature__` so MCPServer generates correct JSON schemas.

### Example Chain

```python
@workflow_step(produces="intent_extracted")
def extract_intent(text: str) -> dict: ...

@workflow_step(requires="intent_extracted", produces="specs_prepared")
def prepare_specs(workflow_token: str, override: str | None = None) -> dict: ...

@workflow_step(requires="specs_prepared")
def deploy(workflow_token: str) -> dict: ...
```

Skipping `prepare_specs` and calling `deploy` directly with `extract_intent`'s token fails because the step name doesn't match.

## Common Patterns

### Lazy Imports
Imports inside functions avoid circular dependencies:
```python
def some_tool():
    from rhoai_mcp.domains.other.client import OtherClient
    # ...
```

### Error Returns
Return error dicts rather than raising exceptions:
```python
if something_wrong:
    return {"error": "Description of what went wrong"}
```

### Confirmation Pattern
Destructive operations require explicit confirmation:
```python
if not confirm:
    return {
        "error": "Deletion not confirmed",
        "message": "Set confirm=True to proceed",
    }
```

### Operation Allowed Check
Check permissions before create/delete:
```python
allowed, reason = server.config.is_operation_allowed("create")
if not allowed:
    return {"error": reason}
```

### Type Hints
Use `dict[str, Any]` for return types when structure varies by code path.

## Testing Patterns

### Mock MCP Fixture
Captures tool registrations for direct testing:
```python
@pytest.fixture
def mock_mcp():
    mock = MagicMock()
    registered_tools = {}

    def capture_tool():
        def decorator(f):
            registered_tools[f.__name__] = f
            return f
        return decorator

    mock.tool = capture_tool
    mock._registered_tools = registered_tools
    return mock
```

### Testing Registered Tools
```python
def test_something(mock_mcp, mock_server):
    register_tools(mock_mcp, mock_server)
    my_tool = mock_mcp._registered_tools["my_tool"]
    result = my_tool(arg1="value")
    assert result["expected_key"] == "expected_value"
```

## Plugin Registration

To add a new domain:

1. Create the domain directory with required files
2. Create a plugin class in `domains/registry.py`:
   ```python
   class NewDomainPlugin(BasePlugin):
       def __init__(self) -> None:
           super().__init__(
               PluginMetadata(
                   name="newdomain",
                   version="1.0.0",
                   description="Description",
                   maintainer="email@example.com",
                   requires_crds=[],
               )
           )

       @hookimpl
       def rhoai_register_tools(self, mcp: MCPServer, server: RHOAIServer) -> None:
           from rhoai_mcp.domains.newdomain.tools import register_tools
           register_tools(mcp, server)

       @hookimpl
       def rhoai_register_resources(self, mcp: MCPServer, server: RHOAIServer) -> None:
           from rhoai_mcp.domains.newdomain.resources import register_resources
           register_resources(mcp, server)

       @hookimpl
       def rhoai_register_prompts(self, mcp: MCPServer, server: RHOAIServer) -> None:
           from rhoai_mcp.domains.newdomain.prompts import register_prompts
           register_prompts(mcp, server)
   ```
3. Add to `get_core_plugins()` list
4. Update test assertions for plugin count in:
   - `tests/test_plugin_manager.py`
   - `tests/integration/test_plugin_discovery.py`

### Hook Registration Order

During server startup, hooks are called in this order:
1. `rhoai_get_plugin_metadata` - Collect plugin metadata
2. `rhoai_register_tools` - Register all MCP tools
3. `rhoai_register_resources` - Register all MCP resources
4. `rhoai_register_prompts` - Register all MCP prompts
5. `rhoai_health_check` - Run health checks (during lifespan)

## Model Registry Domain

**Location:** `src/rhoai_mcp/domains/model_registry/`

The Model Registry domain is unique in that it communicates via REST API rather than Kubernetes CRDs.

### Architecture

```text
domains/model_registry/
├── __init__.py
├── client.py       # HTTP REST client (not K8s client)
├── tools.py        # MCP tool implementations
├── models.py       # Pydantic models
├── errors.py       # Domain-specific exceptions
├── discovery.py    # Auto-discovery of Model Registry service
├── crds.py         # CRD definitions for discovery only
└── benchmarks.py   # Benchmark extraction utilities
```

### Key Differences from Other Domains

| Aspect | Other Domains | Model Registry |
|--------|---------------|----------------|
| **Client** | Uses `K8sClient` for CRDs | Uses `httpx.AsyncClient` for REST |
| **Authentication** | K8s API auth (kubeconfig) | Configurable: none/oauth/token |
| **Discovery** | CRDs are always available | Auto-discovers service location |
| **URL** | K8s API server | Configurable Model Registry URL |

### Auto-Discovery

**Location:** `src/rhoai_mcp/domains/model_registry/discovery.py`

Discovery follows a 4-step fallback chain:

1. **CRD-based**: Query `ModelRegistry` component CRD for `spec.registriesNamespace`
2. **Namespace scan**: Look for services in common namespaces (`rhoai-model-registries`, etc.)
3. **Service matching**: Find services named `model-catalog`, `model-registry`, etc.
4. **Fallback**: Use configured default URL

Port preference (lowest = highest priority):
- **8080**: Direct REST API (no auth overhead)
- **8443**: kube-rbac-proxy (requires OAuth)
- **443**: HTTPS standard

### Authentication

**Location:** `src/rhoai_mcp/domains/model_registry/client.py`

The client supports three authentication modes configured via `RHOAI_MCP_MODEL_REGISTRY_AUTH_MODE`:

| Mode | Implementation |
|------|----------------|
| `none` | No `Authorization` header |
| `oauth` | Extracts token from kubeconfig via `KubeConfigLoader.token` |
| `token` | Uses explicit `RHOAI_MCP_MODEL_REGISTRY_TOKEN` value |

For OAuth mode, the client:
1. Checks if running in-cluster (service account token)
2. If outside cluster, extracts OAuth token from kubeconfig
3. Adds `Authorization: Bearer <token>` header to all requests

### Client Implementation

The `ModelRegistryClient` uses async HTTP:

```python
class ModelRegistryClient:
    async def _get_client(self) -> httpx.AsyncClient:
        headers = self._get_auth_headers()  # Based on auth_mode
        verify = not self._config.model_registry_skip_tls_verify

        self._http_client = httpx.AsyncClient(
            base_url=self._config.model_registry_url,
            timeout=self._config.model_registry_timeout,
            headers=headers,
            verify=verify,
        )
```

### Error Handling

Connection errors for internal K8s URLs when running outside the cluster include helpful guidance:

```python
def _format_connection_error(url: str, error: Exception) -> str:
    if is_dns_error and is_internal_url and not in_cluster:
        return f"""...
To connect, either:
1. Set up port-forwarding:
   kubectl port-forward -n {namespace} svc/{service} 8080:{port}
   Then set: RHOAI_MCP_MODEL_REGISTRY_URL=http://localhost:8080

2. Or configure a direct URL if the service is exposed externally:
   RHOAI_MCP_MODEL_REGISTRY_URL=<external-url>
   RHOAI_MCP_MODEL_REGISTRY_AUTH_MODE=oauth
"""
```

### Health Check

The Model Registry plugin's health check (`domains/registry.py`):

1. If `discovery_mode == AUTO`: Runs discovery at startup
2. Updates `server.config.model_registry_url` with discovered URL
3. Logs discovery source ("crd", "namespace_scan", or "fallback")
4. Returns health status for the plugin system

### Adding New Model Registry Features

1. **New API endpoint**: Add method to `ModelRegistryClient`
2. **New tool**: Add to `tools.py` following existing patterns
3. **Handle auth**: Client automatically adds auth headers based on config
4. **Handle errors**: Use `ModelRegistryError` and `ModelRegistryConnectionError`
