# Client Compatibility Matrix

**Story:** [RHAI-14644](https://redhat.atlassian.net/browse/RHAI-14644) · **Server:** rhoai-mcp on mcp 2.3.0 (protocol 2026-07-28)
· **Verified:** 2026-12-08, live against the v2 server (direct and through the MCP Gateway)

This document states which MCP clients work with rhoai-mcp — both directly and through
the **MCP Gateway** — what protocol version each negotiates, and the one gateway behavior
that decides which clients see the server's tools there.

---

## The protocol-era summary

rhoai-mcp's SDK (mcp 2.3.0) speaks protocol **2026-07-28** natively. The protocol
specification also defines 2025-era revisions (2025-03-26, 2025-06-18, 2025-11-25), and
the SDK's negotiation handles both:

- **Direct-to-server**: the server negotiates down to a 2025-era client's version and
  serves the full tool catalog — verified: a raw JSON-RPC client initializing with
  `2025-06-18` gets 103 tools (the full catalog including resource templates), with the
  session's `protocolVersion` echoing the client's 2025 revision.
- **Through the MCP Gateway**: the gateway's broker partitions tools by the upstream's
  advertised protocol family. Because mcp 2.3.0 advertises only 2026-07-28, its tools are
  served exclusively on the gateway's stateless (2026) route. A 2025-era client through
  the gateway sees only the broker's two meta-tools; a 2026-era client gets the full
  catalog (RHAI-14636, verified 2026-12-07). **This is the gateway's protocol partition,
  not a server limitation.**

The practical rule: all clients work direct-to-server; clients that connect through the
MCP Gateway must speak the 2026 protocol to see the server's tools.

## The matrix

| Client | Transports | Protocol version | Direct | Gateway | Notes |
|---|---|---|---|---|---|
| **Claude Code** | stdio, streamable-http | 2026-07-28 | ✅ | ✅ | Uses the mcp SDK client; auto-negotiates via `server/discover` |
| **Claude Desktop** | stdio | 2026-07-28 | ✅ | n/a (stdio only) | Same SDK lineage as Claude Code |
| **VS Code (Copilot Chat)** | stdio, streamable-http, SSE | varies by VS Code version | ✅ | ⚠️ (1) | Supports streamable-http; verify the client's protocol version if using the gateway path |
| **GitHub.com Copilot (cloud agent)** | stdio, HTTP | varies | ✅ | ⚠️ (1) | Static headers or `COPILOT_MCP_*` secrets |
| **Codex (OpenAI)** | HTTP | 2025-11-25 (2) | ✅ | ❌ (3) | Client configuration: the [Codex section of the README](../README.md#codex) |
| **Python SDK (mcp 2.3.0)** | all | 2026-07-28 | ✅ | ✅ | The fastmcp/mcp SDK client auto-negotiates via `server/discover` |
| **Raw JSON-RPC** | any | any | ✅ | ⚠️ (3) | The smoke-lane client; direct works at any protocol era, the gateway needs 2026-era headers and `_meta` |

**Notes:**

1. VS Code and GitHub.com Copilot's MCP clients may still initialize at a 2025-era
   protocol version depending on the client version — if the tools/list through the
   gateway shows only `discover_tools` and `select_tools` (the broker's meta-tools),
   the client is on the 2025 route. Upgrade the client or connect direct.
2. Codex's MCP client was verified at the 2025-11-25 revision (the pre-migration
   baseline). Direct-to-server it negotiates down and sees the full catalog.
3. 2025-era clients through the gateway see only the broker's meta-tools (`discover_tools`,
   `select_tools`) — the F1 finding (RHAI-14636, verified 2026-12-07). This is the
   gateway's protocol partition, not a rhoai-mcp limitation.

## Transport-specific notes

- **stdio** — the default for local development; no protocol partition applies.
- **streamable-http** — the primary deployed transport. Supports both stateful (default,
  sessions in memory, sticky routing required behind round-robin) and stateless
  (`RHOAI_MCP_STATELESS_HTTP=true`, required behind the MCP Gateway — the broker imports
  catalogs with session-less requests, which stateful backends reject).
- **SSE** — legacy; supported but deprecated (RHAI-14635). New deployments should select
  streamable-http.

## What changed from v1

- The v1 server (mcp 1.29.x) spoke 2025-era protocol only — all clients negotiated
  2025 and the gateway's protocol partition was invisible (both routes showed the same
  tools).
- The v2 server (mcp 2.3.0) speaks 2026-07-28 natively. Direct-to-server, the SDK
  negotiates down for 2025 clients transparently — no client change needed. Through the
  gateway, the 2026-only advertisement puts the server's tools on the stateless route only.
- The SSE transport remains functional but is marked legacy; streamable-http is primary.
