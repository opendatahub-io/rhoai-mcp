#!/usr/bin/env python3
"""Dump raw Model Catalog REST API responses for field inventory.

Usage:
  # Via cluster discovery (port-forward on h7u3p2 etc.)
  python scripts/dump_catalog_fields.py --out fpj-dev-notes/navigator/model-catalog/evidence

  # Against an explicit URL (VPN/internal API)
  python scripts/dump_catalog_fields.py --url https://model-catalog.example.com --out evidence/

Reuses the product's discovery/auth plumbing (RHOAIConfig,
ModelRegistryDiscovery, build_auth_headers, get_tls_verify) but
bypasses the lossy Pydantic parsing — writes pretty-printed JSON.

Story: RHAI-150848. Evidence consumed by catalog-field-inventory.md.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from urllib.parse import quote

import httpx2

# Ensure src/ is importable when run as `python scripts/...`
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


async def main() -> None:
    ap = argparse.ArgumentParser(description="Dump raw Model Catalog API responses")
    ap.add_argument("--url", default=None, help="Explicit base URL (skips discovery)")
    ap.add_argument("--out", default="evidence", help="Output directory for JSON dumps")
    ap.add_argument("--sample", type=int, default=5, help="Number of models to sample for artifact dumps")
    ap.add_argument("--pages", type=int, default=2, help="Number of /models pages to fetch")
    ap.add_argument("--page-size", type=int, default=20, help="pageSize per request")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve base URL and auth
    if args.url:
        base_url = args.url.rstrip("/")
        from rhoai_mcp.config import RHOAIConfig

        config = RHOAIConfig()
        # For explicit URL, use config auth helpers normally
        from rhoai_mcp.domains.model_registry.auth import build_auth_headers, get_tls_verify

        headers = build_auth_headers(config, requires_auth_override=False)
        verify = get_tls_verify(config, base_url)
        requires_auth = False
        discovery_info = f"explicit URL: {base_url}"
    else:
        from rhoai_mcp.config import RHOAIConfig
        from rhoai_mcp.domains.model_registry.auth import build_auth_headers, get_tls_verify
        from rhoai_mcp.domains.model_registry.discovery import (
            ModelRegistryDiscovery,
            probe_api_type,
        )
        from rhoai_mcp.clients.base import K8sClient  # type: ignore[import]

        config = RHOAIConfig()
        k8s = K8sClient(config)

        # Discover
        print("Discovering Model Catalog service...", file=sys.stderr)
        discovery = ModelRegistryDiscovery(k8s)
        result = await discovery.discover_with_port_forward(fallback_url=config.model_registry_url)
        if not result:
            print("ERROR: Discovery failed and no fallback URL produced a result.", file=sys.stderr)
            print(f"  fallback_url was: {config.model_registry_url}", file=sys.stderr)
            sys.exit(2)

        base_url = result.url
        requires_auth = result.requires_auth
        discovery_info = str(result)
        print(f"Discovered: {discovery_info}", file=sys.stderr)
        print(f"  base_url={base_url} requires_auth={requires_auth}", file=sys.stderr)

        api_type = await probe_api_type(base_url, config, requires_auth)
        print(f"  probe_api_type={api_type}", file=sys.stderr)
        if api_type == "unknown":
            print("WARNING: Could not confirm model_catalog API at this URL — will still try.", file=sys.stderr)
        elif api_type != "model_catalog":
            print(f"WARNING: Detected api_type={api_type}, not model_catalog — results may differ.", file=sys.stderr)

        headers = build_auth_headers(config, requires_auth_override=requires_auth)
        verify = get_tls_verify(config, base_url)

    # Write discovery metadata
    meta = {
        "base_url": base_url,
        "discovery": discovery_info,
        "requires_auth": requires_auth if "requires_auth" in dir() else False,
        "sample": args.sample,
        "pages": args.pages,
        "page_size": args.page_size,
    }
    (out_dir / "_discovery.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {out_dir / '_discovery.json'}", file=sys.stderr)

    async with httpx2.AsyncClient(
        base_url=base_url, headers=headers, verify=verify, timeout=30
    ) as client:

        # 1. GET /sources
        print("Fetching /api/model_catalog/v1alpha1/sources ...", file=sys.stderr)
        try:
            resp = await client.get("/api/model_catalog/v1alpha1/sources")
            resp.raise_for_status()
            data = resp.json()
            (out_dir / "sources.json").write_text(json.dumps(data, indent=2) + "\n")
            print(f"  -> {out_dir / 'sources.json'} status={resp.status_code}", file=sys.stderr)
            sources = data.get("sources", data.get("items", []))
        except Exception as e:
            print(f"  FAILED: {e}", file=sys.stderr)
            sources = []
            # Still write what we got if possible

        # 2. GET /models (paginated)
        all_models: list[dict] = []
        next_token: str | None = None
        for page_idx in range(args.pages):
            print(
                f"Fetching /api/model_catalog/v1alpha1/models page {page_idx + 1} (pageSize={args.page_size}) ...",
                file=sys.stderr,
            )
            try:
                params: dict[str, str | int] = {"pageSize": args.page_size}
                if next_token:
                    params["nextPageToken"] = next_token
                resp = await client.get("/api/model_catalog/v1alpha1/models", params=params)
                resp.raise_for_status()
                data = resp.json()
                models_page = data.get("models", data.get("items", []))
                print(f"  -> {len(models_page)} models, nextPageToken={data.get('nextPageToken')!r}", file=sys.stderr)
                # Save raw page
                (out_dir / f"models-page{page_idx + 1}.json").write_text(
                    json.dumps(data, indent=2) + "\n"
                )
                all_models.extend(models_page)
                next_token = data.get("nextPageToken") or None
                if not next_token:
                    print("  (last page)", file=sys.stderr)
                    break
            except Exception as e:
                print(f"  FAILED: {e}", file=sys.stderr)
                break

        print(f"Total models collected: {len(all_models)}", file=sys.stderr)

        # 3. Sample models for per-model file + artifacts
        sample = all_models[: args.sample]
        sample_ids: list[str] = []
        for m in sample:
            name = m.get("name", "unknown")
            source_id = m.get("sourceId", m.get("source_id", ""))
            source_label = m.get("sourceLabel", m.get("source_label", ""))
            # Use source id or first label for artifacts endpoint
            source_for_artifacts = source_id or source_label or "unknown"
            safe_name = name.replace("/", "_").replace(":", "_")
            sample_ids.append(f"{source_for_artifacts}/{name}")

            # Per-model raw file (model already in page, but save individually for evidence)
            (out_dir / f"model-{safe_name}.json").write_text(json.dumps(m, indent=2) + "\n")
            print(f"  wrote model {name}", file=sys.stderr)

            # Artifacts (paginated — the planner client uses pageSize=200; without
            # it the API may truncate and we would silently miss perf artifacts)
            try:
                enc_source = quote(source_for_artifacts, safe="")
                enc_name = quote(name, safe="")
                url = f"/api/model_catalog/v1alpha1/sources/{enc_source}/models/{enc_name}/artifacts"
                print(f"  fetching artifacts for {source_for_artifacts}/{name} ...", file=sys.stderr)
                all_artifacts: list[dict] = []
                art_pages: list[dict] = []
                next_art_token: str | None = None
                while True:
                    art_params: dict[str, str | int] = {"pageSize": 200}
                    if next_art_token:
                        art_params["nextPageToken"] = next_art_token
                    resp = await client.get(url, params=art_params)
                    if resp.status_code == 404:
                        print(f"    404 (no artifacts)", file=sys.stderr)
                        (out_dir / f"artifacts-{safe_name}.json").write_text(
                            json.dumps({"error": "404", "source": source_for_artifacts, "name": name}, indent=2) + "\n"
                        )
                        resp = None
                        break
                    resp.raise_for_status()
                    data = resp.json()
                    art_pages.append(data)
                    all_artifacts.extend(data.get("artifacts", data.get("items", [])))
                    next_art_token = data.get("nextPageToken") or None
                    if not next_art_token:
                        break
                if resp is not None:
                    # Save combined raw pages (with all nextPageTokens) plus flattened list
                    (out_dir / f"artifacts-{safe_name}.json").write_text(
                        json.dumps({"pages": art_pages, "total": len(all_artifacts)}, indent=2) + "\n"
                    )
                    print(f"    -> {len(all_artifacts)} artifacts ({len(art_pages)} page(s))", file=sys.stderr)
            except Exception as e:
                print(f"    FAILED: {e}", file=sys.stderr)

        # 4. Probe GET /models/{id} existence
        if sample:
            probe_candidates = [sample[0].get("name", ""), sample[0].get("id", "")]
            for cand in probe_candidates:
                if not cand:
                    continue
                enc = quote(cand, safe="")
                for path in [
                    f"/api/model_catalog/v1alpha1/models/{enc}",
                    f"/api/model_catalog/v1alpha1/models/{quote(sample[0].get('name',''), safe='')}",
                ]:
                    print(f"Probing {path} ...", file=sys.stderr)
                    try:
                        resp = await client.get(path)
                        print(f"  -> status={resp.status_code}", file=sys.stderr)
                        break
                    except Exception as e:
                        print(f"  -> error: {e}", file=sys.stderr)
                break

        # Write sample manifest
        manifest = {
            "discovery": meta,
            "sampled": sample_ids,
            "total_models": len(all_models),
            "sources_count": len(sources) if "sources" in dir() else 0,
        }
        (out_dir / "_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"Wrote {out_dir / '_manifest.json'}", file=sys.stderr)
        print("Done.", file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main())
