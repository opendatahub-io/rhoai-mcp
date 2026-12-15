"""Gateway read-back and credential identity for evaluation cards (RHAI-152088).

The Evaluation-Card strategy (RHAISTRAT-2993) requires each card cycle to
record an EnMaaS-owner read-back — payload processor, translation setting and
each model's provider, target model and ``apiFormat`` — so gateway behaviour
distorting a row cannot be blamed on the model silently. The read-back is an
owner-provided handover artifact (YAML), ingested verbatim by the card
builders, never inferred.

Credential identity follows the strategy's rule: cards record the *identity*
of the MaaS key, never its value. Identity is a masked form (first characters
and last four), computed from the environment at card build time and
canary-tested to never appear in serialized or rendered output.

Card reproducibility note: ``GatewayReadback`` is part of the card JSON
(schema-validated with the rest of the card), so the read-back travels with
the artifact rather than living in a side channel.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

_STRICT = ConfigDict(extra="forbid", strict=True)


class ModelReadback(BaseModel):
    """One model's entry in the EnMaaS owner's read-back."""

    model_config = _STRICT

    provider: str = Field(min_length=1, description="Serving provider behind the gateway")
    served_model: str = Field(min_length=1, description="Target model the gateway routes to")
    api_format: str = Field(min_length=1, description="Wire apiFormat the gateway serves")


class GatewayReadback(BaseModel):
    """A card cycle's EnMaaS owner read-back, ingested verbatim."""

    model_config = _STRICT

    payload_processor: str = Field(
        min_length=1, description="Tenant dataplane (e.g. Praxis ExtProc)"
    )
    translation_enabled: bool = Field(description="apiTranslation setting for the eval tenant")
    models: dict[str, ModelReadback] = Field(
        min_length=1, description="Per evaluated model id: provider, served_model, api_format"
    )


def load_readback(path: Path) -> GatewayReadback:
    """Load and validate the owner-provided read-back artifact."""
    data: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    return GatewayReadback.model_validate(data)


def validate_readback_covers(readback: GatewayReadback, model_ids: set[str]) -> None:
    """Raise unless the read-back has an entry for every model on the card."""
    missing = sorted(model_ids - set(readback.models))
    if missing:
        raise ValueError(
            f"gateway read-back is missing entries for card models: {', '.join(missing)}"
        )


def mask_key(value: str) -> str:
    """Masked identity of a credential: head…tail, never the value.

    Short keys degrade to an even shorter mask rather than leaking more of
    the value: for a key shorter than the window, only the first two
    characters are kept.
    """
    value = value.strip()
    if not value:
        return ""
    if len(value) <= 11:  # prefix(7) + suffix(4) would expose the full key
        return f"{value[:2]}…"
    return f"{value[:7]}…{value[-4:]}"


def key_identities(api_key_envs: set[str]) -> dict[str, str]:
    """Masked identities for the credential env vars used by the roster.

    Only variables that are set appear; unset ones stay absent (the strategy:
    missing is unavailable, never faked). The returned mapping is keyed by
    env-var name and safe to embed in a card.
    """
    import os

    identities: dict[str, str] = {}
    for env in sorted(api_key_envs):
        value = os.environ.get(env, "")
        if value:
            identities[env] = mask_key(value)
    return identities


def render_readback_section(readback: GatewayReadback) -> list[str]:
    """Markdown lines for the gateway read-back section of a card."""
    lines = [
        "## Gateway read-back",
        "",
        f"Payload processor: {readback.payload_processor}. "
        f"apiTranslation: {'enabled' if readback.translation_enabled else 'disabled'}.",
        "",
        "| Model | Provider | Served model | apiFormat |",
        "| --- | --- | --- | --- |",
    ]
    for model_id, entry in sorted(readback.models.items()):
        lines.append(
            f"| {model_id} | {entry.provider} | {entry.served_model} | {entry.api_format} |"
        )
    return lines


def render_key_identity_line(identities: dict[str, str]) -> str:
    """One-line summary of credential identities (masked, never values)."""
    if not identities:
        return "MaaS key identity: unavailable (no credentials in the build environment)."
    parts = [f"{env}={identity}" for env, identity in identities.items()]
    return f"MaaS key identity: {', '.join(parts)} (values never recorded)."
