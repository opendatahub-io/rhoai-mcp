"""Tests for gateway read-back and credential identity on cards (RHAI-152088).

Covers the strategy's requirements: each card cycle records the EnMaaS
owner's read-back (payload processor, translation setting, per-model
provider/served model/apiFormat), and the MaaS key identity appears masked —
a canary test asserts the raw value never reaches the card JSON or the
rendered Markdown.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml
from evals.reporting.cli import main
from evals.reporting.deployment_card import DeploymentCard
from evals.reporting.gateway_readback import (
    GatewayReadback,
    key_identities,
    load_readback,
    mask_key,
    render_readback_section,
    validate_readback_covers,
)
from pydantic import ValidationError

from tests.evals.test_skill_comparison import deployment_records

RAW_KEY = "sk-oai-test-canary-0123456789abcdef"

READBACK_YAML = {
    "payload_processor": "Praxis ExtProc",
    "translation_enabled": True,
    "models": {
        "enmaas-opus": {
            "provider": "anthropic",
            "served_model": "claude-opus-4-6",
            "api_format": "messages",
        },
        "enmaas-sol": {"provider": "sol", "served_model": "gpt-5.6-sol", "api_format": "responses"},
        "enmaas-glm": {"provider": "zai", "served_model": "glm-5-3", "api_format": "responses"},
    },
}


class TestMaskKey:
    def test_masked_identity_never_contains_the_value(self) -> None:
        masked = mask_key(RAW_KEY)
        assert RAW_KEY not in masked
        assert masked.startswith("sk-oai-")
        assert masked.endswith("cdef")
        assert "…" in masked

    def test_short_keys_degrade_not_leak(self) -> None:
        masked = mask_key("shortkey")
        assert "shortkey" not in masked
        assert len(masked) <= 4

    @pytest.mark.parametrize("key", ["abcdefghi", "abcdefghij", "abcdefghijk"])
    def test_9_to_11_char_keys_degrade_not_leak(self, key: str) -> None:
        """Keys 9–11 chars would be fully exposed by the 7+4 long-form mask."""
        masked = mask_key(key)
        assert key not in masked
        assert masked.endswith("…")

    def test_12_char_key_uses_long_form(self) -> None:
        key = "abcdefghijkl"
        masked = mask_key(key)
        assert masked == "abcdefg…ijkl"

    def test_empty_is_empty(self) -> None:
        assert mask_key("") == ""


class TestKeyIdentities:
    def test_set_envs_are_masked_unset_envs_absent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TEST_GATEWAY_KEY", RAW_KEY)
        monkeypatch.delenv("TEST_ABSENT_KEY", raising=False)
        identities = key_identities({"TEST_GATEWAY_KEY", "TEST_ABSENT_KEY"})
        assert identities == {"TEST_GATEWAY_KEY": mask_key(RAW_KEY)}
        assert RAW_KEY not in json.dumps(identities)

    def test_no_envs_yields_empty(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("TEST_GATEWAY_KEY", raising=False)
        assert key_identities({"TEST_GATEWAY_KEY"}) == {}


class TestLoadReadback:
    def test_valid_yaml_loads(self, tmp_path: Path) -> None:
        path = tmp_path / "readback.yaml"
        path.write_text(yaml.safe_dump(READBACK_YAML))
        readback = load_readback(path)
        assert readback.payload_processor == "Praxis ExtProc"
        assert readback.translation_enabled is True
        assert readback.models["enmaas-sol"].served_model == "gpt-5.6-sol"

    def test_missing_field_raises(self, tmp_path: Path) -> None:
        data = dict(READBACK_YAML)
        data.pop("translation_enabled")
        path = tmp_path / "readback.yaml"
        path.write_text(yaml.safe_dump(data))
        with pytest.raises(ValidationError):
            load_readback(path)

    def test_extra_field_rejected(self, tmp_path: Path) -> None:
        data = {**READBACK_YAML, "unknown": "x"}
        path = tmp_path / "readback.yaml"
        path.write_text(yaml.safe_dump(data))
        with pytest.raises(ValidationError):
            load_readback(path)


class TestRenderReadbackSection:
    def test_model_rows_are_sorted(self) -> None:
        readback = GatewayReadback.model_validate(READBACK_YAML)
        lines = render_readback_section(readback)
        model_rows = [row for row in lines if row.startswith("| enmaas-")]
        ids = [r.split(" | ")[0].lstrip("| ").strip() for r in model_rows]
        assert ids == sorted(ids)


class TestValidateReadbackCovers:
    def test_complete_passes(self) -> None:
        readback = GatewayReadback.model_validate(READBACK_YAML)
        validate_readback_covers(readback, {"enmaas-opus", "enmaas-sol", "enmaas-glm"})

    def test_missing_model_raises(self) -> None:
        readback = GatewayReadback.model_validate(READBACK_YAML)
        with pytest.raises(ValueError, match="enmaas-deepseek"):
            validate_readback_covers(readback, {"enmaas-deepseek"} | set(readback.models))


class TestCardIntegration:
    def _build_card(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        readback_path: Path | None,
        *,
        set_key: bool = True,
    ) -> tuple[DeploymentCard, Path, Path]:
        rows = deployment_records()
        history = tmp_path / "history.jsonl"
        history.write_text("\n".join(json.dumps(asdict(row)) for row in rows))
        if set_key:
            monkeypatch.setenv("ENMAAS_KEY", RAW_KEY)
        common = [
            "compare",
            "--skill",
            "navigator-deploy",
            "--file",
            str(history),
            "--card",
        ]
        for run_id in sorted({row.run_id for row in rows}):
            common.extend(["--run-id", run_id])
        if readback_path is not None:
            common.extend(["--readback", str(readback_path)])
        card_path, markdown_path = (tmp_path / name for name in ("card.json", "card.md"))
        main([*common, "--format", "json", "--output", str(card_path)])
        main([*common, "--format", "markdown", "--output", str(markdown_path)])
        return DeploymentCard.model_validate_json(card_path.read_bytes()), card_path, markdown_path

    def test_readback_and_identity_land_on_the_card(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        readback_file = tmp_path / "readback.yaml"
        readback_file.write_text(yaml.safe_dump(READBACK_YAML))
        card, card_path, markdown_path = self._build_card(tmp_path, monkeypatch, readback_file)

        assert card.gateway_readback is not None
        assert card.gateway_readback.payload_processor == "Praxis ExtProc"
        assert card.key_identities == {"ENMAAS_KEY": mask_key(RAW_KEY)}
        markdown = markdown_path.read_text()
        assert "## Gateway read-back" in markdown
        assert "claude-opus-4-6" in markdown
        assert "MaaS key identity" in markdown
        assert "values never recorded" in markdown

        # render roundtrip: markdown regenerates from JSON with zero diff
        regenerated = tmp_path / "regen.md"
        main(["render-card", str(card_path), "--output", str(regenerated)])
        assert markdown_path.read_bytes() == regenerated.read_bytes()

    def test_canary_raw_key_never_appears_in_card_outputs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        readback_file = tmp_path / "readback.yaml"
        readback_file.write_text(yaml.safe_dump(READBACK_YAML))
        _, card_path, markdown_path = self._build_card(tmp_path, monkeypatch, readback_file)

        assert RAW_KEY not in card_path.read_text()
        assert RAW_KEY not in markdown_path.read_text()

    def test_incomplete_readback_is_rejected(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        data = {k: v for k, v in READBACK_YAML.items() if k != "models"}
        data["models"] = {"enmaas-opus": READBACK_YAML["models"]["enmaas-opus"]}
        readback_file = tmp_path / "readback.yaml"
        readback_file.write_text(yaml.safe_dump(data))

        rows = deployment_records()
        history = tmp_path / "history.jsonl"
        history.write_text("\n".join(json.dumps(asdict(row)) for row in rows))
        common = [
            "compare",
            "--skill",
            "navigator-deploy",
            "--file",
            str(history),
            "--card",
            "--readback",
            str(readback_file),
        ]
        for run_id in sorted({row.run_id for row in rows}):
            common.extend(["--run-id", run_id])
        with pytest.raises(SystemExit) as excinfo:
            main(common + ["--format", "json"])
        assert excinfo.value.code == 2
        assert "missing entries" in capsys.readouterr().err

    def test_malformed_readback_yaml_exits_cleanly(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """ValidationError from a bad readback schema must produce parser.error, not a traceback."""
        bad = dict(READBACK_YAML)
        bad.pop("translation_enabled")
        readback_file = tmp_path / "readback.yaml"
        readback_file.write_text(yaml.safe_dump(bad))

        rows = deployment_records()
        history = tmp_path / "history.jsonl"
        history.write_text("\n".join(json.dumps(asdict(row)) for row in rows))
        common = [
            "compare",
            "--skill",
            "navigator-deploy",
            "--file",
            str(history),
            "--card",
            "--readback",
            str(readback_file),
        ]
        for run_id in sorted({row.run_id for row in rows}):
            common.extend(["--run-id", run_id])
        with pytest.raises(SystemExit) as excinfo:
            main(common + ["--format", "json"])
        assert excinfo.value.code == 2
        err = capsys.readouterr().err
        assert "translation_enabled" in err
        assert "Traceback" not in err

    def test_no_readback_yields_none_and_unavailable_identity_line(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("ENMAAS_KEY", raising=False)
        card, _, markdown_path = self._build_card(tmp_path, monkeypatch, None, set_key=False)
        assert card.gateway_readback is None
        assert card.key_identities == {}
        assert "unavailable" in markdown_path.read_text()
