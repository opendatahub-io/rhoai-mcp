"""Tests for GoogleJudgeLLM client initialization branches."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


class TestEnMaaSJudge:
    @patch("evals.providers.judge.OpenAIJudgeLLM")
    def test_default_judge_uses_glm_low_on_enmaas(
        self, mock_judge: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from evals.providers import create_judge_llm
        from evals.skills.config import SkillEvalConfig

        monkeypatch.setenv("ENMAAS_KEY", "gateway-key")
        config = SkillEvalConfig(_env_file=None, _env_prefix="RHOAI_TEST_")
        create_judge_llm(config)
        mock_judge.assert_called_once_with(
            model_name="rits/zai-org/glm-5-3",
            api_key="gateway-key",
            base_url="https://api.enmaas.devshift.net/v1",
            reasoning_effort="low",
        )

    @pytest.mark.parametrize(
        ("model", "effort", "expected"),
        [
            ("rits/zai-org/glm-5-3", None, "low"),
            ("rits/zai-org/glm-5-3", "high", "high"),
            ("rits/zai-org/glm-5-3", "", None),
            ("rits/deepseek-ai/DeepSeek-V4.1-Flash-1017", None, None),
        ],
    )
    def test_effort_depends_on_model_and_can_be_overridden(
        self, model: str, effort: str | None, expected: str | None
    ) -> None:
        from evals.skills.config import SkillEvalConfig

        config = SkillEvalConfig(
            _env_file=None,
            _env_prefix="RHOAI_TEST_",
            eval_model=model,
            eval_reasoning_effort=effort,
        )
        assert config.judge_reasoning_effort == expected

    @patch("evals.providers.judge.OpenAIJudgeLLM")
    def test_enmaas_uses_gateway_key_and_endpoint(
        self, mock_judge: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from evals.config import EvalConfig
        from evals.providers import create_judge_llm

        monkeypatch.setenv("ENMAAS_KEY", "gateway-key")
        config = EvalConfig(
            _env_file=None,
            _env_prefix="RHOAI_TEST_",
            eval_provider="enmaas",
            eval_model="gpt-5.6-sol",
        )
        create_judge_llm(config)
        mock_judge.assert_called_once_with(
            model_name="gpt-5.6-sol",
            api_key="gateway-key",
            base_url="https://api.enmaas.devshift.net/v1",
        )

    @patch("evals.providers.judge.OpenAIJudgeLLM")
    def test_model_override_does_not_send_glm_effort(
        self, mock_judge: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from evals.providers import create_judge_llm
        from evals.skills.config import SkillEvalConfig

        monkeypatch.setenv("ENMAAS_KEY", "gateway-key")
        config = SkillEvalConfig(
            _env_file=None,
            _env_prefix="RHOAI_TEST_",
            eval_model="rits/deepseek-ai/DeepSeek-V4.1-Flash-1017",
        )
        create_judge_llm(config)
        assert "reasoning_effort" not in mock_judge.call_args.kwargs

    def test_enmaas_missing_key_fails_without_provider_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from evals.config import EvalConfig
        from evals.providers import create_judge_llm

        monkeypatch.delenv("ENMAAS_KEY", raising=False)
        config = EvalConfig(_env_file=None, eval_provider="enmaas", eval_api_key="")
        with pytest.raises(ValueError, match="ENMAAS_KEY"):
            create_judge_llm(config)


@pytest.mark.asyncio
async def test_openai_judge_sends_effort_in_sync_and_async_calls() -> None:
    from evals.providers.judge import OpenAIJudgeLLM

    judge = OpenAIJudgeLLM(model_name="glm", api_key="test", reasoning_effort="low")
    response = MagicMock()
    response.choices[0].message.content = '{"ok": true}'
    judge._sync_client.chat.completions.create = MagicMock(return_value=response)
    judge._client.chat.completions.create = AsyncMock(return_value=response)

    assert judge.generate("hello") == '{"ok": true}'
    assert await judge.a_generate("hello", reasoning_effort="high") == '{"ok": true}'
    assert judge._sync_client.chat.completions.create.call_args.kwargs["reasoning_effort"] == "low"
    assert judge._client.chat.completions.create.call_args.kwargs["reasoning_effort"] == "high"


class TestGoogleJudgeLLMInit:
    """Tests for GoogleJudgeLLM.__init__ use_vertex branches."""

    @pytest.fixture(autouse=True, scope="class")
    @classmethod
    def require_google_genai(cls) -> None:
        pytest.importorskip("google.genai")

    @patch("google.genai.Client")
    def test_vertex_express_mode_with_api_key(self, mock_client_cls: MagicMock) -> None:
        """use_vertex=True + api_key → Vertex AI Express mode."""
        from evals.providers.judge import GoogleJudgeLLM

        GoogleJudgeLLM(
            model_name="gemini-2.5-flash",
            api_key="test-key",
            use_vertex=True,
        )

        mock_client_cls.assert_called_once_with(vertexai=True, api_key="test-key")

    @patch("google.genai.Client")
    def test_vertex_adc_with_project(self, mock_client_cls: MagicMock) -> None:
        """use_vertex=True + vertex_project_id (no api_key) → ADC mode."""
        from evals.providers.judge import GoogleJudgeLLM

        GoogleJudgeLLM(
            model_name="gemini-2.5-flash",
            vertex_project_id="my-project",
            vertex_location="us-east1",
            use_vertex=True,
        )

        mock_client_cls.assert_called_once_with(
            vertexai=True,
            project="my-project",
            location="us-east1",
        )

    @patch("google.genai.Client")
    def test_vertex_no_key_no_project_raises(self, _mock_client_cls: MagicMock) -> None:
        """use_vertex=True with neither api_key nor vertex_project_id → ValueError."""
        from evals.providers.judge import GoogleJudgeLLM

        with pytest.raises(ValueError, match="requires an API key or vertex_project_id"):
            GoogleJudgeLLM(
                model_name="gemini-2.5-flash",
                use_vertex=True,
            )

    @patch("google.genai.Client")
    def test_non_vertex_uses_api_key(self, mock_client_cls: MagicMock) -> None:
        """use_vertex=False → standard genai.Client with api_key."""
        from evals.providers.judge import GoogleJudgeLLM

        GoogleJudgeLLM(
            model_name="gemini-2.5-flash",
            api_key="test-key",
        )

        mock_client_cls.assert_called_once_with(api_key="test-key")

    @patch("google.genai.Client")
    def test_vertex_express_ignores_project_id(self, mock_client_cls: MagicMock) -> None:
        """use_vertex=True + api_key + vertex_project_id → Express mode (api_key wins)."""
        from evals.providers.judge import GoogleJudgeLLM

        GoogleJudgeLLM(
            model_name="gemini-2.5-flash",
            api_key="test-key",
            vertex_project_id="my-project",
            use_vertex=True,
        )

        mock_client_cls.assert_called_once_with(vertexai=True, api_key="test-key")
