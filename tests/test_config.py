import pytest

from gemini_reviewer.config import Config, ReviewMode


def test_from_environment_requires_mandatory_tokens(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GITHUB_TOKEN environment variable is required"):
        Config.from_environment()


def test_from_environment_loads_expected_defaults(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test_token_value")
    monkeypatch.setenv("GEMINI_API_KEY", "test_gemini_api_key_value")

    config = Config.from_environment()

    assert config.gemini.model_name == "gemini-2.5-flash"
    assert config.review.review_mode == ReviewMode.STANDARD
    assert config.review.max_files_per_review == 50


def test_exclude_patterns_are_loaded_from_env(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test_token_value")
    monkeypatch.setenv("GEMINI_API_KEY", "test_gemini_api_key_value")
    monkeypatch.setenv("EXCLUDE", "*.md,*.txt,docs/*")

    config = Config.from_environment()

    assert config.review.exclude_patterns == ["*.md", "*.txt", "docs/*"]
