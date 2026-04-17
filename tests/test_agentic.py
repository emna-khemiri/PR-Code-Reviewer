"""Unit tests for the agentic refactor: routing, path safety, parsing."""

import pytest

from gemini_reviewer.agent_loop import _parse_final_findings
from gemini_reviewer.agent_tools import _guess_test_paths
from gemini_reviewer.config import AgentConfig, Config, GeminiConfig, GitHubConfig
from gemini_reviewer.github_client import GitHubClient
from gemini_reviewer.models import (
    Confidence,
    DiffFile,
    FileInfo,
    HunkInfo,
    Severity,
    StructuredFinding,
)
from gemini_reviewer.router import is_small_pr


def _mkdiff(path: str, additions: int = 0, deletions: int = 0) -> DiffFile:
    """Build a DiffFile whose totals report ``additions`` / ``deletions``."""
    lines = ["+x"] * additions + ["-y"] * deletions
    hunk = HunkInfo(
        source_start=1, source_length=1, target_start=1, target_length=1,
        content="\n".join(lines), header="@@", lines=lines,
    )
    return DiffFile(file_info=FileInfo(path=path), hunks=[hunk])


def _mkconfig(files_thr=5, lines_thr=50) -> Config:
    return Config(
        github=GitHubConfig(token="ghp_" + "x" * 40),
        gemini=GeminiConfig(api_key="test_gemini_api_key_value"),
        agent=AgentConfig(
            small_pr_files_threshold=files_thr,
            small_pr_lines_threshold=lines_thr,
        ),
    )


# ---------------------------------------------------------------------------
# Routing thresholds
# ---------------------------------------------------------------------------


def test_small_pr_when_below_both_thresholds():
    config = _mkconfig(files_thr=5, lines_thr=50)
    diffs = [_mkdiff("a.py", 10, 10), _mkdiff("b.py", 5, 5)]
    assert is_small_pr(diffs, config) is True


def test_large_pr_when_files_threshold_hit():
    config = _mkconfig(files_thr=5, lines_thr=50)
    diffs = [_mkdiff(f"f{i}.py", 1, 0) for i in range(5)]
    # 5 files triggers the AND failure (not strictly less than 5)
    assert is_small_pr(diffs, config) is False


def test_large_pr_when_lines_threshold_hit():
    config = _mkconfig(files_thr=5, lines_thr=50)
    diffs = [_mkdiff("a.py", 30, 25)]  # 55 > 50
    assert is_small_pr(diffs, config) is False


# ---------------------------------------------------------------------------
# Path sanitization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "unsafe",
    [
        "/etc/passwd",
        "..",
        "../../etc/passwd",
        "a/../../etc/passwd",
        "C:/Windows/System32",
        "https://evil.com/x",
        "foo\x00bar",
        "",
        None,
    ],
)
def test_sanitize_path_rejects_unsafe(unsafe):
    assert GitHubClient._sanitize_path(unsafe) is None


@pytest.mark.parametrize(
    "safe, expected",
    [
        ("src/foo.py", "src/foo.py"),
        ("./src/foo.py", "src/foo.py"),
        ("a/b/c.ts", "a/b/c.ts"),
        ("a\\b\\c.ts", "a/b/c.ts"),
        ("foo.py", "foo.py"),
    ],
)
def test_sanitize_path_accepts_safe(safe, expected):
    assert GitHubClient._sanitize_path(safe) == expected


# ---------------------------------------------------------------------------
# Agent final-JSON parsing
# ---------------------------------------------------------------------------


def test_parse_final_findings_plain_json():
    text = (
        '{"findings": [{"file": "a.py", "line": 3, "severity": "high",'
        ' "message": "bug", "confidence": "high"}]}'
    )
    findings = _parse_final_findings(text)
    assert findings is not None and len(findings) == 1
    assert findings[0].file == "a.py" and findings[0].severity == Severity.HIGH


def test_parse_final_findings_fenced_json():
    text = """```json
{"findings": [{"file": "a.py", "line": 1, "severity": "low",
"message": "nit", "confidence": "low"}]}
```"""
    findings = _parse_final_findings(text)
    assert findings is not None and len(findings) == 1
    assert findings[0].confidence == Confidence.LOW


def test_parse_final_findings_zero_findings_is_valid():
    assert _parse_final_findings('{"findings": []}') == []


def test_parse_final_findings_rejects_garbage():
    assert _parse_final_findings("not JSON at all") is None
    assert _parse_final_findings('{"not_findings": 1}') is None


# ---------------------------------------------------------------------------
# StructuredFinding parsing (defensive)
# ---------------------------------------------------------------------------


def test_structured_finding_defaults_unknown_enum_values():
    f = StructuredFinding.from_dict(
        {"file": "x.py", "line": 10, "severity": "bogus",
         "message": "x", "confidence": "bananas"}
    )
    assert f is not None
    assert f.severity == Severity.MEDIUM
    assert f.confidence == Confidence.MEDIUM


def test_structured_finding_rejects_bad_line():
    assert StructuredFinding.from_dict(
        {"file": "x.py", "line": 0, "severity": "low",
         "message": "", "confidence": "low"}
    ) is None


# ---------------------------------------------------------------------------
# Test-path guesser
# ---------------------------------------------------------------------------


def test_guess_test_paths_python():
    paths = _guess_test_paths("src/foo.py")
    assert "tests/test_foo.py" in paths
    assert any("foo_test.py" in p for p in paths)


def test_guess_test_paths_typescript():
    paths = _guess_test_paths("src/api/client.ts")
    assert any("client.test.ts" in p for p in paths)
    assert any("__tests__/client.test.ts" in p for p in paths)
