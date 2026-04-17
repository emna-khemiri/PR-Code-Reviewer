"""
Single-pass reviewer: one LLM call per small PR.

Used directly by ``router`` for PRs below the configured files/lines threshold
and as the fallback path when the agent loop fails or times out. Emits the
same ``StructuredFinding`` schema as the agent loop so the posting layer is
agnostic to how findings were produced.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Tuple

from .config import AgentConfig, GeminiConfig
from .gemini_client import GeminiClient
from .github_client import GitHubClient
from .langsmith_utils import trace_context
from .models import DiffFile, PRDetails, StructuredFinding


logger = logging.getLogger(__name__)


# JSON schema fed to Gemini's structured-output mode.
FINDINGS_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "file": {"type": "string"},
                    "line": {"type": "integer"},
                    "severity": {
                        "type": "string",
                        "enum": ["info", "low", "medium", "high", "critical"],
                    },
                    "message": {"type": "string"},
                    "confidence": {
                        "type": "string",
                        "enum": ["low", "medium", "high"],
                    },
                },
                "required": ["file", "line", "severity", "message", "confidence"],
            },
        }
    },
    "required": ["findings"],
}


SYSTEM_PROMPT = """You are a senior code reviewer. Review the pull request strictly.

Output rules:
- Return JSON matching the provided schema exactly: a top-level object
  {"findings": [...]} whose items contain {file, line, severity, message, confidence}.
- One finding per issue. Line numbers refer to the NEW file (post-change).
- severity ∈ {info, low, medium, high, critical}.
- confidence ∈ {low, medium, high}. Use "high" only when you are certain the issue
  is real and actionable given the visible code.
- Prefer fewer high-quality findings over many speculative ones.
- NEVER suggest adding comments to the code.
- NEVER restate what the code does.
"""


@dataclass
class SinglePassResult:
    findings: List[StructuredFinding]
    total_tokens: int
    total_cost_usd: float


def run_single_pass(
    *,
    pr_details: PRDetails,
    diff_files: List[DiffFile],
    gemini: GeminiClient,
    github: GitHubClient,
    agent_config: AgentConfig,
    gemini_config: GeminiConfig,
) -> SinglePassResult:
    """Send ``pr_details`` + full files + diff to the model in a single call."""

    cached = gemini.get_or_create_cached_content(
        system_instruction=SYSTEM_PROMPT,
        conventions=agent_config.coding_conventions,
        ttl_seconds=agent_config.prompt_cache_ttl_seconds,
    )

    user_content = _build_user_content(pr_details, diff_files, github)

    with trace_context(
        "single_pass.review",
        run_type="chain",
        inputs={"files": len(diff_files), "chars": len(user_content)},
    ) as span:
        findings_raw, usage = gemini.generate_structured_findings(
            system_instruction=SYSTEM_PROMPT,
            conventions=agent_config.coding_conventions,
            user_content=user_content,
            cached_content=cached,
            response_schema=FINDINGS_RESPONSE_SCHEMA,
        )
        span.set_outputs({"findings": len(findings_raw)})

    findings: List[StructuredFinding] = []
    for raw in findings_raw:
        parsed = StructuredFinding.from_dict(raw) if isinstance(raw, dict) else None
        if parsed is not None:
            findings.append(parsed)

    from .gemini_client import _estimate_cost  # local import to avoid cycle churn

    cost = _estimate_cost(gemini_config.model_name, usage)
    return SinglePassResult(
        findings=findings,
        total_tokens=usage.get("total_tokens", 0),
        total_cost_usd=cost,
    )


def _build_user_content(
    pr_details: PRDetails,
    diff_files: List[DiffFile],
    github: GitHubClient,
) -> str:
    """Assemble the user message: PR meta + full files + diffs."""
    parts: List[str] = []
    parts.append(f"PR: {pr_details.repo_full_name}#{pr_details.pull_number}")
    parts.append(f"Title: {pr_details.title}")
    if pr_details.description:
        parts.append("Description:")
        parts.append(pr_details.description)
    parts.append("")

    for df in diff_files:
        path = df.file_info.path
        parts.append(f"=== FILE: {path} ===")
        # Include the full file content (best-effort; skip on missing).
        try:
            content, _ = _get_full_file(github, pr_details, path)
        except Exception as exc:
            logger.debug("Skipping full-file fetch for %s: %s", path, exc)
            content = None
        if content:
            parts.append("--- full file ---")
            parts.append(content)
        parts.append("--- diff ---")
        for hunk in df.hunks:
            if hunk.header:
                parts.append(hunk.header)
            parts.extend(hunk.lines)
        parts.append("")

    return "\n".join(parts)


def _get_full_file(github: GitHubClient, pr_details: PRDetails, path: str) -> Tuple[str, bool]:
    content = github.get_file_content(
        pr_details.owner, pr_details.repo, path, ref=pr_details.head_sha
    )
    return (content or ""), (content is not None)
