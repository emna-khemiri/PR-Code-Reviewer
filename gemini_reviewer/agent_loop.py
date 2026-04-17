"""
Agentic review loop for large PRs.

Given the PR diff and a ``GeminiClient``, this module:
1. Seeds the model with the system prompt + cached conventions.
2. Lets the model call the 5 ``AgentTools`` via Gemini function calling.
3. Enforces ``max_iterations`` and a wall-clock ``timeout_ms`` budget.
4. Expects a final JSON payload matching the ``StructuredFinding`` schema and
   parses it into typed findings.

Failure modes (timeout, tool storms, malformed final JSON) are reported to the
caller via ``AgentRunResult.ok`` so the router can fall back to single-pass.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .agent_tools import AgentTools, ToolCallLog
from .config import AgentConfig, GeminiConfig
from .gemini_client import GeminiClient, _estimate_cost
from .langsmith_utils import trace_context
from .models import DiffFile, PRDetails, StructuredFinding


logger = logging.getLogger(__name__)


AGENT_SYSTEM_PROMPT = """You are a senior code reviewer running as an autonomous agent.
You have tools to inspect the PR's repository. Use them deliberately — each
tool call costs latency and tokens.

Workflow:
1. Start by calling get_pr_details() if you need more context than the diff provides.
2. For changes that touch public APIs, call search_code to see how they're used.
3. For non-trivial logic changes, call get_test_file to check test coverage.
4. Call get_file only when the diff hunks lack the surrounding context you need.
5. You MAY call post_inline_comment for issues you are certain about, but this
   is optional — the harness will also post comments for you based on the
   final findings you return.

When you are done investigating, output a FINAL message as pure JSON (no
markdown fences, no prose) matching this shape exactly:

{
  "findings": [
    {"file": "...", "line": 123, "severity": "high",
     "message": "...", "confidence": "high"}
  ]
}

Rules:
- severity ∈ {info, low, medium, high, critical}
- confidence ∈ {low, medium, high}
- Only use confidence "high" for issues you are certain about given the code
  and context you have inspected. The harness will filter out non-high
  confidence findings from inline comments.
- Prefer few, precise findings over speculation.
- NEVER suggest adding code comments.
"""


@dataclass
class AgentRunResult:
    ok: bool
    findings: List[StructuredFinding] = field(default_factory=list)
    iterations: int = 0
    timed_out: bool = False
    hit_max_iterations: bool = False
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    tool_call_log: List[ToolCallLog] = field(default_factory=list)
    posted_inline_from_tool: List[Dict[str, Any]] = field(default_factory=list)
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    error: Optional[str] = None


def run_agent_loop(
    *,
    pr_details: PRDetails,
    diff_files: List[DiffFile],
    tools: AgentTools,
    gemini: GeminiClient,
    agent_config: AgentConfig,
    gemini_config: GeminiConfig,
) -> AgentRunResult:
    """Drive the agentic review loop; return parsed findings or a failure."""

    cached = gemini.get_or_create_cached_content(
        system_instruction=AGENT_SYSTEM_PROMPT,
        conventions=agent_config.coding_conventions,
        ttl_seconds=agent_config.prompt_cache_ttl_seconds,
    )

    user_content = _build_agent_user_content(pr_details, diff_files)
    deadline_ts = time.time() + (agent_config.timeout_ms / 1000.0)

    with trace_context(
        "agent.loop",
        run_type="chain",
        inputs={
            "files": len(diff_files),
            "max_iterations": agent_config.max_iterations,
            "timeout_ms": agent_config.timeout_ms,
        },
    ) as span:
        try:
            loop_out = gemini.run_function_calling_loop(
                system_instruction=AGENT_SYSTEM_PROMPT,
                conventions=agent_config.coding_conventions,
                user_content=user_content,
                tool_declarations=AgentTools.as_function_declarations(),
                dispatch=tools.dispatch,
                max_iterations=agent_config.max_iterations,
                deadline_ts=deadline_ts,
                cached_content=cached,
            )
        except Exception as exc:
            logger.exception("Agent loop crashed")
            span.set_outputs({"error": repr(exc)})
            return AgentRunResult(ok=False, error=f"agent crashed: {exc}")

        usage = loop_out.get("usage", {})
        cost = _estimate_cost(gemini_config.model_name, usage)
        span.report_tokens(
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
            cost_usd=cost,
        )
        span.set_outputs(
            {
                "iterations": loop_out.get("iterations"),
                "timed_out": loop_out.get("timed_out", False),
                "tool_calls": len(loop_out.get("tool_calls", [])),
            }
        )

    if loop_out.get("timed_out"):
        return AgentRunResult(
            ok=False,
            iterations=loop_out.get("iterations", 0),
            timed_out=True,
            tool_calls=loop_out.get("tool_calls", []),
            tool_call_log=list(tools.calls),
            posted_inline_from_tool=list(tools.posted_inline),
            total_tokens=usage.get("total_tokens", 0),
            total_cost_usd=cost,
            error="timeout",
        )

    if loop_out.get("max_iterations_reached"):
        return AgentRunResult(
            ok=False,
            iterations=loop_out.get("iterations", 0),
            hit_max_iterations=True,
            tool_calls=loop_out.get("tool_calls", []),
            tool_call_log=list(tools.calls),
            posted_inline_from_tool=list(tools.posted_inline),
            total_tokens=usage.get("total_tokens", 0),
            total_cost_usd=cost,
            error="max_iterations",
        )

    findings = _parse_final_findings(loop_out.get("final_text", ""))
    if findings is None:
        return AgentRunResult(
            ok=False,
            iterations=loop_out.get("iterations", 0),
            tool_calls=loop_out.get("tool_calls", []),
            tool_call_log=list(tools.calls),
            posted_inline_from_tool=list(tools.posted_inline),
            total_tokens=usage.get("total_tokens", 0),
            total_cost_usd=cost,
            error="malformed_final_json",
        )

    return AgentRunResult(
        ok=True,
        findings=findings,
        iterations=loop_out.get("iterations", 0),
        tool_calls=loop_out.get("tool_calls", []),
        tool_call_log=list(tools.calls),
        posted_inline_from_tool=list(tools.posted_inline),
        total_tokens=usage.get("total_tokens", 0),
        total_cost_usd=cost,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_agent_user_content(pr_details: PRDetails, diff_files: List[DiffFile]) -> str:
    """Compact initial prompt — the agent will fetch more via tools if it needs to."""
    lines: List[str] = []
    lines.append(f"Repository: {pr_details.repo_full_name}")
    lines.append(f"PR: #{pr_details.pull_number}")
    lines.append(f"Title: {pr_details.title}")
    if pr_details.description:
        lines.append("Description:")
        lines.append(pr_details.description)
    lines.append("")
    lines.append(f"Changed files ({len(diff_files)}):")
    for df in diff_files:
        adds = df.total_additions
        dels = df.total_deletions
        lines.append(f"- {df.file_info.path} (+{adds}/-{dels})")
    lines.append("")
    lines.append("Diff:")
    for df in diff_files:
        lines.append(f"=== {df.file_info.path} ===")
        for hunk in df.hunks:
            if hunk.header:
                lines.append(hunk.header)
            lines.extend(hunk.lines)
        lines.append("")

    lines.append(
        "Investigate as needed using your tools, then emit the final findings JSON."
    )
    return "\n".join(lines)


_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def _parse_final_findings(text: str) -> Optional[List[StructuredFinding]]:
    """Parse the model's terminal message into structured findings.

    The prompt tells the model to emit bare JSON. In practice models sometimes
    wrap in ```json fences — we strip those before parsing. Returns None if the
    payload is unparseable so the caller can fall back.
    """
    if not text:
        return []

    candidate = text.strip()
    if candidate.startswith("```"):
        # Strip markdown fence (``` or ```json)
        candidate = re.sub(r"^```[a-zA-Z]*\n?", "", candidate)
        candidate = re.sub(r"\n?```$", "", candidate)

    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        match = _JSON_BLOCK.search(candidate)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

    findings_raw = data.get("findings") if isinstance(data, dict) else None
    if not isinstance(findings_raw, list):
        return None

    findings: List[StructuredFinding] = []
    for item in findings_raw:
        if not isinstance(item, dict):
            continue
        parsed = StructuredFinding.from_dict(item)
        if parsed is not None:
            findings.append(parsed)
    # Treat a literal "zero findings" payload as a valid successful outcome.
    return findings
