"""
Smart router: picks single-pass vs. agentic, never leaves a PR un-reviewed.

Decision tree (per ``AgentConfig``):
- Small PR (< small_pr_files_threshold files AND < small_pr_lines_threshold lines)
  → ``run_single_pass`` (one LLM call).
- Otherwise → ``run_agent_loop``; if it times out, hits max iterations, crashes,
  or returns malformed JSON, fall back to ``run_single_pass``.

Posting pipeline (same for both strategies):
1. Keep only ``confidence == high`` findings for inline comments.
2. Post each via ``github.post_inline_comment``. Failures are counted but
   don't abort the pipeline.
3. Post one summary comment with counts and a strategy badge.
4. Update the Checks API: ``failure`` if any critical/high finding was
   posted, else ``success``.
"""

from __future__ import annotations

import logging
import time
from typing import List

from .agent_loop import AgentRunResult, run_agent_loop
from .agent_tools import AgentTools
from .config import Config
from .gemini_client import GeminiClient
from .github_client import GitHubClient
from .langsmith_utils import pr_run_context, trace_context
from .models import (
    Confidence,
    DiffFile,
    PRDetails,
    ReviewOutcome,
    ReviewStrategy,
    Severity,
    StructuredFinding,
)
from .single_pass import SinglePassResult, run_single_pass


logger = logging.getLogger(__name__)


def is_small_pr(diff_files: List[DiffFile], config: Config) -> bool:
    """Apply the AND-form threshold from the spec."""
    files_count = len(diff_files)
    lines_count = sum(
        df.total_additions + df.total_deletions for df in diff_files
    )
    return (
        files_count < config.agent.small_pr_files_threshold
        and lines_count < config.agent.small_pr_lines_threshold
    )


def route_and_review(
    *,
    pr_details: PRDetails,
    diff_files: List[DiffFile],
    github: GitHubClient,
    gemini: GeminiClient,
    config: Config,
) -> ReviewOutcome:
    """Entry point. Route, run, post, and return the outcome."""

    start = time.time()
    strategy = (
        ReviewStrategy.SINGLE_PASS
        if is_small_pr(diff_files, config)
        else ReviewStrategy.AGENTIC
    )

    with pr_run_context(
        owner=pr_details.owner,
        repo=pr_details.repo,
        pull_number=pr_details.pull_number,
        model=config.gemini.model_name,
        strategy=strategy.value,
    ), trace_context(
        "router.route_and_review",
        run_type="chain",
        inputs={
            "strategy": strategy.value,
            "files": len(diff_files),
            "lines": sum(df.total_additions + df.total_deletions for df in diff_files),
        },
    ) as span:
        tools = AgentTools(
            github=github,
            pr_details=pr_details,
            agent_config=config.agent,
        )

        outcome = ReviewOutcome(strategy=strategy)

        if strategy == ReviewStrategy.SINGLE_PASS:
            _run_and_collect_single_pass(
                outcome, pr_details, diff_files, gemini, github, config
            )
        else:
            agent_result = run_agent_loop(
                pr_details=pr_details,
                diff_files=diff_files,
                tools=tools,
                gemini=gemini,
                agent_config=config.agent,
                gemini_config=config.gemini,
            )
            if agent_result.ok:
                _absorb_agent_result(outcome, agent_result)
            else:
                logger.warning(
                    "Agent run failed (%s); falling back to single-pass",
                    agent_result.error,
                )
                outcome.strategy = ReviewStrategy.FALLBACK_SINGLE_PASS
                outcome.errors.append(f"agent_failed:{agent_result.error}")
                outcome.timed_out = agent_result.timed_out
                # Preserve any tokens/cost the agent already burned
                outcome.total_tokens += agent_result.total_tokens
                outcome.total_cost_usd += agent_result.total_cost_usd
                # Preserve comments the agent already posted inline via tool.
                outcome.posted_inline_count += len(agent_result.posted_inline_from_tool)
                _run_and_collect_single_pass(
                    outcome, pr_details, diff_files, gemini, github, config
                )

        outcome.files_reviewed = len(diff_files)
        _post_findings_and_summary(outcome, pr_details, github, config, tools)
        outcome.duration_seconds = time.time() - start

        span.set_outputs(
            {
                "final_strategy": outcome.strategy.value,
                "findings": len(outcome.findings),
                "posted_inline": outcome.posted_inline_count,
                "duration_s": outcome.duration_seconds,
            }
        )
        return outcome


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run_and_collect_single_pass(
    outcome: ReviewOutcome,
    pr_details: PRDetails,
    diff_files: List[DiffFile],
    gemini: GeminiClient,
    github: GitHubClient,
    config: Config,
) -> None:
    """Run single-pass and merge its output into ``outcome``."""
    try:
        result: SinglePassResult = run_single_pass(
            pr_details=pr_details,
            diff_files=diff_files,
            gemini=gemini,
            github=github,
            agent_config=config.agent,
            gemini_config=config.gemini,
        )
    except Exception as exc:
        logger.exception("Single-pass reviewer crashed")
        outcome.errors.append(f"single_pass_failed:{exc}")
        return

    outcome.findings.extend(result.findings)
    outcome.total_tokens += result.total_tokens
    outcome.total_cost_usd += result.total_cost_usd


def _absorb_agent_result(outcome: ReviewOutcome, agent_result: AgentRunResult) -> None:
    outcome.findings.extend(agent_result.findings)
    outcome.iterations_used = agent_result.iterations
    outcome.total_tokens += agent_result.total_tokens
    outcome.total_cost_usd += agent_result.total_cost_usd
    outcome.posted_inline_count += len(agent_result.posted_inline_from_tool)


def _post_findings_and_summary(
    outcome: ReviewOutcome,
    pr_details: PRDetails,
    github: GitHubClient,
    config: Config,
    tools: AgentTools,
) -> None:
    """Post high-confidence findings, a summary, and a Checks update."""
    min_conf = _confidence_from_str(config.agent.min_confidence_to_post)
    posted = 0
    already_posted = {
        (p["path"], p["line"]) for p in tools.posted_inline
    }

    for finding in outcome.findings:
        if _confidence_rank(finding.confidence) < _confidence_rank(min_conf):
            continue
        if (finding.file, finding.line) in already_posted:
            continue  # agent already posted this one in-loop
        ok = github.post_inline_comment(
            pr_details,
            path=finding.file,
            line=finding.line,
            body=_format_finding_body(finding),
        )
        if ok:
            posted += 1
    outcome.posted_inline_count += posted

    # Summary comment — always post, even for zero findings, so the PR author
    # has a receipt that the reviewer ran.
    summary_body = _build_summary(outcome)
    try:
        github.post_summary_comment(pr_details, summary_body)
    except Exception as exc:
        logger.warning("Failed to post summary comment: %s", exc)
        outcome.errors.append(f"summary_failed:{exc}")

    # Checks API: fail the check when we posted any high/critical finding.
    conclusion = _check_conclusion(outcome)
    try:
        github.create_check_run(
            pr_details,
            conclusion=conclusion,
            title=f"Gemini AI Code Review ({outcome.strategy.value})",
            summary=summary_body,
        )
    except Exception as exc:  # non-fatal
        logger.info("Check run update skipped: %s", exc)


def _format_finding_body(f: StructuredFinding) -> str:
    return f"**[{f.severity.value.upper()}]** {f.message}\n\n" \
           f"<sub>confidence: {f.confidence.value}</sub>"


def _build_summary(outcome: ReviewOutcome) -> str:
    total = len(outcome.findings)
    high_conf = len(outcome.high_confidence_findings)
    by_sev: dict = {}
    for f in outcome.findings:
        by_sev[f.severity.value] = by_sev.get(f.severity.value, 0) + 1

    lines = [
        "## 🤖 Gemini AI Code Review",
        "",
        f"- Strategy: `{outcome.strategy.value}`",
        f"- Files reviewed: **{outcome.files_reviewed}**",
        f"- Issues found: **{total}** (high-confidence: **{high_conf}**)",
        f"- Inline comments posted: **{outcome.posted_inline_count}**",
    ]
    if outcome.iterations_used:
        lines.append(f"- Agent iterations: {outcome.iterations_used}")
    if outcome.total_tokens:
        lines.append(
            f"- Tokens: {outcome.total_tokens:,} (~${outcome.total_cost_usd:.4f})"
        )
    if by_sev:
        lines.append("- Severity breakdown: " + ", ".join(
            f"{k}: {v}" for k, v in sorted(by_sev.items())
        ))
    if outcome.timed_out:
        lines.append("- ⚠️ Agent timed out; fell back to single-pass.")
    if outcome.errors:
        lines.append("- Errors: " + "; ".join(outcome.errors[:5]))
    if total == 0:
        lines.append("")
        lines.append("No issues found. 👍")
    return "\n".join(lines)


def _check_conclusion(outcome: ReviewOutcome) -> str:
    for f in outcome.high_confidence_findings:
        if f.severity in (Severity.HIGH, Severity.CRITICAL):
            return "failure"
    return "success"


def _confidence_from_str(s: str) -> Confidence:
    try:
        return Confidence(s.lower())
    except (ValueError, AttributeError):
        return Confidence.HIGH


_RANK = {Confidence.LOW: 1, Confidence.MEDIUM: 2, Confidence.HIGH: 3}


def _confidence_rank(c: Confidence) -> int:
    return _RANK.get(c, 0)
