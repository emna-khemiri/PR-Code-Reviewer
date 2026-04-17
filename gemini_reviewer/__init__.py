"""
Gemini AI Code Reviewer Package

Production-grade agentic code reviewer: smart routing (single-pass for small
PRs, agentic loop with tool calls for large ones), structured JSON findings,
prompt caching, LangSmith tracing, and a global concurrency limiter.
"""

__version__ = "3.0.0"
__author__ = "emnakhemiri"
__description__ = "Agentic AI code review system using Google's Gemini AI"

# Core config + reviewer
from .config import Config, AgentConfig
from .code_reviewer import CodeReviewer, CodeReviewerError

# Data models
from .models import (
    PRDetails, ReviewResult, ReviewComment, DiffFile, FileInfo,
    HunkInfo, AnalysisContext, ProcessingStats, ReviewPriority, ReviewFocus,
    StructuredFinding, ReviewOutcome, ReviewStrategy, Confidence, Severity,
)

# Clients
from .github_client import GitHubClient, GitHubClientError
from .gemini_client import GeminiClient, GeminiClientError
from .diff_parser import DiffParser, DiffParsingError

# Agentic pipeline entry points
from .agent_tools import AgentTools
from .agent_loop import run_agent_loop, AgentRunResult
from .single_pass import run_single_pass, SinglePassResult
from .router import route_and_review, is_small_pr
from .review_queue import acquire_review_slot

__all__ = [
    # Main classes
    'Config', 'AgentConfig',
    'CodeReviewer', 'CodeReviewerError',
    # Data models
    'PRDetails', 'ReviewResult', 'ReviewComment', 'DiffFile', 'FileInfo',
    'HunkInfo', 'AnalysisContext', 'ProcessingStats', 'ReviewPriority', 'ReviewFocus',
    'StructuredFinding', 'ReviewOutcome', 'ReviewStrategy', 'Confidence', 'Severity',
    # Client classes
    'GitHubClient', 'GitHubClientError',
    'GeminiClient', 'GeminiClientError',
    'DiffParser', 'DiffParsingError',
    # Agentic pipeline
    'AgentTools',
    'run_agent_loop', 'AgentRunResult',
    'run_single_pass', 'SinglePassResult',
    'route_and_review', 'is_small_pr',
    'acquire_review_slot',
]
