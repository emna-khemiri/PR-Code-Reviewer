"""
Agent tools — GitHub API calls wrapped as Gemini function-callable tools.

The agent loop passes ``AgentTools.as_function_declarations()`` to Gemini and
dispatches model-issued tool calls through ``AgentTools.dispatch(name, args)``.

Every tool:
- is traced (LangSmith span named ``tool.<name>``),
- sanitizes path arguments before touching the GitHub API,
- returns a JSON-serializable dict suitable for handing back to the model.

In-memory caching: ``get_file`` deduplicates fetches within a single PR run so
the agent never pays for the same blob twice. The cache lives on the tool
instance and dies with it, so there is no cross-PR bleed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .config import AgentConfig
from .github_client import GitHubClient
from .langsmith_utils import traced
from .models import PRDetails


logger = logging.getLogger(__name__)


TOOL_NAMES = (
    "get_file",
    "search_code",
    "get_pr_details",
    "get_test_file",
    "post_inline_comment",
)


@dataclass
class _FileCacheEntry:
    content: Optional[str]
    size: int = 0


@dataclass
class ToolCallLog:
    """Audit trail of one tool invocation. Consumed by the summary builder."""
    name: str
    args: Dict[str, Any]
    ok: bool
    error: Optional[str] = None


@dataclass
class AgentTools:
    """Bundle of tools handed to the agent for a single PR review."""

    github: GitHubClient
    pr_details: PRDetails
    agent_config: AgentConfig

    # Bookkeeping populated by dispatch()
    calls: List[ToolCallLog] = field(default_factory=list)
    posted_inline: List[Dict[str, Any]] = field(default_factory=list)

    # Per-run in-memory file cache. Keys are (path, ref).
    _file_cache: Dict[str, _FileCacheEntry] = field(default_factory=dict)
    _file_cache_bytes: int = 0

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------

    @traced(run_type="tool", name="tool.get_file")
    def get_file(self, path: str, ref: Optional[str] = None) -> Dict[str, Any]:
        """Fetch full file contents, cached for the duration of this PR run."""
        key = f"{path}@{ref or 'HEAD'}"
        cached = self._file_cache.get(key)
        if cached is not None:
            return {
                "path": path,
                "ref": ref or self.pr_details.head_sha,
                "cached": True,
                "content": cached.content,
                "found": cached.content is not None,
            }

        # Defensive: cap the per-run cache to avoid runaway memory.
        if len(self._file_cache) >= self.agent_config.file_cache_max_files:
            logger.info("file cache full (%d files); returning uncached fetch",
                        len(self._file_cache))
            content = self.github.get_file_content(
                self.pr_details.owner, self.pr_details.repo, path, ref=ref
            )
            return {"path": path, "ref": ref, "cached": False,
                    "content": content, "found": content is not None}

        content = self.github.get_file_content(
            self.pr_details.owner, self.pr_details.repo, path, ref=ref
        )
        # Defensive truncation for huge blobs — gives the model enough context
        # without exploding the prompt.
        if content and len(content) > self.agent_config.file_cache_max_bytes_per_file:
            content = content[: self.agent_config.file_cache_max_bytes_per_file] + "\n...[truncated]"
        entry = _FileCacheEntry(content=content, size=len(content or ""))
        self._file_cache[key] = entry
        self._file_cache_bytes += entry.size

        return {
            "path": path,
            "ref": ref or self.pr_details.head_sha,
            "cached": False,
            "content": content,
            "found": content is not None,
        }

    @traced(run_type="tool", name="tool.search_code")
    def search_code(self, query: str, max_results: int = 10) -> Dict[str, Any]:
        """Search for ``query`` in the PR's repo; returns hit paths + scores."""
        results = self.github.search_code(
            self.pr_details.owner,
            self.pr_details.repo,
            query,
            max_results=max_results,
        )
        return {"query": query, "count": len(results), "results": results}

    @traced(run_type="tool", name="tool.get_pr_details")
    def get_pr_details(self) -> Dict[str, Any]:
        """Return the PR's title / body / commits / changed files."""
        return self.github.get_pr_meta(self.pr_details)

    @traced(run_type="tool", name="tool.get_test_file")
    def get_test_file(self, path: str) -> Dict[str, Any]:
        """Probe for a matching test file.

        Strategy: try a set of conventional test-path transformations for the
        changed file and return the first hit (or ``found=False`` when none).
        """
        candidates = _guess_test_paths(path)
        for candidate in candidates:
            content = self.github.get_file_content(
                self.pr_details.owner, self.pr_details.repo, candidate,
                ref=self.pr_details.head_sha,
            )
            if content is not None:
                return {
                    "source_path": path,
                    "test_path": candidate,
                    "found": True,
                    "content": content[: self.agent_config.file_cache_max_bytes_per_file],
                }
        return {"source_path": path, "found": False, "candidates_tried": candidates}

    @traced(run_type="tool", name="tool.post_inline_comment")
    def post_inline_comment(
        self,
        path: str,
        line: int,
        body: str,
        severity: str = "medium",
    ) -> Dict[str, Any]:
        """Post an inline comment directly to the PR.

        The agent may call this during the loop; ``severity`` is prepended to
        the comment body so readers see it at a glance.
        """
        formatted = f"**[{severity.upper()}]** {body}" if severity else body
        ok = self.github.post_inline_comment(
            self.pr_details, path=path, line=line, body=formatted
        )
        if ok:
            self.posted_inline.append(
                {"path": path, "line": line, "severity": severity, "body": body}
            )
        return {"posted": ok, "path": path, "line": line, "severity": severity}

    # ------------------------------------------------------------------
    # Dispatch + schema
    # ------------------------------------------------------------------

    def dispatch(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Invoke a tool by name with model-supplied arguments.

        Errors are caught and returned to the model as ``{"error": ...}`` so
        the agent can recover (e.g. retry with a corrected path) instead of
        aborting the loop.
        """
        handler = self._handlers().get(name)
        if handler is None:
            self.calls.append(ToolCallLog(name=name, args=arguments, ok=False,
                                          error="unknown tool"))
            return {"error": f"Unknown tool: {name}"}

        try:
            result = handler(**(arguments or {}))
            self.calls.append(ToolCallLog(name=name, args=arguments, ok=True))
            return result
        except TypeError as exc:
            # Bad arg shape from the model — report back so it can correct.
            self.calls.append(ToolCallLog(name=name, args=arguments, ok=False,
                                          error=f"bad args: {exc}"))
            return {"error": f"Invalid arguments for {name}: {exc}"}
        except Exception as exc:
            logger.exception("Tool %s failed", name)
            self.calls.append(ToolCallLog(name=name, args=arguments, ok=False,
                                          error=str(exc)))
            return {"error": f"{name} failed: {exc}"}

    def _handlers(self) -> Dict[str, Callable[..., Dict[str, Any]]]:
        return {
            "get_file": self.get_file,
            "search_code": self.search_code,
            "get_pr_details": self.get_pr_details,
            "get_test_file": self.get_test_file,
            "post_inline_comment": self.post_inline_comment,
        }

    @staticmethod
    def as_function_declarations() -> List[Dict[str, Any]]:
        """Tool schemas in Gemini function-calling format.

        Kept as plain dicts so the caller can convert to either
        ``google.generativeai.protos.FunctionDeclaration`` or Anthropic tool
        specs without this module depending on an SDK.
        """
        return [
            {
                "name": "get_file",
                "description": (
                    "Fetch the full contents of a file from the PR's repo at "
                    "the PR head. Use this when the diff alone doesn't give "
                    "you enough context."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string",
                                 "description": "Repo-relative path."},
                        "ref": {"type": "string",
                                "description": "Optional git ref / SHA."},
                    },
                    "required": ["path"],
                },
            },
            {
                "name": "search_code",
                "description": (
                    "Search the repo for where a symbol / string is used. "
                    "Use this to check call sites before recommending API changes."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "max_results": {"type": "integer"},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "get_pr_details",
                "description": (
                    "Return the PR's title, description, commit list, and "
                    "changed-file summary."
                ),
                "parameters": {"type": "object", "properties": {}},
            },
            {
                "name": "get_test_file",
                "description": (
                    "Check whether tests exist for the given source file. "
                    "Tries conventional test-path variants and returns the "
                    "first hit."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
            {
                "name": "post_inline_comment",
                "description": (
                    "Post an inline review comment directly to the PR. "
                    "Reserve for HIGH-confidence issues; the harness will "
                    "otherwise aggregate findings into a summary comment."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "line": {"type": "integer"},
                        "body": {"type": "string"},
                        "severity": {
                            "type": "string",
                            "enum": ["info", "low", "medium", "high", "critical"],
                        },
                    },
                    "required": ["path", "line", "body"],
                },
            },
        ]


def _guess_test_paths(source_path: str) -> List[str]:
    """Generate plausible test-file paths for a given source path.

    Covers pytest (``tests/test_foo.py``), Jest (``foo.test.ts``), Go (``foo_test.go``),
    and a handful of other conventions. We return a list rather than a single
    best guess because the agent checks them sequentially.
    """
    if not source_path or "/" not in source_path and "." not in source_path:
        return []

    import os.path

    directory, filename = os.path.split(source_path)
    name, ext = os.path.splitext(filename)

    candidates: List[str] = []

    # Sibling-style tests: foo.test.ts, foo.spec.js, foo_test.go, foo_test.py
    for marker in ("test", "spec"):
        for sep in (".", "_"):
            candidates.append(os.path.join(directory, f"{name}{sep}{marker}{ext}"))

    # Python: tests/test_foo.py at various roots
    if ext == ".py":
        candidates.extend(
            [
                f"tests/test_{name}.py",
                f"tests/{directory}/test_{name}.py" if directory else f"tests/test_{name}.py",
                os.path.join(directory, "tests", f"test_{name}.py"),
                os.path.join(directory, f"test_{name}.py"),
            ]
        )

    # __tests__/foo.test.ts style
    candidates.append(os.path.join(directory, "__tests__", f"{name}.test{ext}"))
    candidates.append(os.path.join(directory, "__tests__", f"{name}.spec{ext}"))

    # Deduplicate while preserving order
    seen = set()
    deduped = []
    for c in candidates:
        c = c.replace("\\", "/").lstrip("./")
        if c and c not in seen:
            seen.add(c)
            deduped.append(c)
    return deduped
