"""
Data models for the Gemini AI Code Reviewer.

This module contains all the data classes and models used throughout the application.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum


class ReviewPriority(Enum):
    """Priority levels for code review comments."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ReviewFocus(Enum):
    """Focus areas for code review."""
    BUGS = "bugs"
    SECURITY = "security"
    PERFORMANCE = "performance"
    MAINTAINABILITY = "maintainability"
    STYLE = "style"
    ALL = "all"


class Confidence(Enum):
    """Agent confidence in a finding. Only HIGH is posted as an inline comment."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Severity(Enum):
    """Severity of a structured finding."""
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ReviewStrategy(Enum):
    """How the review was produced."""
    SINGLE_PASS = "single_pass"
    AGENTIC = "agentic"
    FALLBACK_SINGLE_PASS = "fallback_single_pass"


@dataclass
class StructuredFinding:
    """Strict schema for a single finding emitted by the model.

    Matches the required output schema: { file, line, severity, message, confidence }.
    We keep enums typed; serialization funnels through ``to_dict``.
    """
    file: str
    line: int
    severity: Severity
    message: str
    confidence: Confidence

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file": self.file,
            "line": self.line,
            "severity": self.severity.value,
            "message": self.message,
            "confidence": self.confidence.value,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Optional["StructuredFinding"]:
        """Lenient parser — returns None instead of raising on bad input so that
        one malformed finding never kills the whole review."""
        try:
            file = str(data["file"]).strip()
            line = int(data["line"])
            message = str(data["message"]).strip()
            sev = str(data.get("severity", "medium")).lower()
            conf = str(data.get("confidence", "medium")).lower()
            if not file or not message or line < 1:
                return None
            try:
                severity = Severity(sev)
            except ValueError:
                severity = Severity.MEDIUM
            try:
                confidence = Confidence(conf)
            except ValueError:
                confidence = Confidence.MEDIUM
            return cls(file=file, line=line, severity=severity,
                       message=message, confidence=confidence)
        except (KeyError, TypeError, ValueError):
            return None


@dataclass
class ReviewOutcome:
    """End-to-end outcome of a review run through the router.

    Holds the strategy actually used, the findings produced, and bookkeeping
    for the summary comment / Checks API update. Separate from ``ReviewResult``
    (which is kept for backwards compatibility with the legacy hunk-based path).
    """
    strategy: ReviewStrategy
    findings: List[StructuredFinding] = field(default_factory=list)
    files_reviewed: int = 0
    iterations_used: int = 0
    posted_inline_count: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    errors: List[str] = field(default_factory=list)
    timed_out: bool = False
    duration_seconds: float = 0.0

    @property
    def success(self) -> bool:
        return not self.errors and not self.timed_out

    @property
    def high_confidence_findings(self) -> List[StructuredFinding]:
        return [f for f in self.findings if f.confidence == Confidence.HIGH]


@dataclass
class PRDetails:
    """Details of a pull request."""
    owner: str
    repo: str
    pull_number: int
    title: str
    description: str
    head_sha: Optional[str] = None
    base_sha: Optional[str] = None
    
    @property
    def repo_full_name(self) -> str:
        """Get the full repository name."""
        return f"{self.owner}/{self.repo}"


@dataclass
class FileInfo:
    """Information about a file in a diff."""
    path: str
    old_path: Optional[str] = None
    is_new_file: bool = False
    is_deleted_file: bool = False
    is_renamed_file: bool = False
    
    @property
    def is_binary(self) -> bool:
        """Check if the file is likely binary based on extension."""
        binary_extensions = {
            '.png', '.jpg', '.jpeg', '.gif', '.pdf', '.zip', 
            '.tar', '.gz', '.exe', '.dll', '.so', '.dylib'
        }
        return any(self.path.lower().endswith(ext) for ext in binary_extensions)
    
    @property
    def file_extension(self) -> str:
        """Get the file extension."""
        return self.path.split('.')[-1].lower() if '.' in self.path else ''


@dataclass
class HunkInfo:
    """Information about a hunk in a diff."""
    source_start: int
    source_length: int
    target_start: int
    target_length: int
    content: str
    header: str = ""
    lines: List[str] = field(default_factory=list)


@dataclass
class DiffFile:
    """Represents a file in a diff."""
    file_info: FileInfo
    hunks: List[HunkInfo] = field(default_factory=list)
    
    @property
    def total_additions(self) -> int:
        """Count total added lines."""
        return sum(1 for hunk in self.hunks for line in hunk.lines if line.startswith('+'))
    
    @property
    def total_deletions(self) -> int:
        """Count total deleted lines."""
        return sum(1 for hunk in self.hunks for line in hunk.lines if line.startswith('-'))


@dataclass
class ReviewComment:
    """A code review comment."""
    body: str
    path: str
    position: int
    line_number: Optional[int] = None
    priority: ReviewPriority = ReviewPriority.MEDIUM
    category: Optional[str] = None
    suggestion: Optional[str] = None
    
    def to_github_comment(self) -> Dict[str, Any]:
        """Convert to GitHub API format."""
        return {
            "body": self.body,
            "path": self.path,
            "position": self.position
        }


@dataclass
class AIResponse:
    """Response from AI model."""
    line_number: int
    review_comment: str
    priority: ReviewPriority = ReviewPriority.MEDIUM
    category: Optional[str] = None
    confidence: Optional[float] = None


@dataclass
class ReviewResult:
    """Result of a code review."""
    pr_details: PRDetails
    comments: List[ReviewComment] = field(default_factory=list)
    processed_files: int = 0
    skipped_files: int = 0
    errors: List[str] = field(default_factory=list)
    processing_time: Optional[float] = None
    
    @property
    def total_comments(self) -> int:
        """Get total number of comments."""
        return len(self.comments)
    
    @property
    def comments_by_priority(self) -> Dict[ReviewPriority, int]:
        """Get comment count by priority."""
        counts = {priority: 0 for priority in ReviewPriority}
        for comment in self.comments:
            counts[comment.priority] += 1
        return counts
    
    @property
    def success(self) -> bool:
        """Check if review was successful."""
        return len(self.errors) == 0


@dataclass
class AnalysisContext:
    """Context information for code analysis."""
    pr_details: PRDetails
    file_info: FileInfo
    related_files: List[str] = field(default_factory=list)
    project_context: Optional[str] = None
    language: Optional[str] = None
    
    @property
    def is_test_file(self) -> bool:
        """Check if this is a test file."""
        test_patterns = ['test_', '_test.', 'spec_', '_spec.', '/test/', '/tests/']
        return any(pattern in self.file_info.path.lower() for pattern in test_patterns)


@dataclass
class ProcessingStats:
    """Statistics about the processing."""
    start_time: float
    end_time: Optional[float] = None
    files_processed: int = 0
    files_skipped: int = 0
    api_calls_made: int = 0
    total_tokens_used: int = 0
    errors_encountered: int = 0
    
    @property
    def duration(self) -> Optional[float]:
        """Get processing duration."""
        if self.end_time:
            return self.end_time - self.start_time
        return None
    
    @property
    def processing_rate(self) -> Optional[float]:
        """Get files per second processing rate."""
        if self.duration and self.duration > 0:
            return self.files_processed / self.duration
        return None
