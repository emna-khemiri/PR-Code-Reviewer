"""
GitHub API client for the Gemini AI Code Reviewer.

This module handles all GitHub API interactions including fetching PR details,
diffs, and creating review comments with proper retry logic and error handling.
"""

import json
import logging
import requests
from typing import List, Dict, Any, Optional
from github import Github
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from .config import GitHubConfig
from .models import PRDetails, ReviewComment


logger = logging.getLogger(__name__)


class GitHubClientError(Exception):
    """Base exception for GitHub client errors."""
    pass


class PRNotFoundError(GitHubClientError):
    """Exception raised when PR is not found."""
    pass


class RateLimitError(GitHubClientError):
    """Exception raised when GitHub API rate limit is exceeded."""
    pass


class GitHubClient:
    """GitHub API client with retry logic and comprehensive error handling."""
    
    def __init__(self, config: GitHubConfig):
        """Initialize GitHub client with configuration."""
        self.config = config
        self._client = Github(config.token)
        self._session = requests.Session()
        self._session.headers.update({
            'Authorization': f'Bearer {config.token}',
            'User-Agent': 'Gemini-AI-Code-Reviewer/1.0',
            'Accept': 'application/vnd.github.v3+json'
        })
        
        logger.info("Initialized GitHub client")
    
    def get_pr_details_from_event(self, event_path: str) -> PRDetails:
        """Extract PR details from GitHub Actions event payload."""
        try:
            with open(event_path, "r") as f:
                event_data = json.load(f)
            logger.info("Successfully loaded GitHub event data")
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.error(f"Failed to load GitHub event data: {str(e)}")
            raise GitHubClientError(f"Failed to load event data: {str(e)}")
        
        # Handle comment trigger differently from direct PR events
        if "issue" in event_data and "pull_request" in event_data["issue"]:
            # For comment triggers, we need to get the PR number from the issue
            pull_number = event_data["issue"]["number"]
            repo_full_name = event_data["repository"]["full_name"]
        else:
            # Original logic for direct PR events
            pull_number = event_data["number"]
            repo_full_name = event_data["repository"]["full_name"]
        
        if not repo_full_name or "/" not in repo_full_name:
            raise GitHubClientError(f"Invalid repository name: {repo_full_name}")
        
        owner, repo = repo_full_name.split("/", 1)
        logger.info(f"Processing PR #{pull_number} in repository {repo_full_name}")
        
        try:
            pr_details = self.get_pr_details(owner, repo, pull_number)
            logger.info(f"Successfully retrieved PR details: {pr_details.title}")
            return pr_details
        except Exception as e:
            logger.error(f"Failed to get PR details: {str(e)}")
            raise GitHubClientError(f"Failed to get PR details: {str(e)}")
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception_type((requests.exceptions.RequestException, Exception))
    )
    def get_pr_details(self, owner: str, repo: str, pull_number: int) -> PRDetails:
        """Get pull request details with retry logic."""
        logger.debug(f"Fetching PR details for {owner}/{repo}#{pull_number}")
        
        try:
            repo_obj = self._get_repo_with_retry(f"{owner}/{repo}")
            pr = self._get_pr_with_retry(repo_obj, pull_number)
            
            # Sanitize PR title and description
            title = self._sanitize_input(pr.title or "")
            description = self._sanitize_input(pr.body or "")
            
            pr_details = PRDetails(
                owner=owner,
                repo=repo,
                pull_number=pull_number,
                title=title,
                description=description,
                head_sha=pr.head.sha,
                base_sha=pr.base.sha
            )
            
            logger.debug(f"Retrieved PR details: {title}")
            return pr_details
            
        except Exception as e:
            logger.warning(f"Failed to get PR details: {str(e)}")
            raise
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception_type((requests.exceptions.RequestException, Exception))
    )
    def _get_repo_with_retry(self, repo_name: str):
        """Get repository with retry logic."""
        logger.debug(f"Attempting to get repository: {repo_name}")
        try:
            return self._client.get_repo(repo_name)
        except Exception as e:
            logger.warning(f"Failed to get repository {repo_name}: {str(e)}")
            raise
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception_type((requests.exceptions.RequestException, Exception))
    )
    def _get_pr_with_retry(self, repo, pull_number: int):
        """Get pull request with retry logic."""
        logger.debug(f"Attempting to get PR #{pull_number}")
        try:
            return repo.get_pull(pull_number)
        except Exception as e:
            if "404" in str(e):
                raise PRNotFoundError(f"PR #{pull_number} not found")
            logger.warning(f"Failed to get PR #{pull_number}: {str(e)}")
            raise
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception_type((requests.exceptions.RequestException, requests.exceptions.Timeout))
    )
    def get_pr_diff(self, owner: str, repo: str, pull_number: int) -> str:
        """Fetch the diff of a pull request with retry logic."""
        # Validate inputs
        if not all([owner, repo, pull_number]):
            logger.error("Invalid parameters provided to get_pr_diff")
            raise GitHubClientError("Invalid parameters")
        
        if not isinstance(pull_number, int) or pull_number <= 0:
            logger.error(f"Invalid pull request number: {pull_number}")
            raise GitHubClientError(f"Invalid pull request number: {pull_number}")
        
        repo_name = f"{self._sanitize_input(owner)}/{self._sanitize_input(repo)}"
        logger.info(f"Fetching diff for: {repo_name} PR#{pull_number}")
        
        try:
            # Verify PR exists first
            repo_obj = self._get_repo_with_retry(repo_name)
            self._get_pr_with_retry(repo_obj, pull_number)
            
            # Use direct API call for diff
            api_url = f"{self.config.api_base_url}/repos/{repo_name}/pulls/{pull_number}.diff"
            
            # Override Accept header to specifically request diff format
            diff_headers = {
                'Accept': 'application/vnd.github.v3.diff'
            }
            
            logger.debug(f"Making diff API request to: {api_url}")
            response = self._session.get(api_url, headers=diff_headers, timeout=self.config.timeout)
            
            if response.status_code == 200:
                diff = response.text
                logger.info(f"Successfully retrieved diff (length: {len(diff)} characters)")
                return diff
            elif response.status_code == 404:
                raise PRNotFoundError(f"PR #{pull_number} not found in {repo_name}")
            elif response.status_code == 403:
                if "rate limit" in response.text.lower():
                    raise RateLimitError("GitHub API rate limit exceeded")
                else:
                    raise GitHubClientError("Access forbidden - check GitHub token permissions")
            else:
                logger.error(f"Failed to get diff. Status code: {response.status_code}")
                logger.debug(f"Response content: {response.text[:500]}...")
                response.raise_for_status()  # This will trigger retry
                return ""
        
        except requests.exceptions.Timeout:
            logger.error("Request timed out while fetching diff")
            raise
        except requests.exceptions.RequestException as e:
            logger.error(f"Request failed while fetching diff: {str(e)}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error while fetching diff: {str(e)}")
            raise GitHubClientError(f"Failed to fetch diff: {str(e)}")
    
    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((requests.exceptions.RequestException, Exception))
    )
    def create_review(self, pr_details: PRDetails, comments: List[ReviewComment]) -> bool:
        """Create a review with comments on GitHub with retry logic."""
        if not comments:
            logger.warning("No comments provided for review creation")
            return False
        
        logger.info(f"Creating review with {len(comments)} comments for PR #{pr_details.pull_number}")
        
        try:
            repo_obj = self._get_repo_with_retry(pr_details.repo_full_name)
            pr = self._get_pr_with_retry(repo_obj, pr_details.pull_number)
            
            # Validate and convert comments
            github_comments = []
            for comment in comments:
                if not isinstance(comment, ReviewComment):
                    logger.warning(f"Invalid comment type: {type(comment)}")
                    continue
                
                github_comment = self._validate_and_sanitize_comment(comment)
                if github_comment:
                    github_comments.append(github_comment)
            
            if not github_comments:
                logger.warning("No valid comments found after validation")
                return False
            
            logger.info(f"Creating review with {len(github_comments)} valid comments")
            
            # Create the review
            review_body = self._generate_review_summary(comments)
            review = pr.create_review(
                body=review_body,
                comments=github_comments,
                event="COMMENT"
            )
            
            logger.info(f"✅ Review created successfully with ID: {review.id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create review: {str(e)}")
            raise GitHubClientError(f"Failed to create review: {str(e)}")
    
    def _validate_and_sanitize_comment(self, comment: ReviewComment) -> Optional[Dict[str, Any]]:
        """Validate and sanitize a review comment."""
        try:
            # Check required fields
            if not all([comment.body, comment.path]):
                logger.warning(f"Comment missing required fields: {comment}")
                return None
            
            # Validate position
            if not isinstance(comment.position, int) or comment.position <= 0:
                logger.warning(f"Invalid position {comment.position} in comment")
                return None
            
            # Sanitize content (preserve markdown in body, but sanitize path)
            sanitized_comment = {
                'body': self._sanitize_input(str(comment.body), preserve_markdown=True),
                'path': self._sanitize_input(str(comment.path), preserve_markdown=False),
                'position': comment.position
            }
            
            return sanitized_comment
            
        except Exception as e:
            logger.warning(f"Error validating comment: {str(e)}")
            return None
    
    def _generate_review_summary(self, comments: List[ReviewComment]) -> str:
        """Generate a summary for the review."""
        priority_counts = {}
        for comment in comments:
            priority = comment.priority.value
            priority_counts[priority] = priority_counts.get(priority, 0) + 1
        
        summary_parts = ["🤖 **Gemini AI Code Review**"]
        summary_parts.append(f"\nFound **{len(comments)}** suggestions for improvement:")
        
        for priority, count in priority_counts.items():
            emoji = {"critical": "🚨", "high": "⚠️", "medium": "💡", "low": "ℹ️"}.get(priority, "📝")
            summary_parts.append(f"- {emoji} {priority.title()}: {count}")
        
        summary_parts.append("\n> This review was automatically generated by Gemini AI. Please review the suggestions carefully.")
        
        return "\n".join(summary_parts)
    
    @staticmethod
    def _sanitize_input(text: str, preserve_markdown: bool = False) -> str:
        """Sanitize user input to prevent injection attacks."""
        if not isinstance(text, str):
            return str(text) if text is not None else ""
        
        if preserve_markdown:
            # For markdown content (like comment bodies), only remove dangerous control characters
            # Don't HTML escape as it breaks markdown formatting in GitHub
            sanitized = ''.join(char for char in text if ord(char) >= 32 or char in '\t\n\r')
            return sanitized.strip()
        else:
            import html
            # HTML escape to prevent XSS (only for non-markdown fields like paths)
            sanitized = html.escape(text)
            
            # Remove potential command injection characters
            dangerous_chars = ['`', '$', '$(', '${', '|', '&&', '||', ';', '&']
            for char in dangerous_chars:
                sanitized = sanitized.replace(char, '')
            
            return sanitized.strip()
    
    def get_repository_info(self, owner: str, repo: str) -> Dict[str, Any]:
        """Get repository information."""
        try:
            repo_obj = self._get_repo_with_retry(f"{owner}/{repo}")
            return {
                'name': repo_obj.name,
                'full_name': repo_obj.full_name,
                'description': repo_obj.description,
                'language': repo_obj.language,
                'default_branch': repo_obj.default_branch,
                'private': repo_obj.private,
                'size': repo_obj.size,
                'stargazers_count': repo_obj.stargazers_count
            }
        except Exception as e:
            logger.warning(f"Failed to get repository info: {str(e)}")
            return {}
    
    def get_pr_files(self, owner: str, repo: str, pull_number: int) -> List[Dict[str, Any]]:
        """Get list of files changed in a PR."""
        try:
            repo_obj = self._get_repo_with_retry(f"{owner}/{repo}")
            pr = self._get_pr_with_retry(repo_obj, pull_number)
            
            files = []
            for file in pr.get_files():
                files.append({
                    'filename': file.filename,
                    'status': file.status,  # added, removed, modified, renamed
                    'additions': file.additions,
                    'deletions': file.deletions,
                    'changes': file.changes,
                    'patch': getattr(file, 'patch', None)
                })
            
            logger.info(f"Retrieved {len(files)} files from PR #{pull_number}")
            return files
            
        except Exception as e:
            logger.error(f"Failed to get PR files: {str(e)}")
            return []
    
    def check_rate_limit(self) -> Dict[str, Any]:
        """Check GitHub API rate limit status."""
        try:
            rate_limit = self._client.get_rate_limit()
            logger.debug(f"Rate limit object type: {type(rate_limit)}")
            logger.debug(f"Rate limit attributes: {dir(rate_limit)}")
            
            # Handle different PyGithub versions
            if hasattr(rate_limit, 'core'):
                return {
                    'core': {
                        'limit': rate_limit.core.limit,
                        'remaining': rate_limit.core.remaining,
                        'reset': rate_limit.core.reset.timestamp()
                    }
                }
            elif hasattr(rate_limit, 'rate'):
                # Newer PyGithub versions
                return {
                    'core': {
                        'limit': rate_limit.rate.limit,
                        'remaining': rate_limit.rate.remaining,
                        'reset': rate_limit.rate.reset.timestamp()
                    }
                }
            else:
                # If structure is unknown, just return a valid response
                logger.warning(f"Unknown rate limit structure: {rate_limit}")
                return {
                    'core': {
                        'limit': 5000,
                        'remaining': 'unknown',
                        'reset': 'unknown'
                    }
                }
        except Exception as e:
            logger.warning(f"Failed to check rate limit: {str(e)}")
            # Return a valid structure so connection test doesn't fail
            return {
                'core': {
                    'limit': 5000,
                    'remaining': 'unknown',
                    'reset': 'unknown'
                }
            }
    
    # ------------------------------------------------------------------
    # Agent tool surface
    # ------------------------------------------------------------------

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception_type((requests.exceptions.RequestException,)),
    )
    def get_file_content(
        self,
        owner: str,
        repo: str,
        path: str,
        ref: Optional[str] = None,
    ) -> Optional[str]:
        """Fetch raw file contents from the repo at ``ref`` (defaults to HEAD).

        Returns None when the file is absent (e.g. tests don't exist yet) rather
        than raising, because the agent uses this as a probe.
        """
        sanitized_path = self._sanitize_path(path)
        if not sanitized_path:
            logger.warning("Rejected unsafe file path: %r", path)
            return None

        repo_name = f"{self._sanitize_input(owner)}/{self._sanitize_input(repo)}"
        url = f"{self.config.api_base_url}/repos/{repo_name}/contents/{sanitized_path}"
        params = {"ref": ref} if ref else None

        headers = {"Accept": "application/vnd.github.v3.raw"}
        response = self._session.get(url, headers=headers, params=params,
                                     timeout=self.config.timeout)

        if response.status_code == 200:
            return response.text
        if response.status_code == 404:
            return None
        if response.status_code == 403 and "rate limit" in response.text.lower():
            raise RateLimitError("GitHub API rate limit exceeded")
        logger.warning("get_file_content %s -> %s", sanitized_path, response.status_code)
        response.raise_for_status()
        return None

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception_type((requests.exceptions.RequestException,)),
    )
    def search_code(
        self,
        owner: str,
        repo: str,
        query: str,
        max_results: int = 10,
    ) -> List[Dict[str, Any]]:
        """Repo-scoped code search. Used by the agent to locate symbol usages."""
        # GitHub's search query language is powerful; we intentionally only
        # expose the free-text form + implicit repo scope.
        scoped_query = f"{query} repo:{owner}/{repo}"
        url = f"{self.config.api_base_url}/search/code"
        params = {"q": scoped_query, "per_page": min(max_results, 30)}
        headers = {"Accept": "application/vnd.github.v3+json"}

        response = self._session.get(url, headers=headers, params=params,
                                     timeout=self.config.timeout)
        if response.status_code == 403 and "rate limit" in response.text.lower():
            raise RateLimitError("GitHub search API rate limit exceeded")
        if response.status_code != 200:
            logger.warning("search_code %r -> %s", query, response.status_code)
            return []

        items = response.json().get("items", [])
        results = []
        for item in items[:max_results]:
            results.append(
                {
                    "path": item.get("path"),
                    "name": item.get("name"),
                    "html_url": item.get("html_url"),
                    "score": item.get("score"),
                }
            )
        return results

    def get_pr_meta(self, pr_details: PRDetails) -> Dict[str, Any]:
        """Structured PR metadata for the agent (title, body, commits, files)."""
        repo_obj = self._get_repo_with_retry(pr_details.repo_full_name)
        pr = self._get_pr_with_retry(repo_obj, pr_details.pull_number)

        try:
            commits = [
                {
                    "sha": c.sha[:12],
                    "message": (c.commit.message or "").splitlines()[0][:200],
                    "author": getattr(getattr(c.commit, "author", None), "name", None),
                }
                for c in pr.get_commits()
            ]
        except Exception:  # pragma: no cover - network quirks
            commits = []

        try:
            files = [
                {
                    "filename": f.filename,
                    "status": f.status,
                    "additions": f.additions,
                    "deletions": f.deletions,
                }
                for f in pr.get_files()
            ]
        except Exception:  # pragma: no cover
            files = []

        return {
            "owner": pr_details.owner,
            "repo": pr_details.repo,
            "number": pr_details.pull_number,
            "title": pr_details.title,
            "body": pr_details.description,
            "head_sha": pr_details.head_sha,
            "base_sha": pr_details.base_sha,
            "commits": commits,
            "files": files,
        }

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((requests.exceptions.RequestException,)),
    )
    def post_inline_comment(
        self,
        pr_details: PRDetails,
        path: str,
        line: int,
        body: str,
        side: str = "RIGHT",
    ) -> bool:
        """Post a single inline review comment via the Reviews API.

        Uses ``line`` (new-file line number) + ``commit_id`` = PR head sha,
        which is GitHub's recommended path for inline comments outside of a
        batched review.
        """
        sanitized_path = self._sanitize_path(path)
        if not sanitized_path:
            logger.warning("Rejected unsafe comment path: %r", path)
            return False
        if not body or not isinstance(line, int) or line < 1:
            return False
        if not pr_details.head_sha:
            logger.warning("Missing head_sha — cannot post inline comment.")
            return False

        url = (
            f"{self.config.api_base_url}/repos/"
            f"{pr_details.repo_full_name}/pulls/{pr_details.pull_number}/comments"
        )
        payload = {
            "body": self._sanitize_input(body, preserve_markdown=True),
            "commit_id": pr_details.head_sha,
            "path": sanitized_path,
            "line": line,
            "side": side,
        }
        headers = {"Accept": "application/vnd.github.v3+json"}
        response = self._session.post(url, json=payload, headers=headers,
                                      timeout=self.config.timeout)
        if response.status_code in (200, 201):
            return True
        if response.status_code == 403 and "rate limit" in response.text.lower():
            raise RateLimitError("GitHub API rate limit exceeded")
        logger.warning("post_inline_comment -> %s: %s", response.status_code, response.text[:300])
        return False

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((requests.exceptions.RequestException,)),
    )
    def post_summary_comment(self, pr_details: PRDetails, body: str) -> bool:
        """Post the top-level summary comment on the PR's issue thread."""
        url = (
            f"{self.config.api_base_url}/repos/"
            f"{pr_details.repo_full_name}/issues/{pr_details.pull_number}/comments"
        )
        payload = {"body": self._sanitize_input(body, preserve_markdown=True)}
        headers = {"Accept": "application/vnd.github.v3+json"}
        response = self._session.post(url, json=payload, headers=headers,
                                      timeout=self.config.timeout)
        if response.status_code in (200, 201):
            return True
        if response.status_code == 403 and "rate limit" in response.text.lower():
            raise RateLimitError("GitHub API rate limit exceeded")
        logger.warning("post_summary_comment -> %s: %s", response.status_code, response.text[:300])
        return False

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((requests.exceptions.RequestException,)),
    )
    def create_check_run(
        self,
        pr_details: PRDetails,
        *,
        name: str = "Gemini Code Review",
        conclusion: str = "success",
        title: str = "Gemini AI Code Review",
        summary: str = "",
    ) -> bool:
        """Post a Checks API run on the PR head SHA (pass/fail surface)."""
        if not pr_details.head_sha:
            logger.warning("Missing head_sha — cannot create check run.")
            return False

        url = f"{self.config.api_base_url}/repos/{pr_details.repo_full_name}/check-runs"
        payload = {
            "name": name,
            "head_sha": pr_details.head_sha,
            "status": "completed",
            "conclusion": conclusion,
            "output": {
                "title": title,
                "summary": summary or title,
            },
        }
        headers = {"Accept": "application/vnd.github.v3+json"}
        response = self._session.post(url, json=payload, headers=headers,
                                      timeout=self.config.timeout)
        if response.status_code in (200, 201):
            return True
        # Checks API requires the installation / app token to have checks:write.
        # On classic PATs this fails — log but do not raise since the review
        # summary comment is the primary surface.
        logger.info("create_check_run -> %s (non-fatal): %s",
                    response.status_code, response.text[:300])
        return False

    # ------------------------------------------------------------------
    # Path safety
    # ------------------------------------------------------------------

    @staticmethod
    def _sanitize_path(path: str) -> Optional[str]:
        """Validate a repo-relative path before it reaches the GitHub API.

        Blocks:
        - absolute paths / Windows drive letters
        - ``..`` traversal segments
        - embedded NUL / control chars
        - leading slashes or URL-ish schemes

        Returns the cleaned path or None if the input is unsafe.
        """
        if not path or not isinstance(path, str):
            return None

        # Strip whitespace + leading ``./``; reject control chars up front.
        candidate = path.strip()
        if any(ord(ch) < 32 for ch in candidate):
            return None
        if candidate.startswith(("/", "\\")):
            return None
        if "://" in candidate:
            return None
        # Windows drive letters like C:\ or C:/
        if len(candidate) >= 2 and candidate[1] == ":":
            return None

        # Normalize and reject traversal.
        parts = candidate.replace("\\", "/").split("/")
        cleaned: List[str] = []
        for part in parts:
            if part in ("", "."):
                continue
            if part == "..":
                return None
            cleaned.append(part)
        if not cleaned:
            return None
        return "/".join(cleaned)

    def close(self):
        """Clean up resources."""
        if hasattr(self, '_session'):
            self._session.close()
        logger.debug("GitHub client closed")
