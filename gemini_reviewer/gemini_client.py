"""
Gemini AI client for the Gemini AI Code Reviewer.

Extended to support:
- Gemini function calling (tool-use loop driven by ``agent_loop.py``)
- Structured JSON output for single-pass reviews
- Context-caching for the system prompt + coding-conventions block
- Exponential-backoff retry on 429 / 5xx (via tenacity)

The interface is intentionally small so the ``MODEL`` env var alone can move a
team between Gemini free (``gemini-2.5-flash``), paid (``gemini-2.5-pro``), or
a Claude variant wired behind the same shape.
"""

import hashlib
import json
import logging
import re
import threading
import time
from datetime import timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

import google.generativeai as genai
from tenacity import (
    RetryError,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .config import GeminiConfig
from .langsmith_utils import trace_context
from .models import AIResponse, AnalysisContext, HunkInfo, ReviewPriority


logger = logging.getLogger(__name__)


_RATE_LIMIT_SUBSTRINGS = (
    "429",
    "rate limit",
    "quota",
    "resource has been exhausted",
    "ratequotaexceeded",
)

_SERVER_ERROR_SUBSTRINGS = (
    "500",
    "502",
    "503",
    "504",
    "unavailable",
    "internal",
    "deadline exceeded",
)


class _RetryableGeminiError(Exception):
    """Transient server error (5xx) — short exponential backoff."""


class _RateLimitError(_RetryableGeminiError):
    """429 / quota exceeded — needs a long wait before retrying."""


def _classify_and_raise(exc: Exception) -> None:
    """Re-raise transient errors in the appropriate retry-class."""
    text = str(exc).lower()
    if any(s in text for s in _RATE_LIMIT_SUBSTRINGS):
        raise _RateLimitError(str(exc)) from exc
    if any(s in text for s in _SERVER_ERROR_SUBSTRINGS):
        raise _RetryableGeminiError(str(exc)) from exc
    raise exc


def _parse_retry_after(exc: Exception) -> Optional[float]:
    """Extract a suggested wait (seconds) from a 429 error message, if present."""
    text = str(exc)
    # Gemini proto: {"retryDelay": "60s"} or {"seconds": 60}
    m = re.search(r'"seconds":\s*(\d+)', text)
    if m:
        return float(m.group(1))
    m = re.search(r'retryDelay["\s:]+(\d+)', text)
    if m:
        return float(m.group(1))
    # Plain-text "retry after N seconds"
    m = re.search(r'retry[_\s\-]*after[:\s]+(\d+)', text, re.IGNORECASE)
    if m:
        return float(m.group(1))
    return None


class _RateLimiter:
    """Proactively space API calls to stay within the model's RPM limit.

    Acquires a slot before each call. If the minimum inter-request interval
    has not yet elapsed, sleeps for the remainder. Thread-safe.
    """

    def __init__(self, rpm: int) -> None:
        self._interval = 60.0 / max(1, rpm)
        self._last_ts = 0.0
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            wait = self._last_ts + self._interval - time.time()
            if wait > 0:
                logger.debug("Rate limiter: sleeping %.1fs to honour RPM cap", wait)
                time.sleep(wait)
            self._last_ts = time.time()


class GeminiClientError(Exception):
    """Base exception for Gemini client errors."""
    pass


class ModelNotAvailableError(GeminiClientError):
    """Exception raised when the specified model is not available."""
    pass


class TokenLimitExceededError(GeminiClientError):
    """Exception raised when token limit is exceeded."""
    pass


class GeminiClient:
    """Gemini AI client with retry logic and comprehensive error handling."""
    
    def __init__(self, config: GeminiConfig):
        """Initialize Gemini client with configuration."""
        self.config = config
        
        try:
            genai.configure(api_key=config.api_key)
            self._model = genai.GenerativeModel(config.model_name)
            logger.info(f"Initialized Gemini client with model: {config.model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize Gemini client: {str(e)}")
            raise GeminiClientError(f"Failed to initialize Gemini client: {str(e)}")
        
        self._generation_config = {
            "max_output_tokens": config.max_output_tokens,
            "temperature": config.temperature,
            "top_p": config.top_p,
        }

        self._rate_limiter = _RateLimiter(config.rpm_limit)

        # Statistics tracking
        self._total_requests = 0
        self._successful_requests = 0
        self._failed_requests = 0
        self._total_tokens_used = 0
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=4, max=60),
        retry=retry_if_exception_type((Exception,))
    )
    def analyze_code_hunk(
        self,
        hunk: HunkInfo,
        context: AnalysisContext,
        prompt_template: str
    ) -> List[AIResponse]:
        """Analyze a code hunk and return AI responses with retry logic."""
        self._total_requests += 1
        
        if not hunk or not hunk.content:
            logger.warning("Empty hunk provided for analysis")
            return []
        
        if not context or not context.pr_details:
            logger.warning("Invalid analysis context provided")
            return []
        
        try:
            prompt = self._create_analysis_prompt(hunk, context, prompt_template)
            
            if len(prompt) > self.config.max_prompt_length:
                logger.warning(f"Prompt too long ({len(prompt)} chars), truncating...")
                prompt = prompt[:self.config.max_prompt_length] + "...[truncated]"
            
            logger.debug(f"Analyzing hunk with {len(hunk.content)} characters of content")
            logger.debug(f"Prompt preview: {prompt[:200]}...")
            
            response = self._generate_content_with_validation(prompt)
            ai_responses = self._parse_ai_response(response)
            
            self._successful_requests += 1
            logger.info(f"Generated {len(ai_responses)} AI responses for hunk")
            
            return ai_responses
            
        except Exception as e:
            self._failed_requests += 1
            logger.error(f"Error analyzing code hunk: {str(e)}")
            raise
    
    def _generate_content_with_validation(self, prompt: str) -> str:
        """Generate content with validation and error handling."""
        logger.info("Sending request to Gemini API...")
        
        try:
            response = self._model.generate_content(prompt, generation_config=self._generation_config)
            
            if not response or not hasattr(response, 'text'):
                raise GeminiClientError("Empty or invalid response from Gemini API")
            
            response_text = response.text.strip()
            if not response_text:
                raise GeminiClientError("Empty response text from Gemini API")
            
            logger.debug(f"Received response (length: {len(response_text)})")
            
            # Track token usage if available
            if hasattr(response, 'usage_metadata'):
                try:
                    tokens_used = response.usage_metadata.total_token_count
                    self._total_tokens_used += tokens_used
                    logger.debug(f"Tokens used: {tokens_used}")
                except Exception:
                    pass  # Token counting not critical
            
            return response_text
            
        except Exception as e:
            error_msg = str(e).lower()
            
            if "quota" in error_msg or "rate limit" in error_msg:
                logger.warning("Gemini API rate limit or quota exceeded")
                raise GeminiClientError("API rate limit exceeded")
            elif "not found" in error_msg or "model" in error_msg:
                raise ModelNotAvailableError(f"Model {self.config.model_name} not available")
            elif "token" in error_msg and "limit" in error_msg:
                raise TokenLimitExceededError("Token limit exceeded")
            else:
                logger.error(f"Gemini API error: {str(e)}")
                raise GeminiClientError(f"Gemini API error: {str(e)}")
    
    def _create_analysis_prompt(
        self,
        hunk: HunkInfo,
        context: AnalysisContext,
        prompt_template: str
    ) -> str:
        """Create a comprehensive analysis prompt."""
        # Sanitize inputs
        sanitized_content = self._sanitize_code_content(hunk.content)
        sanitized_title = self._sanitize_text(context.pr_details.title)
        sanitized_description = self._sanitize_text(context.pr_details.description or "No description provided")
        
        # Add context information
        context_info = []
        if context.file_info:
            context_info.append(f"File: {context.file_info.path}")
            if context.file_info.file_extension:
                context_info.append(f"Language: {self._detect_language(context.file_info.file_extension)}")
        
        if context.is_test_file:
            context_info.append("Note: This is a test file")
        
        if context.related_files:
            context_info.append(f"Related files: {', '.join(context.related_files[:3])}")
        
        context_string = "\n".join(context_info) if context_info else ""
        
        # Build the complete prompt
        prompt_parts = [
            prompt_template,
            "",
            f"Pull request title: {sanitized_title}",
            "Pull request description:",
            "---",
            sanitized_description,
            "---",
            ""
        ]
        
        if context_string:
            prompt_parts.extend([
                "Context:",
                context_string,
                ""
            ])
        
        prompt_parts.extend([
            "Git diff to review:",
            "```diff",
            sanitized_content,
            "```"
        ])
        
        return "\n".join(prompt_parts)
    
    def _parse_ai_response(self, response_text: str) -> List[AIResponse]:
        """Parse AI response and validate the structure."""
        try:
            # Clean the response text
            cleaned_response = self._clean_response_text(response_text)
            logger.debug(f"Cleaned response preview: {cleaned_response[:200]}...")
            
            # Parse JSON
            data = json.loads(cleaned_response)
            logger.debug("Successfully parsed JSON response from Gemini")
            
            if not isinstance(data, dict) or "reviews" not in data:
                logger.warning("Response doesn't contain 'reviews' field")
                return []
            
            reviews = data.get("reviews", [])
            if not isinstance(reviews, list):
                logger.warning("Reviews field is not a list")
                return []
            
            # Convert to AIResponse objects
            ai_responses = []
            for review in reviews:
                ai_response = self._parse_single_review(review)
                if ai_response:
                    ai_responses.append(ai_response)
            
            logger.info(f"Successfully parsed {len(ai_responses)} AI responses")
            return ai_responses
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {str(e)}")
            logger.debug(f"Raw response: {response_text[:1000]}...")
            return []
        except Exception as e:
            logger.error(f"Error parsing AI response: {str(e)}")
            return []
    
    def _parse_single_review(self, review: Dict[str, Any]) -> Optional[AIResponse]:
        """Parse a single review from the AI response."""
        try:
            if not isinstance(review, dict):
                logger.warning(f"Invalid review format: {type(review)}")
                return None
            
            # Validate required fields
            if "lineNumber" not in review or "reviewComment" not in review:
                logger.warning(f"Review missing required fields: {review}")
                return None
            
            # Parse and validate line number
            try:
                line_number = int(review["lineNumber"])
                if line_number <= 0:
                    logger.warning(f"Invalid line number: {line_number}")
                    return None
            except (ValueError, TypeError):
                logger.warning(f"Invalid line number format: {review.get('lineNumber')}")
                return None
            
            # Get and sanitize comment (preserve markdown formatting)
            comment = self._sanitize_text(str(review["reviewComment"]), preserve_markdown=True)
            if not comment or len(comment.strip()) == 0:
                logger.warning("Empty review comment")
                return None
            
            # Parse optional fields
            priority = self._parse_priority(review.get("priority"))
            category = review.get("category")
            confidence = self._parse_confidence(review.get("confidence"))
            
            return AIResponse(
                line_number=line_number,
                review_comment=comment,
                priority=priority,
                category=category,
                confidence=confidence
            )
            
        except Exception as e:
            logger.warning(f"Error parsing single review: {str(e)}")
            return None
    
    def _clean_response_text(self, response_text: str) -> str:
        """Clean the response text from common formatting issues."""
        cleaned = response_text.strip()
        
        # Remove markdown code block markers
        if cleaned.startswith('```json'):
            cleaned = cleaned[7:]
        elif cleaned.startswith('```'):
            cleaned = cleaned[3:]
        
        if cleaned.endswith('```'):
            cleaned = cleaned[:-3]
        
        return cleaned.strip()
    
    def _parse_priority(self, priority_value: Any) -> ReviewPriority:
        """Parse priority from AI response."""
        if not priority_value:
            return ReviewPriority.MEDIUM
        
        try:
            priority_str = str(priority_value).lower()
            priority_mapping = {
                'critical': ReviewPriority.CRITICAL,
                'high': ReviewPriority.HIGH,
                'medium': ReviewPriority.MEDIUM,
                'low': ReviewPriority.LOW
            }
            return priority_mapping.get(priority_str, ReviewPriority.MEDIUM)
        except Exception:
            return ReviewPriority.MEDIUM
    
    def _parse_confidence(self, confidence_value: Any) -> Optional[float]:
        """Parse confidence score from AI response."""
        if confidence_value is None:
            return None
        
        try:
            confidence = float(confidence_value)
            return max(0.0, min(1.0, confidence))  # Clamp to [0, 1]
        except (ValueError, TypeError):
            return None
    
    def _detect_language(self, file_extension: str) -> str:
        """Detect programming language from file extension."""
        language_mapping = {
            'py': 'Python', 'js': 'JavaScript', 'ts': 'TypeScript',
            'java': 'Java', 'cpp': 'C++', 'c': 'C', 'cs': 'C#',
            'go': 'Go', 'rs': 'Rust', 'php': 'PHP', 'rb': 'Ruby',
            'swift': 'Swift', 'kt': 'Kotlin', 'scala': 'Scala',
            'html': 'HTML', 'css': 'CSS', 'scss': 'SCSS', 'sass': 'SASS',
            'xml': 'XML', 'json': 'JSON', 'yaml': 'YAML', 'yml': 'YAML',
            'sql': 'SQL', 'sh': 'Shell', 'bash': 'Bash', 'ps1': 'PowerShell'
        }
        return language_mapping.get(file_extension.lower(), 'Unknown')
    
    @staticmethod
    def _sanitize_text(text: str, preserve_markdown: bool = False) -> str:
        """Sanitize text input to prevent injection attacks."""
        if not isinstance(text, str):
            return str(text) if text is not None else ""
        
        if preserve_markdown:
            # For markdown content, only remove dangerous control characters
            # Don't HTML escape as it breaks markdown formatting
            sanitized = ''.join(char for char in text if ord(char) >= 32 or char in '\t\n\r')
            return sanitized.strip()
        else:
            import html
            # HTML escape to prevent XSS (only for non-markdown fields)
            sanitized = html.escape(text)
            
            # Remove potential command injection characters
            dangerous_chars = ['`', '$', '$(', '${', '|', '&&', '||', ';', '&']
            for char in dangerous_chars:
                sanitized = sanitized.replace(char, '')
            
            return sanitized.strip()
    
    @staticmethod
    def _sanitize_code_content(content: str) -> str:
        """Sanitize code content while preserving structure."""
        if not isinstance(content, str):
            return str(content) if content is not None else ""
        
        # For code content, we're more lenient but still remove obvious injection attempts
        lines = content.split('\n')
        sanitized_lines = []
        
        for line in lines:
            # Remove null bytes and control characters but keep normal code characters
            sanitized_line = ''.join(char for char in line if ord(char) >= 32 or char in '\t\n\r')
            sanitized_lines.append(sanitized_line)
        
        return '\n'.join(sanitized_lines)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get client usage statistics."""
        success_rate = 0.0
        if self._total_requests > 0:
            success_rate = self._successful_requests / self._total_requests
        
        return {
            'total_requests': self._total_requests,
            'successful_requests': self._successful_requests,
            'failed_requests': self._failed_requests,
            'success_rate': success_rate,
            'total_tokens_used': self._total_tokens_used,
            'model_name': self.config.model_name
        }
    
    def test_connection(self) -> bool:
        """Test connection to Gemini API."""
        try:
            test_prompt = "Respond with 'OK' if you can read this message."
            response = self._model.generate_content(test_prompt)
            return response and hasattr(response, 'text') and response.text.strip()
        except Exception as e:
            logger.error(f"Connection test failed: {str(e)}")
            return False
    
    def estimate_tokens(self, text: str) -> int:
        """Estimate token count for a text (rough approximation)."""
        # Rough approximation: 1 token ≈ 4 characters for English text
        # This is just an estimate since we don't have direct access to the tokenizer
        return len(text) // 4

    # ------------------------------------------------------------------
    # Context caching — system prompt + conventions (marker: cache_control)
    # ------------------------------------------------------------------
    # One cache per (model, conventions_hash) that persists across PRs until
    # TTL expires. We cache at the class level (not per-PR) because the
    # conventions block is global.

    _cached_content_cache: Dict[str, Any] = {}

    def get_or_create_cached_content(
        self,
        *,
        system_instruction: str,
        conventions: str,
        ttl_seconds: int,
    ) -> Optional[Any]:
        """Create (or fetch) a Gemini CachedContent for the conventions block.

        Returns None when the caching API isn't available or rejects the
        request (common when the conventions block is below the minimum
        cacheable-token threshold). Callers should fall back to sending the
        block inline when None is returned.
        """
        digest = hashlib.sha256(
            (self.config.model_name + "\n" + conventions).encode("utf-8")
        ).hexdigest()

        # Stamp so we honor TTL even if Gemini's cache is still live.
        cached = GeminiClient._cached_content_cache.get(digest)
        if cached and cached["expires_at"] > time.time():
            return cached["handle"]

        try:
            from google.generativeai import caching  # type: ignore
        except Exception:
            logger.debug("google.generativeai.caching unavailable; skipping cache")
            return None

        try:
            handle = caching.CachedContent.create(
                model=f"models/{self.config.model_name}",
                system_instruction=system_instruction,
                contents=[{"role": "user", "parts": [{"text": conventions}]}],
                ttl=timedelta(seconds=ttl_seconds),
            )
        except Exception as exc:
            logger.info("Prompt caching skipped (likely token minimum): %s", exc)
            return None

        GeminiClient._cached_content_cache[digest] = {
            "handle": handle,
            "expires_at": time.time() + ttl_seconds - 60,  # refresh a minute early
        }
        logger.info("Created Gemini CachedContent for conventions (digest=%s)", digest[:12])
        return handle

    def _model_for_run(
        self,
        *,
        system_instruction: Optional[str] = None,
        cached_content: Any = None,
        tools: Optional[List[Any]] = None,
    ) -> Any:
        """Build a per-call GenerativeModel (honoring cache + tools)."""
        if cached_content is not None:
            try:
                return genai.GenerativeModel.from_cached_content(
                    cached_content=cached_content,
                    tools=tools,
                )
            except Exception as exc:
                logger.info("from_cached_content failed, falling back inline: %s", exc)

        kwargs: Dict[str, Any] = {}
        if system_instruction:
            kwargs["system_instruction"] = system_instruction
        if tools:
            kwargs["tools"] = tools
        return genai.GenerativeModel(self.config.model_name, **kwargs)

    # ------------------------------------------------------------------
    # Structured JSON single-pass review
    # ------------------------------------------------------------------

    def generate_structured_findings(
        self,
        *,
        system_instruction: str,
        conventions: str,
        user_content: str,
        cached_content: Any = None,
        response_schema: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        """Single LLM call that returns a list of structured findings.

        Forces ``response_mime_type=application/json`` so the output is
        directly parseable. Returns ``(findings, usage)`` where ``usage`` is
        ``{"prompt_tokens", "completion_tokens", "total_tokens"}``.
        """
        tools_spec = None
        model = self._model_for_run(
            system_instruction=system_instruction if cached_content is None else None,
            cached_content=cached_content,
            tools=tools_spec,
        )

        gen_config: Dict[str, Any] = {
            **self._generation_config,
            "response_mime_type": "application/json",
        }
        if response_schema is not None:
            gen_config["response_schema"] = response_schema

        # When we're not using a cache, send the conventions block inline.
        # We include a cache_control marker (for portability to Claude) even
        # though Gemini ignores it — downstream tooling may pick it up.
        inline_contents = []
        if cached_content is None:
            inline_contents.append(
                {
                    "role": "user",
                    "parts": [{"text": conventions + "\n\n<!-- cache_control: ephemeral -->"}],
                }
            )
        inline_contents.append({"role": "user", "parts": [{"text": user_content}]})

        with trace_context(
            "gemini.generate_structured",
            run_type="llm",
            inputs={"model": self.config.model_name,
                    "prompt_chars": len(user_content)},
        ) as span:
            response = self._call_with_retry(
                lambda: model.generate_content(
                    inline_contents, generation_config=gen_config
                )
            )
            text = _extract_text(response)
            usage = _extract_usage(response)
            span.report_tokens(
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
                total_tokens=usage.get("total_tokens", 0),
                cost_usd=_estimate_cost(self.config.model_name, usage),
            )
            span.set_outputs({"json_chars": len(text)})

        try:
            data = json.loads(text) if text else {}
        except json.JSONDecodeError:
            logger.warning("Structured output was not valid JSON; returning empty list")
            return [], usage

        findings = data.get("findings") if isinstance(data, dict) else None
        if not isinstance(findings, list):
            return [], usage
        return findings, usage

    # ------------------------------------------------------------------
    # Function-calling loop
    # ------------------------------------------------------------------

    def run_function_calling_loop(
        self,
        *,
        system_instruction: str,
        conventions: str,
        user_content: str,
        tool_declarations: List[Dict[str, Any]],
        dispatch: Callable[[str, Dict[str, Any]], Dict[str, Any]],
        max_iterations: int,
        deadline_ts: Optional[float] = None,
        cached_content: Any = None,
    ) -> Dict[str, Any]:
        """Drive an agentic tool-use loop against Gemini.

        Parameters
        ----------
        tool_declarations
            Plain-dict schemas (see ``AgentTools.as_function_declarations``).
        dispatch
            Callable invoked for each function call. Takes ``(name, args)``
            and returns the tool result as a dict.
        deadline_ts
            Optional wall-clock deadline (``time.time()`` units). If reached
            mid-loop we return ``timed_out=True``.

        Returns a dict containing:
            ``final_text``, ``iterations``, ``timed_out``, ``usage`` (tokens),
            ``tool_calls`` (list of ``{name, arguments}``).
        """
        tools = [{"function_declarations": tool_declarations}]
        model = self._model_for_run(
            system_instruction=system_instruction if cached_content is None else None,
            cached_content=cached_content,
            tools=tools,
        )

        # Seed the chat. When we're not using a cache, prepend conventions.
        preamble = [] if cached_content is not None else [
            {"role": "user",
             "parts": [{"text": conventions + "\n\n<!-- cache_control: ephemeral -->"}]}
        ]
        chat = model.start_chat(history=preamble)
        message: Any = user_content

        agg_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        tool_calls_log: List[Dict[str, Any]] = []
        final_text = ""

        for iteration in range(1, max_iterations + 1):
            if deadline_ts and time.time() >= deadline_ts:
                logger.warning("Agent loop hit deadline at iteration %d", iteration)
                return {
                    "final_text": final_text,
                    "iterations": iteration - 1,
                    "timed_out": True,
                    "usage": agg_usage,
                    "tool_calls": tool_calls_log,
                }

            with trace_context(
                f"gemini.agent_iter_{iteration}",
                run_type="llm",
                inputs={"iteration": iteration},
            ) as span:
                response = self._call_with_retry(lambda: chat.send_message(message))
                usage = _extract_usage(response)
                for key in agg_usage:
                    agg_usage[key] += usage.get(key, 0)
                span.report_tokens(
                    prompt_tokens=usage.get("prompt_tokens", 0),
                    completion_tokens=usage.get("completion_tokens", 0),
                    total_tokens=usage.get("total_tokens", 0),
                    cost_usd=_estimate_cost(self.config.model_name, usage),
                )

                fn_calls = _extract_function_calls(response)
                if not fn_calls:
                    final_text = _extract_text(response)
                    span.set_outputs({"done": True, "text_chars": len(final_text)})
                    return {
                        "final_text": final_text,
                        "iterations": iteration,
                        "timed_out": False,
                        "usage": agg_usage,
                        "tool_calls": tool_calls_log,
                    }
                span.set_outputs({"tool_calls": [fc["name"] for fc in fn_calls]})

            # Resolve tool calls and hand the results back as the next message.
            tool_parts = []
            for call in fn_calls:
                tool_calls_log.append(call)
                result = dispatch(call["name"], call.get("arguments", {}))
                tool_parts.append(
                    {
                        "function_response": {
                            "name": call["name"],
                            "response": {"content": result},
                        }
                    }
                )
            message = tool_parts

        logger.info("Agent loop reached max_iterations=%d without final answer", max_iterations)
        return {
            "final_text": final_text,
            "iterations": max_iterations,
            "timed_out": False,
            "usage": agg_usage,
            "tool_calls": tool_calls_log,
            "max_iterations_reached": True,
        }

    # ------------------------------------------------------------------
    # Retry wrapper
    # ------------------------------------------------------------------

    def _call_with_retry(self, func: Callable[[], Any]) -> Any:
        """Execute ``func`` with rate limiting and smart retry logic.

        - Proactively acquires a rate-limiter slot before each attempt.
        - 429 / quota errors: up to 5 retries, waiting 60-120 s (or the
          server-suggested Retry-After delay when present).
        - 5xx server errors: up to ``config.max_retries`` retries with the
          configured short exponential backoff.
        """
        cfg = self.config
        rate_limit_retries = 5
        server_retries = max(1, cfg.max_retries)

        def _smart_wait(retry_state: Any) -> float:
            exc = retry_state.outcome.exception()
            if isinstance(exc, _RateLimitError):
                suggested = _parse_retry_after(exc)
                if suggested:
                    logger.info("Gemini suggested retry-after=%.0fs", suggested)
                    return suggested
                # Exponential with a 60 s floor so we clear the RPM window.
                return min(60.0 * (2 ** (retry_state.attempt_number - 1)), 120.0)
            # Server error: short exponential
            return min(
                cfg.retry_delay_min * (2 ** retry_state.attempt_number),
                cfg.retry_delay_max,
            )

        max_attempts = max(rate_limit_retries, server_retries)

        @retry(
            stop=stop_after_attempt(max_attempts),
            wait=_smart_wait,
            retry=retry_if_exception_type((_RateLimitError, _RetryableGeminiError)),
            reraise=True,
        )
        def _runner():
            self._rate_limiter.acquire()
            try:
                return func()
            except Exception as exc:
                _classify_and_raise(exc)

        try:
            return _runner()
        except RetryError as exc:
            inner = exc.last_attempt.exception() if exc.last_attempt else exc
            raise inner or exc

    def close(self):
        """Clean up resources."""
        logger.debug("Gemini client closed")


# ---------------------------------------------------------------------------
# Helpers for parsing Gemini responses (module-level, no state)
# ---------------------------------------------------------------------------


def _extract_text(response: Any) -> str:
    """Best-effort extraction of text from a Gemini response."""
    if response is None:
        return ""
    text = getattr(response, "text", None)
    if text:
        return text.strip()
    # Walk candidates[0].content.parts looking for .text
    try:
        parts = response.candidates[0].content.parts
        chunks = [getattr(p, "text", "") for p in parts if getattr(p, "text", "")]
        return "".join(chunks).strip()
    except Exception:
        return ""


def _extract_function_calls(response: Any) -> List[Dict[str, Any]]:
    """Pull function_call entries out of a Gemini response."""
    calls: List[Dict[str, Any]] = []
    try:
        parts = response.candidates[0].content.parts
    except Exception:
        return calls
    for part in parts:
        fn = getattr(part, "function_call", None)
        if not fn or not getattr(fn, "name", None):
            continue
        raw_args = getattr(fn, "args", None)
        args: Dict[str, Any]
        if raw_args is None:
            args = {}
        elif isinstance(raw_args, dict):
            args = dict(raw_args)
        else:
            # google.generativeai returns a proto MapComposite; coerce to dict.
            try:
                args = dict(raw_args)
            except Exception:
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else {}
                except Exception:
                    args = {}
        calls.append({"name": fn.name, "arguments": args})
    return calls


def _extract_usage(response: Any) -> Dict[str, int]:
    """Pull token counts from ``usage_metadata`` when present."""
    meta = getattr(response, "usage_metadata", None)
    if not meta:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    return {
        "prompt_tokens": getattr(meta, "prompt_token_count", 0) or 0,
        "completion_tokens": getattr(meta, "candidates_token_count", 0) or 0,
        "total_tokens": getattr(meta, "total_token_count", 0) or 0,
    }


# Rough per-million-token prices for common models. Used for observability only;
# override via ``GEMINI_COST_USD_PER_MTOK_IN/OUT`` if your tier differs.
_DEFAULT_PRICES = {
    "gemini-2.5-flash": (0.075, 0.30),
    "gemini-2.5-pro": (1.25, 5.00),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-1.5-pro": (1.25, 5.00),
}


def _estimate_cost(model_name: str, usage: Dict[str, int]) -> float:
    import os

    in_override = os.environ.get("GEMINI_COST_USD_PER_MTOK_IN")
    out_override = os.environ.get("GEMINI_COST_USD_PER_MTOK_OUT")
    if in_override and out_override:
        try:
            per_in, per_out = float(in_override), float(out_override)
        except ValueError:
            per_in, per_out = 0.0, 0.0
    else:
        per_in, per_out = _DEFAULT_PRICES.get(model_name, (0.0, 0.0))

    prompt = usage.get("prompt_tokens", 0)
    completion = usage.get("completion_tokens", 0)
    return (prompt / 1_000_000) * per_in + (completion / 1_000_000) * per_out
