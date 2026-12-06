"""Errors raised by boto3 and botocore, classified as conduit ``ProviderFailure``s.

The classification reads class names and the error code and HTTP status of a
``ClientError`` response, so it needs no botocore import. Provider text never leaves
this module: the adapter raises ``ProviderError(classify(error))`` after the handler,
with no cause or context.

- Throttling, service and model availability errors, connection failures and HTTP 429
  or 5xx: ``UNAVAILABLE``.
- Read, connect and model timeouts and HTTP 408: ``TIMEOUT``.
- A ``ValidationException`` whose message is a context-window refusal, on a call or as
  a stream event, and never with a 408, 429 or 5xx status: ``CONTEXT_OVERFLOW``.
- Validation, access, missing resources, credentials and quota errors, and any other
  4xx: ``REJECTED``.
- Anything else: ``UNAVAILABLE``.

Bedrock gives a context-window refusal no code of its own and documents no text for it,
so the message is compared with fixed patterns here, only to choose the class. A
message that matches none stays ``REJECTED``, as an output-limit refusal does.
"""

from __future__ import annotations

import re
from typing import Any

from conduit.core.errors import ProviderFailure

_TIMEOUT_CLASSES = frozenset({"ReadTimeoutError", "ConnectTimeoutError", "TimeoutError"})
_REJECTED_CLASSES = frozenset(
    {
        "NoCredentialsError",
        "KeyRefreshRefused",
        "PartialCredentialsError",
        "CredentialRetrievalError",
        "NoAuthTokenError",
        "NoRegionError",
        "ParamValidationError",
        "ProfileNotFound",
    }
)

# Error codes, lower case with any trailing "exception" removed: botocore reports
# "ThrottlingException" for a call and "throttlingException" for a stream event.
_UNAVAILABLE_CODES = frozenset(
    {
        "throttling",
        "serviceunavailable",
        "internalserver",
        "modelnotready",
        "modelerror",
        "modelstreamerror",
    }
)
_TIMEOUT_CODES = frozenset({"modeltimeout"})

#: The code a context-window refusal comes with, normalised as above.
_OVERFLOW_CODE = "validation"
# Context-window refusals, as Bedrock passes on the model's own text ("The model returned
# the following errors: ..."). Bedrock documents ValidationException (400) and no text
# for it (https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html#API_runtime_Converse_Errors),
# so each pattern was confirmed by a live probe of Converse with a synthetic over-long
# prompt (7 December 2026, ap-southeast-2), and Bedrock's own output-limit refusal ("The
# maximum tokens you requested exceeds the model limit") matches none of them.
_OVERFLOW_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        # Claude, as Anthropic documents it for every model
        # (https://platform.claude.com/docs/en/build-with-claude/context-windows).
        r"\bprompt is too long\b",
        # Amazon Nova.
        r"\binput tokens exceeded\b",
        # Mistral, and the families served through vLLM (Qwen, DeepSeek).
        r"\bmaximum context length is \d+ tokens\b",
        # OpenAI gpt-oss.
        r"\binput length \(\d+\) exceeds model's maximum context length\b",
        # Amazon Titan Text Embeddings, over its token limit. Its character limit is a
        # schema check ("Malformed input request: expected maxLength") and stays REJECTED.
        r"\btoo many input tokens\b",
    )
)


def _overflow(error: BaseException) -> bool:
    """Whether the error's message is a context-window refusal."""
    response: Any = getattr(error, "response", None)
    detail = response.get("Error") if isinstance(response, dict) else None
    message = detail.get("Message") if isinstance(detail, dict) else None
    return isinstance(message, str) and any(p.search(message) for p in _OVERFLOW_PATTERNS)


def _code(error: BaseException) -> tuple[str | None, int | None]:
    response: Any = getattr(error, "response", None)
    if not isinstance(response, dict):
        return None, None
    code = response.get("Error", {}).get("Code")
    status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    normal = str(code).lower().removesuffix("exception") if code else None
    return normal, status if isinstance(status, int) else None


def classify(error: BaseException) -> ProviderFailure:
    """The failure class of an error from a Bedrock call."""
    names = {cls.__name__ for cls in type(error).__mro__}
    if names & _TIMEOUT_CLASSES:
        return ProviderFailure.TIMEOUT
    if names & _REJECTED_CLASSES:
        return ProviderFailure.REJECTED
    code, status = _code(error)
    if code in _TIMEOUT_CODES:
        return ProviderFailure.TIMEOUT
    if code in _UNAVAILABLE_CODES:
        return ProviderFailure.UNAVAILABLE
    if code is not None or status is not None:
        if status == 408:
            return ProviderFailure.TIMEOUT
        if status is not None and (status == 429 or status >= 500):
            return ProviderFailure.UNAVAILABLE
        # A refusal: every retryable code and status has been answered above.
        if code == _OVERFLOW_CODE and _overflow(error):
            return ProviderFailure.CONTEXT_OVERFLOW
        return ProviderFailure.REJECTED
    # Connection failures (EndpointConnectionError, ConnectionClosedError) and anything
    # unrecognised.
    return ProviderFailure.UNAVAILABLE
