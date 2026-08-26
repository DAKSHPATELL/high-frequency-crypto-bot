"""Exception hierarchy for quantlab."""


class QuantlabError(Exception):
    """Base class for every error raised by this package."""


class ConfigError(QuantlabError):
    """Missing or invalid configuration (e.g. absent API key)."""


class ProviderError(QuantlabError):
    """A market-data provider failed to return usable data."""


class RateLimitError(ProviderError):
    """The provider refused the call because a quota was exhausted.

    ``retry_after`` is seconds until the caller may reasonably try again, or
    ``None`` when the limit is a daily one that will not clear soon.
    """

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class QuotaExhaustedError(RateLimitError):
    """The local daily budget is spent; no request was sent upstream."""


class BadResponseError(ProviderError):
    """The provider replied, but the payload was not the expected shape."""


class InsufficientDataError(QuantlabError):
    """Not enough bars to compute the requested indicator or strategy."""
