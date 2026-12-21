"""Bounded retry contract for a caller-authorized financial news provider."""
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import time


class ProviderHTTPError(Exception):
    """Provider status and Retry-After metadata, without URL or response body."""

    def __init__(self, status: int, retry_after: str | None = None):
        if not 100 <= status <= 599:
            raise ValueError('Invalid provider HTTP status')
        self.status = status
        self.retry_after = retry_after
        super().__init__(f'Provider HTTP {status}')


def retry_delay(value: str | None, fallback: int) -> float:
    if value is None:
        return float(fallback)
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        try:
            when = parsedate_to_datetime(value)
            if when.tzinfo is None:
                return float(fallback)
            seconds = (when - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return float(fallback)
    return max(0.0, min(60.0, seconds))


def bounded_page_call(get_page, cursor, *, attempts=3, sleep=time.sleep):
    if not 1 <= attempts <= 5:
        raise ValueError('Expected one to five attempts')
    for index in range(attempts):
        try:
            return get_page(cursor), index
        except ProviderHTTPError as error:
            retryable = error.status == 429 or 500 <= error.status <= 599
            if not retryable or index == attempts - 1:
                raise
            sleep(retry_delay(error.retry_after, min(2**index, 60)))
