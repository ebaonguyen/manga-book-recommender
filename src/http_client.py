"""Shared HTTP plumbing: retries with backoff, Retry-After, rate limiting."""

import logging
import random
import threading
import time

import requests

from config import USER_AGENT

log = logging.getLogger(__name__)

RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_BACKOFF = 60


class ApiError(RuntimeError):
    pass


class RateLimiter:
    """Thread-safe: enforces a minimum gap between requests."""

    def __init__(self, min_interval):
        self.min_interval = min_interval
        self._next_slot = 0.0
        self._lock = threading.Lock()

    def wait(self):
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self.min_interval
        if slot > now:
            time.sleep(slot - now)

    def delay(self, seconds):
        """Pause every thread sharing this limiter (e.g. after a 429)."""
        with self._lock:
            self._next_slot = max(
                self._next_slot, time.monotonic() + seconds
            )


class ApiClient:
    def __init__(self, name, min_interval=0.0, max_retries=5, timeout=30):
        self.name = name
        self.max_retries = max_retries
        self.timeout = timeout
        self.limiter = RateLimiter(min_interval)
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT

    def get_json(self, url, params=None, allow_404=False):
        return self._request("GET", url, allow_404=allow_404, params=params)

    def post_json(self, url, payload):
        return self._request("POST", url, json=payload)

    def _request(self, method, url, allow_404=False, **kwargs):
        for attempt in range(1, self.max_retries + 1):
            self.limiter.wait()

            try:
                response = self.session.request(
                    method, url, timeout=self.timeout, **kwargs
                )
            except requests.RequestException as error:
                if attempt == self.max_retries:
                    raise ApiError(f"{self.name}: {error}") from error
                self._backoff(attempt, reason=str(error))
                continue

            if response.status_code in RETRY_STATUSES:
                if attempt == self.max_retries:
                    raise ApiError(
                        f"{self.name}: HTTP {response.status_code} "
                        f"after {attempt} attempts"
                    )
                self._backoff(
                    attempt,
                    retry_after=response.headers.get("Retry-After"),
                    reason=f"HTTP {response.status_code}",
                )
                continue

            if response.status_code == 404 and allow_404:
                return None

            try:
                response.raise_for_status()
                return response.json()
            except (requests.RequestException, ValueError) as error:
                raise ApiError(f"{self.name}: {error}") from error

        raise ApiError(f"{self.name}: request failed")  # pragma: no cover

    def _backoff(self, attempt, retry_after=None, reason=""):
        try:
            wait = float(retry_after)
        except (TypeError, ValueError):
            wait = min(2**attempt, MAX_BACKOFF)
        wait = min(wait, MAX_BACKOFF * 2) + random.uniform(0, 1)

        log.warning(
            "%s: %s (attempt %d/%d), retrying in %.1fs",
            self.name, reason, attempt, self.max_retries, wait,
        )
        # Shared cooldown: all worker threads back off, and this thread
        # sleeps for it in limiter.wait() at the top of its next attempt.
        self.limiter.delay(wait)
