"""Password gate logic for running PETROAI online.

Kept free of Streamlit so it can be unit-tested. The password itself is never
stored in session state, logged or shown: only a yes/no result is kept.
"""

from __future__ import annotations

import hmac
import time
from collections.abc import Callable
from dataclasses import dataclass, field

MAX_ATTEMPTS = 5
LOCKOUT_SECONDS = 60.0


def password_matches(given: str, expected: str) -> bool:
    """Compare in constant time so the answer does not leak through timing."""
    if not expected:
        return False
    return hmac.compare_digest(given.encode("utf-8"), expected.encode("utf-8"))


@dataclass
class AttemptTracker:
    """Slows down guessing: after MAX_ATTEMPTS wrong tries, wait LOCKOUT_SECONDS."""

    max_attempts: int = MAX_ATTEMPTS
    lockout_seconds: float = LOCKOUT_SECONDS
    failures: int = 0
    locked_until: float = 0.0
    clock: Callable[[], float] = field(default=time.monotonic, repr=False)

    def _now(self) -> float:
        return self.clock()

    def seconds_left(self) -> float:
        """Seconds until another try is allowed (0 when not locked)."""
        return max(0.0, self.locked_until - self._now())

    def is_locked(self) -> bool:
        return self.seconds_left() > 0

    def check(self, given: str, expected: str) -> bool:
        """Return True on the right password; count and lock on wrong ones."""
        if self.is_locked():
            return False
        if password_matches(given, expected):
            self.failures = 0
            return True
        self.failures += 1
        if self.failures >= self.max_attempts:
            self.locked_until = self._now() + self.lockout_seconds
            self.failures = 0
        return False
