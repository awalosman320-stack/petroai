"""Tests for the online password gate."""

from __future__ import annotations

import pytest

from petroai.config.access import AttemptTracker, password_matches
from petroai.config.settings import Settings


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_password_matches_exact_only() -> None:
    assert password_matches("Reservoir-2027!", "Reservoir-2027!")
    assert not password_matches("reservoir-2027!", "Reservoir-2027!")
    assert not password_matches("", "Reservoir-2027!")
    assert not password_matches("anything", "")  # no password configured never unlocks
    assert password_matches("Pétrole", "Pétrole")  # non-ASCII works


def test_tracker_locks_after_five_wrong_tries_and_unlocks_after_wait() -> None:
    clock = FakeClock()
    tracker = AttemptTracker(clock=clock)
    for _ in range(4):
        assert not tracker.check("wrong", "right")
        assert not tracker.is_locked()
    assert not tracker.check("wrong", "right")
    assert tracker.is_locked()
    assert tracker.seconds_left() == pytest.approx(60.0)
    # Even the right password is refused while locked.
    assert not tracker.check("right", "right")
    clock.now += 61
    assert not tracker.is_locked()
    assert tracker.check("right", "right")


def test_correct_password_resets_failure_count() -> None:
    tracker = AttemptTracker(clock=FakeClock())
    for _ in range(4):
        tracker.check("wrong", "right")
    assert tracker.check("right", "right")
    assert tracker.failures == 0


def test_app_password_is_secret_and_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PETROAI_APP_PASSWORD", raising=False)
    assert not Settings(_env_file=None).has_app_password  # type: ignore[call-arg]
    monkeypatch.setenv("PETROAI_APP_PASSWORD", "   ")
    assert not Settings(_env_file=None).has_app_password  # type: ignore[call-arg]
    monkeypatch.setenv("PETROAI_APP_PASSWORD", "Reservoir-2027!")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.has_app_password
    assert "Reservoir-2027!" not in repr(settings)
