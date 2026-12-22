"""Turn Jellyfin's periodic position reports into a running playback clock.

Clients check in every 1 to 10 seconds, so the position between reports is extrapolated from an anchor
(position, monotonic time). `PlaybackTracker` is pure logic with an injected clock; `PlaybackMonitor` polls
Jellyfin lazily, only when a phone asks.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime

from .jellyfin import TICKS_PER_MS, JellyfinError, Session

log = logging.getLogger(__name__)

SEEK_THRESHOLD_MS = 1500
STALL_AFTER_S = 25.0
MAX_REPORT_AGE_S = 30.0


@dataclass(frozen=True)
class PlaybackReport:
    session_id: str
    item_id: str
    position_ms: int
    paused: bool
    age_s: float | None = None  # seconds since the player checked in, by our clock


@dataclass(frozen=True)
class PlaybackPosition:
    session_id: str
    item_id: str
    position_ms: int
    paused: bool
    stalled: bool = False


class PlaybackTracker:
    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        *,
        seek_threshold_ms: float = SEEK_THRESHOLD_MS,
        stall_after_s: float = STALL_AFTER_S,
        smoothing: float = 0.5,
    ):
        self._clock = clock
        self.seek_threshold_ms = seek_threshold_ms
        self.stall_after_s = stall_after_s
        self.smoothing = smoothing
        self.clear()

    def clear(self) -> None:
        self._session: tuple[str, str] | None = None
        self._reported: tuple[int, bool] = (0, False)  # the last report as the player sent it
        self._anchor_ms = 0.0
        self._anchor_at = 0.0
        self._changed_at = 0.0
        self._paused = False

    def _stalled(self, now: float) -> bool:
        return not self._paused and now - self._changed_at >= self.stall_after_s

    def _at(self, now: float) -> float:
        # A stalled player is shown where it was last seen, not where the clock would have run to.
        if self._paused or self._stalled(now):
            return self._anchor_ms
        return self._anchor_ms + (now - self._anchor_at) * 1000

    def _anchor(self, position_ms: float, paused: bool, now: float) -> None:
        self._anchor_ms = position_ms
        self._anchor_at = self._changed_at = now
        self._paused = paused

    def update(self, report: PlaybackReport | None) -> None:
        if report is None:
            self.clear()
            return
        now = self._clock()
        session = (report.session_id, report.item_id)
        reported = (report.position_ms, report.paused)
        # An implausible age means the two machines' clocks disagree: count from now instead.
        age = report.age_s if report.age_s is not None and 0 <= report.age_s <= MAX_REPORT_AGE_S else 0.0
        estimate = report.position_ms + (0.0 if report.paused else age * 1000)
        if session != self._session:
            self._session = session
            self._anchor(estimate, report.paused, now)
        elif reported != self._reported:
            drift = estimate - self._at(now)
            exact = (
                report.paused
                or report.paused != self._paused
                or self._stalled(now)
                or abs(drift) > self.seek_threshold_ms
            )
            self._anchor(estimate if exact else estimate - drift * (1 - self.smoothing), report.paused, now)
        # else: the same report again, so the clock keeps running
        self._reported = reported

    def apply_command(self, command: str, position_ms: int | None = None) -> None:
        """Assume a play, pause or seek we sent takes effect, until the player reports otherwise."""
        if self._session is None:
            return
        now = self._clock()
        if command == "seek" and position_ms is not None:
            self._anchor(float(position_ms), self._paused, now)
        elif command in ("play", "pause"):
            self._anchor(self._at(now), command == "pause", now)

    def position(self) -> PlaybackPosition | None:
        if self._session is None:
            return None
        now = self._clock()
        stalled = self._stalled(now)
        return PlaybackPosition(
            session_id=self._session[0],
            item_id=self._session[1],
            position_ms=max(0, round(self._at(now))),
            paused=self._paused or stalled,
            stalled=stalled,
        )


def playing_sessions(sessions: Iterable[Session]) -> list[Session]:
    return [s for s in sessions if s.item_id and s.media_type != "Audio"]


def choose_session(sessions: Iterable[Session], preferred_user: str | None = None) -> Session | None:
    """The session playing something: the preferred user's if any, then the one that checked in last."""
    candidates = playing_sessions(sessions)
    if preferred_user:
        wanted = preferred_user.casefold()
        candidates = [s for s in candidates if (s.user_name or "").casefold() == wanted] or candidates
    oldest = datetime.min.replace(tzinfo=UTC)
    return max(
        candidates,
        key=lambda s: (s.last_playback_checkin or oldest, s.last_activity or oldest),
        default=None,
    )


@dataclass(frozen=True)
class PlaybackStatus:
    session: Session | None = None
    position: PlaybackPosition | None = None
    error: str | None = None  # why there is no position


class PlaybackUnavailable(Exception):
    """A play, pause or seek cannot be carried out; the message says why."""


class PlaybackMonitor:
    """Polls Jellyfin at most once a second, and only when asked, without keeping the caller waiting."""

    def __init__(
        self,
        fetch: Callable[[], list[Session]],
        send: Callable[[str, str, int | None], None],
        *,
        preferred_user: str | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
        min_interval_s: float = 1.0,
        max_wait_s: float = 0.8,
        max_silence_s: float = 10.0,
    ):
        self._fetch = fetch
        self._send = send
        self.preferred_user = preferred_user
        self._clock = clock
        self._wall = wall
        self.min_interval_s = min_interval_s
        self.max_wait_s = max_wait_s
        self.max_silence_s = max_silence_s
        self.tracker = PlaybackTracker(clock)
        self._lock = threading.Lock()
        self._poll_done: threading.Event | None = None
        self._poll_started = float("-inf")
        self._answered = float("-inf")
        self._session: Session | None = None
        self._error: str | None = None

    def _refresh(self) -> None:
        with self._lock:
            idle = self._poll_done is None or self._poll_done.is_set()
            if idle and self._clock() - self._poll_started >= self.min_interval_s:
                self._poll_started = self._clock()
                self._poll_done = threading.Event()
                threading.Thread(target=self._poll, args=(self._poll_done,), daemon=True).start()
            pending = self._poll_done
        if pending is not None:
            pending.wait(self.max_wait_s)

    def _poll(self, done: threading.Event) -> None:
        try:
            sessions = self._fetch()
            with self._lock:
                self._observe(sessions)
        except JellyfinError as error:
            with self._lock:
                self._error = str(error)
        except Exception:
            log.exception("reading Jellyfin sessions failed")
            with self._lock:
                self._error = "Jellyfin sent something unexpected"
        finally:
            done.set()

    def _observe(self, sessions: list[Session]) -> None:
        self._answered = self._clock()
        self._error = None
        session = self._session = choose_session(sessions, self.preferred_user)
        if session is None:
            self.tracker.clear()
        elif session.position_ticks is not None:
            checkin = session.last_playback_checkin
            self.tracker.update(
                PlaybackReport(
                    session_id=session.id,
                    item_id=session.item_id or "",
                    position_ms=session.position_ticks // TICKS_PER_MS,
                    paused=session.is_paused,
                    age_s=self._wall() - checkin.timestamp() if checkin else None,
                )
            )

    def status(self) -> PlaybackStatus:
        self._refresh()
        with self._lock:
            # one failed poll does not interrupt the clock; a lasting failure does
            if self._clock() - self._answered > self.max_silence_s:
                return PlaybackStatus(error=self._error or "Jellyfin has not answered yet")
            session = self._session
            if session is None:
                return PlaybackStatus(error="Nothing is playing")
            position = self.tracker.position()
            if position is None or position.item_id != session.item_id:
                return PlaybackStatus(session, error="The player has not reported its position yet")
            return PlaybackStatus(session, position)

    def command(self, command: str, position_ms: int | None = None) -> None:
        status = self.status()
        session = status.session
        if session is None:
            raise PlaybackUnavailable(status.error or "Nothing is playing")
        device = session.device_name or session.client or "The player"
        if not session.supports_remote_control:
            raise PlaybackUnavailable(f"{device} does not accept remote control")
        if command == "seek" and (position_ms is None or not session.can_seek):
            reason = "seeking needs a position" if position_ms is None else f"{device} cannot seek"
            raise PlaybackUnavailable(reason)
        try:
            self._send(session.id, command, position_ms)
        except JellyfinError as error:
            raise PlaybackUnavailable(str(error)) from error
        with self._lock:
            self.tracker.apply_command(command, position_ms)

    def playing_item_ids(self) -> set[str]:
        """Ask Jellyfin now what is playing anywhere. Empty when it cannot be reached."""
        try:
            return {s.item_id for s in playing_sessions(self._fetch()) if s.item_id}
        except JellyfinError:
            return set()
