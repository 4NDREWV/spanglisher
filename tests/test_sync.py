import threading
from datetime import UTC, datetime, timedelta

import pytest

from spanglisher.jellyfin import JellyfinUnreachable, Session
from spanglisher.sync import (
    PlaybackMonitor,
    PlaybackReport,
    PlaybackTracker,
    PlaybackUnavailable,
    choose_session,
)


class Clock:
    def __init__(self, now: float = 100.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


def report(position_ms, paused=False, age_s=None, session="s", item="i"):
    return PlaybackReport(session, item, position_ms, paused, age_s)


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def tracker(clock):
    return PlaybackTracker(clock)


def test_nothing_reported_means_no_position(tracker):
    assert tracker.position() is None


def test_runs_between_reports(clock, tracker):
    tracker.update(report(10_000))
    clock.now += 3
    assert tracker.position().position_ms == 13_000
    assert not tracker.position().paused


def test_adds_the_age_of_the_check_in(clock, tracker):
    tracker.update(report(10_000, age_s=4.0))
    assert tracker.position().position_ms == 14_000


@pytest.mark.parametrize("age", [-5.0, 31.0, 3600.0, None])
def test_ignores_an_implausible_age_from_clock_skew(tracker, age):
    tracker.update(report(10_000, age_s=age))
    assert tracker.position().position_ms == 10_000


def test_no_age_while_paused(clock, tracker):
    tracker.update(report(10_000, paused=True, age_s=8.0))
    clock.now += 60
    assert tracker.position() == tracker.position()
    assert tracker.position().position_ms == 10_000
    assert tracker.position().paused and not tracker.position().stalled


def test_repeated_identical_report_does_not_jump_back(clock, tracker):
    tracker.update(report(10_000))
    for second in range(1, 11):
        clock.now += 1
        tracker.update(report(10_000, age_s=second))
        assert tracker.position().position_ms == 10_000 + second * 1000


def test_stalls_when_the_player_stops_reporting(clock, tracker):
    tracker.update(report(10_000))
    clock.now += 24
    tracker.update(report(10_000))
    assert tracker.position().position_ms == 34_000
    clock.now += 2
    tracker.update(report(10_000))
    stalled = tracker.position()
    assert stalled.stalled and stalled.paused and stalled.position_ms == 10_000
    clock.now += 100
    assert tracker.position().position_ms == 10_000


def test_recovers_from_a_stall(clock, tracker):
    tracker.update(report(10_000))
    clock.now += 40
    tracker.update(report(11_000))
    assert tracker.position().position_ms == 11_000 and not tracker.position().stalled
    clock.now += 2
    assert tracker.position().position_ms == 13_000


def test_small_drift_is_smoothed(clock, tracker):
    tracker.update(report(10_000))
    clock.now += 5
    tracker.update(report(14_400))  # 600 ms behind our clock
    assert tracker.position().position_ms == 14_700
    clock.now += 5
    tracker.update(report(19_400))
    assert tracker.position().position_ms == 19_550


@pytest.mark.parametrize("target", [60_000, 2_000])
def test_a_seek_takes_effect_at_once(clock, tracker, target):
    tracker.update(report(10_000))
    clock.now += 2
    tracker.update(report(target))
    assert tracker.position().position_ms == target


def test_pause_and_resume_are_exact(clock, tracker):
    tracker.update(report(10_000))
    clock.now += 5
    tracker.update(report(14_500, paused=True))
    assert tracker.position().position_ms == 14_500
    clock.now += 100
    assert tracker.position().position_ms == 14_500
    tracker.update(report(14_600, paused=False, age_s=1.0))
    assert tracker.position().position_ms == 15_600


def test_another_item_starts_over(clock, tracker):
    tracker.update(report(500_000))
    clock.now += 1
    tracker.update(report(501_000, item="next"))
    assert tracker.position().item_id == "next"
    assert tracker.position().position_ms == 501_000
    tracker.update(None)
    assert tracker.position() is None


def test_commands_apply_before_the_player_reports_them(clock, tracker):
    tracker.update(report(10_000))
    clock.now += 2
    tracker.apply_command("pause")
    clock.now += 3
    tracker.update(report(10_000))  # the old report again: keep what we assumed
    assert (tracker.position().position_ms, tracker.position().paused) == (12_000, True)
    tracker.apply_command("seek", 90_000)
    assert tracker.position().position_ms == 90_000 and tracker.position().paused
    tracker.apply_command("play")
    clock.now += 1
    assert tracker.position().position_ms == 91_000
    tracker.update(report(91_400))  # the player confirms; small drift only
    assert tracker.position().position_ms == 91_200


def test_a_player_that_ignores_a_command_wins(clock, tracker):
    tracker.update(report(10_000))
    tracker.apply_command("pause")
    clock.now += 5
    tracker.update(report(15_000))
    assert (tracker.position().position_ms, tracker.position().paused) == (15_000, False)


def session(sid="s", user="ana", item="i", checkin_s=0, media="Video", **kwargs):
    stamp = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=checkin_s)
    return Session(id=sid, user_name=user, item_id=item, media_type=media,
                   last_playback_checkin=stamp, **kwargs)


def test_chooses_the_preferred_user_then_the_latest():
    idle = session("idle", item=None, checkin_s=999)
    music = session("music", media="Audio", checkin_s=999)
    old, new = session("old", "ana", checkin_s=1), session("new", "luis", checkin_s=50)
    everyone = [idle, music, old, new]
    assert choose_session(everyone).id == "new"
    assert choose_session(everyone, "Ana").id == "old"
    assert choose_session(everyone, "nobody").id == "new"
    assert choose_session([idle, music]) is None
    assert choose_session([]) is None


class Player:
    """What the monitor fetches and sends."""

    def __init__(self):
        self.sessions = [session(position_ticks=50_000_000, supports_remote_control=True, can_seek=True)]
        self.fetches = 0
        self.sent = []
        self.fail = False
        self.block: threading.Event | None = None

    def fetch(self):
        self.fetches += 1
        if self.block:
            self.block.wait(5)
        if self.fail:
            raise JellyfinUnreachable("Cannot reach Jellyfin")
        return self.sessions

    def send(self, *args):
        self.sent.append(args)


@pytest.fixture
def player():
    return Player()


def monitor_of(player, clock, **kwargs):
    wall = datetime(2026, 1, 1, tzinfo=UTC).timestamp() + 2
    return PlaybackMonitor(player.fetch, player.send, clock=clock, wall=lambda: wall, **kwargs)


def test_polls_at_most_once_a_second_and_only_when_asked(clock, player):
    monitor = monitor_of(player, clock)
    assert player.fetches == 0
    status = monitor.status()
    assert status.position.position_ms == 7_000 and status.error is None  # 5 s plus 2 s of age
    clock.now += 0.5
    assert monitor.status().position.position_ms == 7_500
    assert player.fetches == 1
    clock.now += 0.6
    monitor.status()
    assert player.fetches == 2


def test_does_not_wait_for_a_slow_server(clock, player):
    player.block = threading.Event()
    monitor = monitor_of(player, clock, max_wait_s=0.05)
    started = datetime.now()
    status = monitor.status()
    assert (datetime.now() - started).total_seconds() < 1
    assert status.position is None and status.error
    clock.now += 5
    monitor.status()
    assert player.fetches == 1  # the slow poll is still the only one
    player.block.set()


def test_a_short_outage_keeps_the_clock_and_a_long_one_reports_it(clock, player):
    monitor = monitor_of(player, clock)
    monitor.status()
    player.fail = True
    clock.now += 2
    assert monitor.status().position.position_ms == 9_000
    clock.now += 20
    status = monitor.status()
    assert status.position is None and "Cannot reach" in status.error


def test_reports_that_nothing_is_playing(clock, player):
    player.sessions = []
    status = monitor_of(player, clock).status()
    assert status.session is None and status.error == "Nothing is playing"


def test_command_goes_to_the_playing_session(clock, player):
    monitor = monitor_of(player, clock)
    monitor.command("seek", 42_000)
    assert player.sent == [("s", "seek", 42_000)]
    assert monitor.status().position.position_ms == 42_000


@pytest.mark.parametrize(
    "change, command, message",
    [
        ({"supports_remote_control": False}, "pause", "remote control"),
        ({"can_seek": False}, "seek", "cannot seek"),
    ],
)
def test_command_refused(clock, player, change, command, message):
    values = {"position_ticks": 0, "supports_remote_control": True, "can_seek": True, **change}
    player.sessions = [session(**values)]
    with pytest.raises(PlaybackUnavailable, match=message):
        monitor_of(player, clock).command(command, 1000)
    assert player.sent == []


def test_command_without_a_session(clock, player):
    player.sessions = []
    with pytest.raises(PlaybackUnavailable, match="Nothing is playing"):
        monitor_of(player, clock).command("pause")
