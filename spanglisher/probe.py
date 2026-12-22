"""A check that can be slow: run it in the background, cache it, and never wait long for it."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable


class Probe:
    def __init__(self, check: Callable[[], tuple], ttl_s: float, wait_s: float = 1.0,
                 initial: tuple = (False, "still checking")):
        self.check = check
        self.ttl_s = ttl_s
        self.wait_s = wait_s
        self._lock = threading.Lock()
        self._done: threading.Event | None = None
        self._result = initial
        self._at = float("-inf")
        self._generation = 0  # put() makes the answer of an earlier check worthless

    def __call__(self) -> tuple:
        pending = self.start()
        if pending is not None:
            pending.wait(self.wait_s)
        return self._result

    @property
    def result(self) -> tuple:
        return self._result

    def start(self) -> threading.Event | None:
        """Check again if the answer is old. Returns what is set once the latest check is done."""
        with self._lock:
            idle = self._done is None or self._done.is_set()
            if idle and time.monotonic() - self._at >= self.ttl_s:
                self._done = threading.Event()
                threading.Thread(target=self._run, args=(self._done, self._generation), daemon=True).start()
            return self._done

    def put(self, result: tuple) -> None:
        """An answer that is newer than any check under way."""
        with self._lock:
            self._generation += 1
            self._result, self._at, self._done = result, time.monotonic(), None

    def _run(self, done: threading.Event, generation: int) -> None:
        result = (False, "the check failed")
        try:
            result = self.check()
        except Exception as error:  # noqa: BLE001 - shown by the API
            result = (False, str(error))
        finally:
            with self._lock:
                if generation == self._generation:
                    self._result, self._at = result, time.monotonic()
            done.set()
