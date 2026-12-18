"""When the camera is armed.

``always`` and ``never`` are what they say. ``windows`` arms the camera
inside any configured window, for example weekdays 08:00-17:00 while the
house is empty and every night 23:00-06:00. A window whose end is earlier
than its start runs past midnight and belongs to the day it starts on.

A manual arm or disarm overrides the schedule until the next time the
scheduled state would change, so disarming in the evening does not leave
the camera off for the night window.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from pisurveil.config import WEEKDAYS, ScheduleConfig, ScheduleWindow, parse_hhmm


def _in_window(window: ScheduleWindow, when: datetime) -> bool:
    start, end = parse_hhmm(window.start), parse_hhmm(window.end)
    minute = when.hour * 60 + when.minute
    today = WEEKDAYS[when.weekday()]
    yesterday = WEEKDAYS[(when.weekday() - 1) % 7]
    if start < end:
        return today in window.days and start <= minute < end
    # Overnight window: the part after midnight belongs to the previous day.
    return (today in window.days and minute >= start) or (yesterday in window.days and minute < end)


class ArmingSchedule:
    def __init__(self, config: ScheduleConfig) -> None:
        self.config = config
        self._override: bool | None = None
        self._override_until_state: bool | None = None

    def scheduled(self, when: datetime) -> bool:
        if self.config.mode == "always":
            return True
        if self.config.mode == "never":
            return False
        return any(_in_window(w, when) for w in self.config.windows)

    def armed(self, when: datetime) -> bool:
        scheduled = self.scheduled(when)
        if self._override is not None:
            # The override lasts until the schedule itself flips.
            if self._override_until_state is None:
                self._override_until_state = scheduled
            if scheduled == self._override_until_state:
                return self._override
            self._override = None
            self._override_until_state = None
        return scheduled

    def override(self, armed: bool, when: datetime) -> None:
        self._override = armed
        self._override_until_state = self.scheduled(when)

    def clear_override(self) -> None:
        self._override = None
        self._override_until_state = None

    @property
    def overridden(self) -> bool:
        return self._override is not None

    def next_change(self, when: datetime, horizon_days: int = 8) -> datetime | None:
        """First minute after ``when`` at which the scheduled state flips."""
        if self.config.mode != "windows":
            return None
        state = self.scheduled(when)
        t = when.replace(second=0, microsecond=0)
        for _ in range(horizon_days * 24 * 60):
            t += timedelta(minutes=1)
            if self.scheduled(t) != state:
                return t
        return None

    def describe(self, when: datetime) -> dict[str, object]:
        nxt = self.next_change(when)
        return {
            "mode": self.config.mode,
            "scheduled": self.scheduled(when),
            "armed": self.armed(when),
            "overridden": self.overridden,
            "next_change": nxt.isoformat() if nxt else None,
            "windows": [{"days": list(w.days), "start": w.start, "end": w.end} for w in self.config.windows],
        }
