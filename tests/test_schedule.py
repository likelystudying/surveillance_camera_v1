from __future__ import annotations

from datetime import datetime

from pisurveil.config import ScheduleConfig, ScheduleWindow
from pisurveil.services.schedule import ArmingSchedule

WORKDAY = ScheduleWindow(days=("mon", "tue", "wed", "thu", "fri"), start="08:30", end="17:30")
NIGHT = ScheduleWindow(days=("fri",), start="23:00", end="06:00")
# 2026-12-18 is a Friday.
FRI = datetime(2026, 12, 18)


def at(day: int, hh: int, mm: int = 0) -> datetime:
    return FRI.replace(day=day, hour=hh, minute=mm)


def test_always_and_never():
    assert ArmingSchedule(ScheduleConfig("always")).armed(FRI)
    assert not ArmingSchedule(ScheduleConfig("never")).armed(FRI)


def test_day_window():
    s = ArmingSchedule(ScheduleConfig("windows", (WORKDAY,)))
    assert not s.armed(at(18, 8, 29))
    assert s.armed(at(18, 8, 30))
    assert s.armed(at(18, 17, 29))
    assert not s.armed(at(18, 17, 30))
    assert not s.armed(at(19, 12))  # Saturday


def test_overnight_window_belongs_to_start_day():
    s = ArmingSchedule(ScheduleConfig("windows", (NIGHT,)))
    assert s.armed(at(18, 23, 30))  # Friday night
    assert s.armed(at(19, 5, 59))  # early Saturday, still Friday's window
    assert not s.armed(at(19, 6, 0))
    assert not s.armed(at(19, 23, 30))  # Saturday night not configured
    assert not s.armed(at(18, 2, 0))  # early Friday belongs to Thursday


def test_override_lasts_until_schedule_flips():
    s = ArmingSchedule(ScheduleConfig("windows", (WORKDAY,)))
    s.override(False, at(18, 9))
    assert not s.armed(at(18, 9))
    assert s.overridden
    assert not s.armed(at(18, 12))
    # The window ends at 17:30: the override expires, scheduled state applies.
    assert not s.armed(at(18, 18))
    assert not s.overridden


def test_manual_arm_outside_window():
    s = ArmingSchedule(ScheduleConfig("windows", (WORKDAY,)))
    s.override(True, at(18, 7))
    assert s.armed(at(18, 7, 30))
    assert s.armed(at(18, 9))  # schedule flipped on: override dropped, still armed
    assert not s.overridden
    s.override(True, at(18, 18))
    s.clear_override()
    assert not s.armed(at(18, 18))


def test_next_change():
    s = ArmingSchedule(ScheduleConfig("windows", (WORKDAY,)))
    assert s.next_change(at(18, 9)) == at(18, 17, 30)
    assert s.next_change(at(18, 18)) == datetime(2026, 12, 21, 8, 30)
    assert ArmingSchedule(ScheduleConfig("always")).next_change(FRI) is None


def test_describe():
    s = ArmingSchedule(ScheduleConfig("windows", (WORKDAY, NIGHT)))
    d = s.describe(at(18, 9))
    assert d["armed"] and d["scheduled"] and not d["overridden"]
    assert d["next_change"].startswith("2026-12-18T17:30")
    assert len(d["windows"]) == 2
