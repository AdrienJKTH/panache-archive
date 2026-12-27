"""What clock the EEA's live files (E2a) are written in (Panache's D249).

Their hours are meant to start at UTC+1. Some networks send another clock, their local time taken
for a converted one, and the files say nothing of it. Panache measured each file of 2026 against
neighbours known to be right, and by signs no file can bend: ozone follows the sun, and nitrogen
dioxide people's clocks at the changes to and from summer time. A country has one clock, but for a
few stations of North Macedonia and Montenegro. The 30 other countries looked at were at UTC+1.

The validated files (E1a) have clocks of their own, which `stations` does not correct (Panache's
D226, D240). These are 2026's: the clocks change with a year's files, so 2027's are to be measured
once it has three months (`panache-file-clocks`, in Panache).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Final

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class Clock:
    """The hours a file runs ahead of UTC."""

    winter: int
    summer: int
    """In the EU's summer time, from the last Sunday of March to that of October, 01:00 UTC."""


STATED: Final = Clock(1, 1)
"""UTC+1 all year: what the files are meant to be in."""
COUNTRIES: Final[Mapping[str, Clock]] = {
    "HU": Clock(2, 2),
    "IT": Clock(1, 2),
    "LT": Clock(1, 2),
    "LV": Clock(2, 2),
    "ME": Clock(1, 2),
    "MK": Clock(1, 2),
    "RO": Clock(1, 2),
    "RS": Clock(1, 2),
}
"""The countries whose files are not at `STATED`."""
STATIONS: Final[Mapping[str, Clock]] = {
    "ME0008A": Clock(2, 2),
    "MK0034A": STATED,
    "MK0040A": STATED,
    "MK0044A": STATED,
    "MK0045A": STATED,
    "MK0049A": STATED,
    "MK0050A": STATED,
}
"""The stations that are not on their country's clock, by the code their points' names hold."""

_HOUR: Final = np.timedelta64(1, "h")


def clock_of(country: str, sampling_point: str) -> Clock:
    """The clock of the file of `sampling_point`, e.g. SPO-MK0045A_00005_100."""
    for station, clock in STATIONS.items():
        if station in sampling_point:
            return clock
    return COUNTRIES.get(country, STATED)


def to_utc(starts: NDArray[np.datetime64], clock: Clock) -> NDArray[np.datetime64]:
    """The UTC starts of hours written in `clock`. The hour written twice when summer time ends
    becomes the same one twice."""
    winter, summer = starts - clock.winter * _HOUR, starts - clock.summer * _HOUR
    if clock.winter == clock.summer:
        return winter
    warm = np.zeros(starts.shape, np.bool_)
    for year in np.unique(starts.astype("datetime64[Y]").astype(np.int64)) + 1970:
        first, last = summer_time(int(year))
        warm |= (summer >= first) & (summer < last)
    return np.where(warm, summer, winter)


def summer_time(year: int) -> tuple[np.datetime64, np.datetime64]:
    """When the EU's summer time starts and ends, in UTC (Directive 2000/84/EC)."""
    start, end = (np.datetime64(_last_sunday(year, month), "h") for month in (3, 10))
    return start + _HOUR, end + _HOUR


def _last_sunday(year: int, month: int) -> date:
    last = date(year, month, 31)
    return last - timedelta(days=(last.weekday() + 1) % 7)
