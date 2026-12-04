"""What the daily step of Panache's 1 km maps of the present has to do (Panache's P7).

The maps are `.days` files of the private dataset's folder `downscaled-live-v1`, named after their
days: `downscaled-<pollutant>-present-<first>-to-<last>.days`. The month under way gets a file a
pass (a day, or the days a missed pass left); once the month is over, its files are joined into
one. A published file is never rewritten, since the quota counts every revision. This module only
reads the folder's file names and says what is missing; the workflow builds, joins and deletes.

A pollutant the day's stations correct (Panache's D140) has `corrected` files instead, drawn and
corrected in one pass up to the stations' ledger's last day. Once it has one, only its corrected
files count: a day mapped before its stations came is mapped again, corrected, and a `present`
file whose days are all held corrected is superseded, to delete.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import pairwise
from typing import Final

ASSET: Final = re.compile(
    r"downscaled-(?P<pollutant>\w+)-(?P<kind>present|corrected)-(?P<first>\d{4}-\d\d-\d\d)"
    r"-to-(?P<last>\d{4}-\d\d-\d\d)\.days"
)
PRESENT: Final = "present"
CORRECTED: Final = "corrected"
FORECAST: Final = re.compile(
    r"downscaled-(?P<pollutant>\w+)-forecast-(?P<first>\d{4}-\d\d-\d\d)"
    r"-to-\d{4}-\d\d-\d\d\.days"
)
KEPT_FORECAST: Final = timedelta(days=1)
"""How old a run's forecast stays: yesterday's, for a reader whose list is an hour old."""


@dataclass(frozen=True, slots=True, order=True)
class Span:
    """A pollutant's days, and the file that holds or will hold them: the stream's, or corrected
    by the day's stations."""

    pollutant: str
    first: date
    last: date
    kind: str = PRESENT

    @property
    def name(self) -> str:
        return f"downscaled-{self.pollutant}-{self.kind}-{self.first}-to-{self.last}.days"


@dataclass(frozen=True, slots=True)
class Join:
    """A month's files to make one, in the order of their days."""

    whole: Span
    parts: tuple[Span, ...]


def present_files(names: Sequence[str]) -> list[Span]:
    """The present's files among `names`, the stream's and the corrected ones, by pollutant and
    days."""
    return sorted(
        Span(
            match["pollutant"],
            date.fromisoformat(match["first"]),
            date.fromisoformat(match["last"]),
            match["kind"],
        )
        for name in names
        if (match := ASSET.fullmatch(name.strip()))
    )


def month_end(day: date) -> date:
    return (day.replace(day=1) + timedelta(days=32)).replace(day=1) - timedelta(days=1)


def counted(files: Sequence[Span], pollutant: str) -> list[Span]:
    """The files that hold a pollutant's days: its corrected ones once it has any."""
    own = [f for f in files if f.pollutant == pollutant]
    fixed = [f for f in own if f.kind == CORRECTED]
    return fixed or own


def missing(names: Sequence[str], today: date) -> list[Span]:
    """The days after each pollutant's last file up to yesterday, a file a month at most. A
    pollutant without any file is left to the catch-up."""
    files = present_files(names)
    found = []
    yesterday = today - timedelta(days=1)
    for pollutant in sorted({f.pollutant for f in files}):
        first = max(f.last for f in counted(files, pollutant)) + timedelta(days=1)
        while first <= yesterday:
            last = min(month_end(first), yesterday)
            found.append(Span(pollutant, first, last))
            first = last + timedelta(days=1)
    return found


def joins(names: Sequence[str], today: date) -> list[Join]:
    """The months over (their last day before `today`) held in several files of one kind that
    follow one another from the month's first day to its last."""
    months: dict[tuple[str, str, date], list[Span]] = {}
    for file in present_files(names):
        key = (file.pollutant, file.kind, file.first.replace(day=1))
        months.setdefault(key, []).append(file)
    found = []
    for (pollutant, kind, first), parts in sorted(months.items()):
        last = month_end(first)
        if last >= today or len(parts) < 2:
            continue
        follow = all(b.first == a.last + timedelta(days=1) for a, b in pairwise(parts))
        if follow and parts[0].first == first and parts[-1].last == last:
            found.append(Join(Span(pollutant, first, last, kind), tuple(parts)))
    return found


def superseded(names: Sequence[str]) -> list[str]:
    """The files whose days are all held better elsewhere, to delete: a stream's file whose
    days the corrected ones hold, and a file within a longer one of its kind (a pass's days
    that a month drawn again holds)."""
    files = present_files(names)
    found = []
    for file in files:
        others = [f for f in files if f.pollutant == file.pollutant and f != file]
        days = [file.first + timedelta(days=n) for n in range((file.last - file.first).days + 1)]
        fixed = [f for f in others if f.kind == CORRECTED]
        by_corrected = file.kind == PRESENT and all(
            any(f.first <= day <= f.last for f in fixed) for day in days
        )
        within = any(
            f.kind == file.kind
            and f.first <= file.first
            and file.last <= f.last
            and (f.last - f.first) > (file.last - file.first)
            for f in others
        )
        if by_corrected or within:
            found.append(file.name)
    return found


def without_forecast(names: Sequence[str], today: date) -> list[str]:
    """The pollutants mapped that have no forecast from today's run."""
    held = {
        match["pollutant"]
        for name in names
        if (match := FORECAST.fullmatch(name.strip()))
        and date.fromisoformat(match["first"]) >= today
    }
    return sorted({f.pollutant for f in present_files(names)} - held)


def stale_forecasts(names: Sequence[str], today: date) -> list[str]:
    """The forecasts of runs older than `KEPT_FORECAST`."""
    return sorted(
        match[0]
        for name in names
        if (match := FORECAST.fullmatch(name.strip()))
        and date.fromisoformat(match["first"]) < today - KEPT_FORECAST
    )
