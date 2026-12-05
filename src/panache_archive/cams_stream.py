"""CAMS Europe's year under way, kept as one `.cells` asset a pollutant (Panache's D142).

The reanalysis comes months late, so the days since its last year come from Open-Meteo's open-data
bucket, which stitches the first 24 hours of each of CAMS Europe's daily runs into
`data/cams_europe/<variable>/chunk_N.om`: chunk N holds the 193 hours from N x 193 hours after
1970-01-01 00 UTC, as `[row from the north, column, hour]` on the map's cells (420 by 700 since
2020), from 12 December 2023. Panache's backend read a new place's year under way from those
chunks, one cell at a time, which took ~1,390 requests and 4.5 to 5.5 s (D137). Here the days of the
year under way are summed up once for the whole domain and written in the `.cells` format
(`cells`, D66), one cell a frame, so that a place's year takes two small requests a pollutant,
as its record of validated years does (D134).

An asset holds a year from 1 January to its last whole day, named after it:
`cams-stream-pm10-2026-to-2026-12-03.cells`. A published file never changes: each run builds the
year again, from the bucket, up to the last whole day it holds, publishes the new file, and
deletes the earlier one. The backend reads the days after the asset from the bucket (the stream's
last few days), and takes a day of the asset where both have it: they are the same hours summed up
by the same rules (UTC days, 75 % of the hours for a daily mean; 6 hours for an 8-hour mean and 18
such means for the day's maximum; each 8-hour mean belongs to the day it ends), so the asset holds
what the backend would have computed.

The days are the stream's first days of each run: forecasts, not the reanalysis (D80), and so they
are kept apart from `cams-europe-v1`, whose assets are the reanalysis. Each file is private
(`private`): what Panache computes is not published (D114).
"""

import asyncio
import logging
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import numpy as np

from panache_archive import cells
from panache_archive.check import EUROPE_PLACES, Place
from panache_archive.daily import HOURS_PER_DAY, daily_max_8h_means, daily_means
from panache_archive.era5 import HttpBucket
from panache_archive.grid import FloatArray, nearest
from panache_archive.variables import Statistic, Variable, statistics

RELEASE: Final = "cams-europe-stream-v1"
BASE_URL: Final = "https://openmeteo.s3.amazonaws.com/data/cams_europe"
CHUNK_HOURS: Final = 193
"""The hours of each `chunk_N.om`, counted from 1970-01-01 00 UTC (the bucket's
`chunk_time_length`)."""
FIRST_DAY: Final = date(2023, 12, 12)
"""The stream's first whole day: its first chunk (`chunk_2450`) starts at 02 UTC on the 11th."""
FIRST_LAT: Final = 30.05
FIRST_LON: Final = -24.95
STEP: Final = 0.1
ROWS: Final = 420
COLUMNS: Final = 700
"""The map's cells, the whole domain's CAMS grid since 2020, as the reanalysis's assets have it."""
CELLS_PER_FRAME: Final = 1
"""A pollutant's year under way at a cell in one frame, ~1 KB: two small requests read it."""
BAND_ROWS: Final = 14
"""Rows from the south read at a time: a pollutant's hours over them take ~0.7 GB."""
FORECAST_DAYS: Final = 3
"""Days past today that the stream's last chunk holds, from the latest run."""
PROBE: Final = (231, 273)
"""Row from the north and column of Paris's cell, where the last hour is looked
for."""
LICENCE: Final = "CC-BY-4.0"
ATTRIBUTION: Final = (
    "Contains modified Copernicus Atmosphere Monitoring Service information [2026]. Neither the "
    "European Commission nor ECMWF is responsible for any use that may be made of the "
    "Copernicus information or data it contains. Data by Open-Meteo.com (CC-BY 4.0)."
)
ASSET: Final = re.compile(
    r"cams-stream-(?P<variable>[a-z0-9_]+)-(?P<year>\d{4})-to-(?P<last>\d{4}-\d{2}-\d{2})\.cells"
)
EPOCH: Final = datetime(1970, 1, 1, tzinfo=UTC)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class StreamJob:
    """One asset: a pollutant's days of a year from 1 January to `last_day`."""

    variable: Variable
    year: int
    last_day: date

    @property
    def asset_name(self) -> str:
        return f"cams-stream-{self.variable.value}-{self.year}-to-{self.last_day.isoformat()}.cells"

    @property
    def first_day(self) -> date:
        return date(self.year, 1, 1)

    @property
    def days(self) -> int:
        return (self.last_day - self.first_day).days + 1


def open_bucket() -> HttpBucket:
    """Open-Meteo's CAMS Europe stream, over HTTPS: to enter with `async with`."""
    return HttpBucket(BASE_URL)


def hour_of(day: date) -> int:
    """Hours from 1970 to the start of `day`, UTC."""
    return (datetime(day.year, day.month, day.day, tzinfo=UTC) - EPOCH) // timedelta(hours=1)


def day_of(hour: int) -> date:
    """The UTC day that hour since 1970 falls in."""
    return (EPOCH + timedelta(hours=hour)).date()


async def last_whole_day(bucket: Any, variable: Variable, today: date) -> date | None:
    """The last day of the stream that is final for `variable`, `None` when it has none.

    The stream's last hours are the latest run's forecast, up to three days past today (seen on
    2026-12-04: hours to the 7th), which the next run replaces: only the days before `today` are
    its runs' first days. Looked for at Paris's cell, in the chunks the latest hours lie in; the
    last chunk is part empty (NaN) and the next one is not there yet.
    """
    row, column = PROBE
    newest = hour_of(today + timedelta(days=FORECAST_DAYS + 1)) // CHUNK_HOURS
    for chunk in range(newest, newest - 3, -1):
        path = f"{variable.value}/chunk_{chunk}.om"
        if not await bucket.exists(path):
            continue
        values = await bucket.read(
            path, slice(row, row + 1), slice(column, column + 1), slice(0, CHUNK_HOURS)
        )
        found = np.flatnonzero(~np.isnan(values[0, 0]))
        if found.size:
            # Hour h is the last of its day when (h + 1) is a multiple of 24.
            whole = day_of(chunk * CHUNK_HOURS + int(found[-1]) + 1 - HOURS_PER_DAY)
            return min(whole, today - timedelta(days=1))
    return None


def plan(
    last_days: Mapping[Variable, date | None], built: set[str]
) -> tuple[list[StreamJob], list[str]]:
    """The assets the release lacks, and the earlier ones they supersede, given each pollutant's
    last whole day in the stream. A pollutant is planned for the year of its last whole day, which
    must start in the stream (a year's first days come from the stream or the reanalysis, never
    both: the year before is the archive's)."""
    jobs: list[StreamJob] = []
    superseded: list[str] = []
    for variable, last_day in last_days.items():
        if last_day is None:
            continue
        job = StreamJob(variable, last_day.year, last_day)
        if job.asset_name not in built:
            jobs.append(job)
        for name in sorted(built):
            found = ASSET.fullmatch(name)
            if (
                found is not None
                and found["variable"] == variable.value
                and int(found["year"]) == job.year
                and name != job.asset_name
            ):
                superseded.append(name)
    return jobs, superseded


async def hours(
    bucket: Any, variable: Variable, first: int, end: int, rows: slice, cols: slice
) -> FloatArray:
    """`[hour, row from the south, column]` of `variable` for the hours `[first, end)` since 1970,
    `rows` counted from the north as the chunks are; NaN where the stream has none (a chunk the
    bucket lacks, the last one part empty)."""

    async def part(chunk: int) -> FloatArray:
        start = chunk * CHUNK_HOURS
        low, high = max(first, start) - start, min(end, start + CHUNK_HOURS) - start
        path = f"{variable.value}/chunk_{chunk}.om"
        if not await bucket.exists(path):
            logger.warning("%s is not in the bucket: %d hours missing", path, high - low)
            return np.full((rows.stop - rows.start, cols.stop - cols.start, high - low), np.nan)
        return np.asarray(await bucket.read(path, rows, cols, slice(low, high)), dtype=np.float64)

    chunks = range(first // CHUNK_HOURS, (end - 1) // CHUNK_HOURS + 1)
    values = np.concatenate(await asyncio.gather(*(part(c) for c in chunks)), axis=2)
    if values.shape[2] != end - first:
        raise ValueError(f"{variable}: {values.shape[2]} hours, expected {end - first}")
    return np.transpose(values[::-1], (2, 0, 1))


def daily(variable: Variable, hourly: FloatArray) -> list[FloatArray]:
    """The daily statistics of `variable` from `[hour, ...]` values that start a day before the
    first day: the mean, and for ozone the day's highest 8-hour mean too, which needs the evening
    before the first day."""
    evening, days = hourly[:HOURS_PER_DAY], hourly[HOURS_PER_DAY:]
    found = {Statistic.MEAN: daily_means(days)}
    if Statistic.MAX_8H_MEAN in statistics(variable):
        found[Statistic.MAX_8H_MEAN] = daily_max_8h_means(days, evening)
    return [found[statistic] for statistic in statistics(variable)]


async def build(
    job: StreamJob,
    out_dir: Path,
    bucket: Any,
    *,
    band_rows: int = BAND_ROWS,
    rows: int = ROWS,
    columns: int = COLUMNS,
) -> Path:
    """Build `job`'s asset in `out_dir`; returns its path. The file is written as it is computed,
    a band of rows after another, so that it never holds the domain's hours at once."""
    if band_rows < 1:
        raise ValueError(f"bands of {band_rows} rows hold nothing")
    header = cells.Header(
        statistics=len(statistics(job.variable)),
        cells_per_frame=CELLS_PER_FRAME,
        first_lat=FIRST_LAT,
        first_lon=FIRST_LON,
        step=STEP,
        rows=rows,
        columns=columns,
        first_day=job.first_day,
        days=job.days,
    )
    # From the day before, for ozone's 8-hour means of the first day.
    first = hour_of(job.first_day) - HOURS_PER_DAY
    end = hour_of(job.last_day) + HOURS_PER_DAY
    started = time.monotonic()

    blocks: list[list[cells.IntArray]] = []
    for south in range(0, rows, band_rows):
        top = min(south + band_rows, rows)
        # Rows from the south `south` to `top` are, from the north, `rows - top` to `rows - south`.
        read = await hours(
            bucket, job.variable, first, end, slice(rows - top, rows - south), slice(0, columns)
        )
        blocks.append(_blocks(daily(job.variable, read)))
        logger.info("%s: rows %d to %d read", job.asset_name, south, top)
    logger.info("%s: read in %.0f s", job.asset_name, time.monotonic() - started)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / job.asset_name
    cells.write_frames(
        path, header, (block for band in blocks for block in band), metadata=_metadata(job)
    )
    logger.info("%s: %.1f MB", path.name, path.stat().st_size / 1e6)
    return path


@dataclass(frozen=True, slots=True)
class Agreement:
    """An asset's days at a place against the stream's own hours at the same cell."""

    place: str
    statistic: Statistic
    days: int
    worst: float
    """The largest difference, in μg/m³, over the days both hold."""
    only_one: int
    """Days that one side has and the other lacks."""

    @property
    def agrees(self) -> bool:
        return self.only_one == 0 and self.worst <= ROUNDING


ROUNDING: Final = 0.005 + 1e-9
"""The asset keeps hundredths: half a hundredth is rounding, more is a mistake."""


async def check(
    asset: Path, bucket: Any, places: Sequence[Place] = EUROPE_PLACES
) -> list[Agreement]:
    """The asset against the bucket's hours read at each place's cell alone, summed up by the
    same rules: it tells the frames hold the cells, rows and days they should."""
    header = cells.read_header(asset)
    variable = Variable(cells.read_metadata(asset)["variable"])
    last_day = header.first_day + timedelta(days=header.days - 1)
    first = hour_of(header.first_day) - HOURS_PER_DAY
    end = hour_of(last_day) + HOURS_PER_DAY
    agreements: list[Agreement] = []
    for place in places:
        row, column = nearest(header.lats, place.lat), nearest(header.lons, place.lon)
        north = header.rows - 1 - row
        read = await hours(
            bucket, variable, first, end, slice(north, north + 1), slice(column, column + 1)
        )
        held = cells.to_values(cells.read_cell(asset, row, column), header.scale)
        for statistic, reference in zip(
            statistics(variable), daily(variable, read[:, 0, 0:1]), strict=True
        ):
            mine = held[statistics(variable).index(statistic)]
            ours, theirs = np.isnan(mine), np.isnan(reference[:, 0])
            both = ~(ours | theirs)
            worst = float(np.abs(mine[both] - reference[both, 0]).max()) if both.any() else 0.0
            agreements.append(
                Agreement(place.name, statistic, int(both.sum()), worst, int((ours ^ theirs).sum()))
            )
    return agreements


def render(asset_name: str, agreements: Sequence[Agreement]) -> str:
    """A Markdown table, for a run's summary."""
    lines = [
        f"### `{asset_name}` against the stream's hours at five cells",
        "",
        "| Place | Statistic | Days | Largest difference | Days only one side has | |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {a.place} | {a.statistic.value} | {a.days} | {a.worst:.3f} | {a.only_one} "
        f"| {'✓' if a.agrees else '✗'} |"
        for a in agreements
    ]
    return "\n".join(lines) + "\n"


def _blocks(columns: Sequence[FloatArray]) -> list[cells.IntArray]:
    """The frames of a band of rows, `(statistic, 1, day)` each, row by row, west to east."""
    hundredths = np.stack([cells.to_hundredths(values) for values in columns])
    by_cell = np.ascontiguousarray(hundredths.transpose(2, 3, 0, 1))
    return [
        by_cell[row, column][:, None, :]
        for row in range(by_cell.shape[0])
        for column in range(by_cell.shape[1])
    ]


def _metadata(job: StreamJob) -> dict[str, Any]:
    return {
        "source": "cams-stream",
        "variable": job.variable.value,
        "unit": "μg/m³",
        "statistics": [statistic.value for statistic in statistics(job.variable)],
        "stream": "CAMS Europe's daily runs, their first 24 hours (forecasts, not the reanalysis)",
        "days": f"UTC, {job.first_day.isoformat()} to {job.last_day.isoformat()}",
        "box": {"south": 30.0, "north": 72.0, "west": -25.0, "east": 45.0},
        "bucket": BASE_URL,
        "licence": LICENCE,
        "attribution": ATTRIBUTION,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
