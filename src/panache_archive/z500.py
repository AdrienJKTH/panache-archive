"""ERA5's height of the 500 hPa surface for Panache's circulation analogues (Panache's D203).

The part of an episode that the circulation explains is read from the days whose 500 hPa pattern
looked like the episode's. Neither the archive nor Open-Meteo's bucket holds that field, and
ARCO-ERA5 keeps a whole hour of 37 levels per 80 MB chunk: a year asked to the Climate Data Store
(CDS), cut to one level and one area, is a few tens of MB instead.

- **Content**: the geopotential height (m) of 500 hPa, the mean of 00, 06, 12 and 18 UTC, each
  day, on ERA5's values at 1°, from 25° N to 80° N and from 40° W to 60° E: 56 rows by 101
  columns.
- **Requests**: three years each, one at a time. The CDS caps a request's cost at 60,000 (a year
  of this one costs 17,520) and refused a second one while one waited (December 2026, its queue
  for this dataset holding 2,442 requests): a request waits hours and runs in minutes. It waits
  on the CDS's side, so a later run takes it up.
- **Assets**: one per year, `z500-2021.npz`: `height` (day, row, column) in whole metres (int16),
  `lats` (south first), `lons`, `days` (days since 1970-01-01) and `metadata` (JSON). Read with
  `numpy.load`, without pickle.

Data: Hersbach et al. (2020), ERA5, doi:10.1002/qj.3803, hourly data on pressure levels
(doi:10.24381/cds.bd0915c6), Copernicus Climate Change Service (CC-BY 4.0).
"""

import json
import logging
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Final, Protocol

import cdsapi
import netCDF4
import numpy as np
from numpy.typing import NDArray

from panache_archive import web, winds

type FloatArray = NDArray[np.float64]
type Request = Mapping[str, object]

logger = logging.getLogger(__name__)

DATASET: Final = "reanalysis-era5-pressure-levels"
DOI: Final = "10.24381/cds.bd0915c6"
LEVEL_HPA: Final = 500
HOURS: Final = (0, 6, 12, 18)
NORTH: Final = 80
SOUTH: Final = 25
WEST: Final = -40
EAST: Final = 60
STEP: Final = 1.0
BOX: Final = winds.Box(
    south=SOUTH,
    west=WEST,
    step=STEP,
    rows=NORTH - SOUTH + 1,
    columns=EAST - WEST + 1,
    tile=20,
)
GRAVITY: Final = 9.80665
"""Standard gravity, m/s²: a geopotential (m²/s²) over it is a geopotential height (m)."""
PLAUSIBLE: Final = (4500.0, 6200.0)
"""Heights outside are not 500 hPa's between 25 and 80° N: the file is not what was asked."""
TOLERANCE_M: Final = 3.0
"""The largest gap to ARCO-ERA5 allowed at any point: it keeps the same reanalysis at 0.25°."""
FIRST_YEAR: Final = 2013
EPOCH: Final = date(1970, 1, 1)
PENDING: Final = ("accepted", "running")
"""The states of a request that has not ended: waiting in the queue, or running."""
DONE: Final = "successful"
POLL_SECONDS: Final = 60.0
MOST_YEARS: Final = 3
"""Years in a request: its cost must stay under the CDS's 60,000."""


@dataclass(frozen=True, slots=True)
class Job:
    """One of the account's requests to the CDS."""

    id: str
    status: str
    request: Request


class Store(Protocol):
    """The CDS account's requests: they wait in its queue whether or not anyone waits for them."""

    def jobs(self) -> Sequence[Job]:
        """The requests for this dataset that wait, run or are done."""
        ...

    def submit(self, request: Request, /) -> str: ...

    def status(self, job: str, /) -> str: ...

    def fetch(self, job: str, target: Path, /) -> None: ...

    def why(self, job: str, /) -> str:
        """What the CDS says of a request that did not succeed."""
        ...


class Cds:
    """The Climate Data Store, with the key of `CDSAPI_URL` and `CDSAPI_KEY`, or of
    `~/.cdsapirc`."""

    def __init__(self, client: Any = None) -> None:
        # cdsapi's client leaves requests on the server when the process ends.
        self._client = client or cdsapi.Client(quiet=True, progress=False).client

    def jobs(self) -> Sequence[Job]:
        listed = self._client.get_jobs(limit=100, sortby="-created", status=[*PENDING, DONE])
        answers = [self._client.get_remote(job).json for job in listed.request_ids]
        return [
            Job(answer["jobID"], answer["status"], answer["metadata"]["request"]["ids"])
            for answer in answers
            if answer["processID"] == DATASET
        ]

    def submit(self, request: Request) -> str:
        return str(self._client.submit(DATASET, dict(request)).request_id)

    def status(self, job: str) -> str:
        return str(self._client.get_remote(job).status)

    def fetch(self, job: str, target: Path) -> None:
        self._client.get_remote(job).download(str(target))

    def why(self, job: str) -> str:
        try:
            self._client.get_remote(job).get_results()
        except Exception as error:  # the client raises the CDS's reason
            return str(error)
        return "no reason given"


@dataclass(frozen=True, slots=True)
class Heights:
    """Daily heights, shaped (day, row, column), with the rows south first."""

    days: Sequence[date]
    values: FloatArray


def asset_name(year: int, month: int | None = None) -> str:
    """Such as `z500-2021.npz`, or `z500-2021-01.npz` for January alone."""
    part = "" if month is None else f"-{month:02d}"
    return f"z500-{year}{part}.npz"


def missing(built: set[str], today: date) -> list[int]:
    """The finished years the release lacks."""
    return [year for year in range(FIRST_YEAR, today.year) if asset_name(year) not in built]


def request(years: Sequence[int], month: int | None = None) -> Request:
    """The CDS request for some years, or one month of each. Days a month lacks are ignored."""
    months = range(1, 13) if month is None else [month]
    return {
        "product_type": ["reanalysis"],
        "variable": ["geopotential"],
        "pressure_level": [str(LEVEL_HPA)],
        "year": [str(year) for year in years],
        "month": [f"{m:02d}" for m in months],
        "day": [f"{d:02d}" for d in range(1, 32)],
        "time": [f"{hour:02d}:00" for hour in HOURS],
        "area": [NORTH, WEST, SOUTH, EAST],
        "grid": [STEP, STEP],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


def build(
    years: Sequence[int],
    out_dir: Path,
    store: Store,
    *,
    month: int | None = None,
    within: float | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> Iterator[Path]:
    """Asks for the years (or one month of each) a few at a time, one request after the other,
    and writes each year's asset, checked to hold every hour. A request already made is taken up.
    After `within` seconds, a request still in the queue is left there for a later run."""
    out_dir.mkdir(parents=True, exist_ok=True)
    known = sorted(store.jobs(), key=lambda job: job.status != DONE)
    started = clock()
    for first in range(0, len(years), MOST_YEARS):
        group = years[first : first + MOST_YEARS]
        wanted = request(group, month)
        found = next((job.id for job in known if job.request == wanted), None)
        job = found or store.submit(wanted)
        asked = f"{group[0]}-{group[-1]}"
        logger.info("%s: request %s %s", asked, job, "taken up" if found else "sent")
        while (status := store.status(job)) in PENDING:
            if within is not None and clock() - started >= within:
                logger.info("%s: still %s, left in the queue for a later run", asked, status)
                return
            sleep(POLL_SECONDS)
        if status != DONE:
            raise RuntimeError(f"the CDS did not answer for {asked} ({status}): {store.why(job)}")
        raw = out_dir / f"z500-{asked}.nc"
        store.fetch(job, raw)
        heights = daily(raw, [day for year in group for day in _expected(year, month)])
        raw.unlink()
        for year in group:
            chosen = [index for index, day in enumerate(heights.days) if day.year == year]
            path = out_dir / asset_name(year, month)
            write(path, Heights([heights.days[i] for i in chosen], heights.values[chosen]))
            logger.info("%s: %d days, %.1f MB", path.name, len(chosen), path.stat().st_size / 1e6)
            yield path


def daily(netcdf: Path, days: Sequence[date]) -> Heights:
    """The daily mean heights of a CDS file that must hold every hour of `days`, once."""
    with netCDF4.Dataset(netcdf) as dataset:
        time = dataset["valid_time"]
        moments = netCDF4.num2date(
            time[:], time.units, only_use_cftime_datetimes=False, only_use_python_datetimes=True
        )
        expected = [datetime(day.year, day.month, day.day, h) for day in days for h in HOURS]
        if np.asarray(moments).tolist() != expected:
            raise ValueError(f"{netcdf.name} does not hold the {len(expected)} hours asked for")
        lats = np.asarray(dataset["latitude"][:], dtype=np.float64)
        lons = np.asarray(dataset["longitude"][:], dtype=np.float64)
        order = np.argsort(lats)
        if not (np.allclose(lats[order], BOX.lats) and np.allclose(lons, BOX.lons)):
            raise ValueError(f"{netcdf.name} is not on the grid asked for")
        geopotential = np.ma.filled(dataset["z"][:].astype(np.float64), np.nan)
    hourly = geopotential.reshape(len(expected), BOX.rows, BOX.columns)[:, order] / GRAVITY
    low, high = PLAUSIBLE
    if not ((hourly >= low) & (hourly <= high)).all():
        raise ValueError(f"{netcdf.name} holds missing or impossible 500 hPa heights")
    return Heights(days, hourly.reshape(len(days), len(HOURS), BOX.rows, BOX.columns).mean(axis=1))


def write(path: Path, heights: Heights) -> None:
    metadata = {
        "source": "era5",
        "variable": "geopotential_height",
        "level_hpa": LEVEL_HPA,
        "unit": "m",
        "hours_utc": list(HOURS),
        "doi": DOI,
        "licence": "CC-BY 4.0",
        "attribution": "Contains modified Copernicus Climate Change Service information.",
    }
    np.savez_compressed(
        path,
        height=np.round(heights.values).astype(np.int16),
        lats=BOX.lats.astype(np.float32),
        lons=BOX.lons.astype(np.float32),
        days=np.array([(day - EPOCH).days for day in heights.days], dtype=np.int32),
        metadata=np.array(json.dumps(metadata)),
    )


def read(path: Path) -> Heights:
    with np.load(path) as asset:
        days = [EPOCH + timedelta(days=int(day)) for day in asset["days"]]
        return Heights(days, asset["height"].astype(np.float64))


def compare(
    path: Path, day: date, fetch: winds.Fetch = web.read, url: str = winds.STORE
) -> FloatArray:
    """The gaps (m) between an asset's day and the same day read from ARCO-ERA5, a second copy of
    ERA5 (four 80 MB chunks)."""
    heights = read(path)
    mine = heights.values[list(heights.days).index(day)]
    store = winds.Store.opened(fetch, BOX, url)
    level = store.levels[winds.LEVELS.index(LEVEL_HPA)]
    theirs = np.zeros((BOX.rows, BOX.columns))
    for hour in HOURS:
        moment = datetime(day.year, day.month, day.day, hour, tzinfo=UTC)
        field = store.chunk(fetch, f"geopotential/{winds.hour_of(moment)}.0.0.0")[level]
        theirs += field[np.ix_(store.rows, store.columns)] / GRAVITY / len(HOURS)
    gaps: FloatArray = np.abs(mine - theirs)
    return gaps


@dataclass(frozen=True, slots=True)
class Verified:
    """What one asset of the release holds, and what is wrong with it."""

    year: int
    days: int
    low: float
    high: float
    step: float
    """The largest mean change from one day to the next, m over the whole grid."""
    problems: Sequence[str]


def verify(paths: Sequence[Path]) -> list[Verified]:
    """Checks the yearly assets of a release, in the order of their years: the layout, every day
    of each year, plausible values, no day repeated, no year missing, and no jump from a year to
    the next larger than the largest within them."""
    found: list[Verified] = []
    last_day: FloatArray | None = None
    for path in sorted(paths):
        year = int(path.stem.removeprefix("z500-"))
        with np.load(path) as asset:
            raw = asset["height"]
            days = [EPOCH + timedelta(days=int(day)) for day in asset["days"]]
            grid = np.array_equal(asset["lats"], BOX.lats) and np.array_equal(
                asset["lons"], BOX.lons
            )
        values = raw.astype(np.float64)
        problems = []
        if raw.dtype != np.int16 or raw.shape[1:] != (BOX.rows, BOX.columns) or not grid:
            problems.append("not the layout or the grid")
        if days != _expected(year, None):
            problems.append("days missing or out of order")
        low, high = float(values.min()), float(values.max())
        if low < PLAUSIBLE[0] or high > PLAUSIBLE[1]:
            problems.append("impossible heights")
        steps = np.abs(np.diff(values, axis=0)).mean(axis=(1, 2))
        if steps.min() == 0:
            problems.append("a day repeated")
        step = float(steps.max())
        if found:
            if year != found[-1].year + 1:
                problems.append("a year missing before it")
            elif last_day is not None and np.abs(values[0] - last_day).mean() > max(
                step, found[-1].step
            ):
                problems.append("a jump from the year before")
        elif year != FIRST_YEAR:
            problems.append(f"the release does not start in {FIRST_YEAR}")
        found.append(Verified(year, len(days), low, high, step, problems))
        last_day = values[-1]
    return found


def _expected(year: int, month: int | None) -> list[date]:
    first = date(year, month or 1, 1)
    last = month or 12
    following = date(year + last // 12, last % 12 + 1, 1)
    return [first + timedelta(days=n) for n in range((following - first).days)]
