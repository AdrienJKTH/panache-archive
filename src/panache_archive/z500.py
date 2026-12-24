"""ERA5's height of the 500 hPa surface for Panache's circulation analogues (Panache's D203).

The part of an episode that the circulation explains is read from the days whose 500 hPa pattern
looked like the episode's. Neither the archive nor Open-Meteo's bucket holds that field, and
ARCO-ERA5 keeps a whole hour of 37 levels per 80 MB chunk: a year asked to the Climate Data Store
(CDS), cut to one level and one area, is a few tens of MB instead.

- **Content**: the geopotential height (m) of 500 hPa, the mean of 00, 06, 12 and 18 UTC, each
  day, on ERA5's values at 1°, from 25° N to 80° N and from 40° W to 60° E: 56 rows by 101
  columns.
- **Requests**: one a month: a whole year's waited 4 h 24 in the CDS queue, a month's a minute.
- **Assets**: one per year, `z500-2021.npz`: `height` (day, row, column) in whole metres (int16),
  `lats` (south first), `lons`, `days` (days since 1970-01-01) and `metadata` (JSON). Read with
  `numpy.load`, without pickle.

Data: Hersbach et al. (2020), ERA5, doi:10.1002/qj.3803, hourly data on pressure levels
(doi:10.24381/cds.bd0915c6), Copernicus Climate Change Service (CC-BY 4.0).
"""

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final, Protocol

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


class Download(Protocol):
    """Fetches the answer to a CDS request into `target`."""

    def __call__(self, request: Request, target: Path, /) -> None: ...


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


def request(year: int, month: int) -> Request:
    """The CDS request for one month. Days the month lacks are ignored."""
    return {
        "product_type": ["reanalysis"],
        "variable": ["geopotential"],
        "pressure_level": [str(LEVEL_HPA)],
        "year": [str(year)],
        "month": [f"{month:02d}"],
        "day": [f"{d:02d}" for d in range(1, 32)],
        "time": [f"{hour:02d}:00" for hour in HOURS],
        "area": [NORTH, WEST, SOUTH, EAST],
        "grid": [STEP, STEP],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


def download(request: Request, target: Path) -> None:
    """Fetch with the key of `CDSAPI_URL` and `CDSAPI_KEY`, or of `~/.cdsapirc`."""
    client = cdsapi.Client(quiet=True, progress=False)
    client.retrieve(DATASET, dict(request), str(target))


def build(
    year: int, out_dir: Path, fetch: Download = download, *, month: int | None = None
) -> Path:
    """Downloads a year (or a month), a month at a time, checks that every hour is there, writes
    the daily means."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / asset_name(year, month)
    months = []
    for number in range(1, 13) if month is None else [month]:
        raw = out_dir / f"{year}-{number:02d}.nc"
        fetch(request(year, number), raw)
        months.append(daily(raw, _expected(year, number)))
        raw.unlink()
        logger.info("%d-%02d read", year, number)
    heights = Heights(
        [day for part in months for day in part.days],
        np.concatenate([part.values for part in months]),
    )
    write(path, heights)
    logger.info("%s: %d days, %.1f MB", path.name, len(heights.days), path.stat().st_size / 1e6)
    return path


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


def _expected(year: int, month: int) -> list[date]:
    first = date(year, month, 1)
    following = date(year + month // 12, month % 12 + 1, 1)
    return [first + timedelta(days=n) for n in range((following - first).days)]
