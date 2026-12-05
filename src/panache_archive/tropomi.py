"""TROPOMI's tropospheric NO₂ columns over the CAMS domain, a month at a time, on the 0.1° cells
of CAMS (Panache's D143, check D6).

Sentinel-5P's level-2 NO₂ files, one a ~100-minute orbit (~620 MB, 14 a day), are read from the
open bucket `meeo-s5p` (AWS Open Data, eu-central-1, MEEO), where they are served without an
account. The offline stream (`OFFL`, processor 2.8-2.9 in 2025) is used; the Sentinel data
legal notice (https://sentinel.esa.int/documents/247904/690755/Sentinel_Data_Legal_Notice)
makes it free, full and open, redistribution included, with the source named.

- **Which orbits**: Sentinel-5P crosses at 13:30 local time, so Europe (25° W-45° E) lies under
  the swath between about 09:00 and 16:45 UTC. A file is read when its time span meets that
  window; the others are not even downloaded. A day is the date the file starts on.
- **QA**: the product's own recommendation (Product User Manual, S5P-KNMI-L2-0021-MA): pixels
  with `qa_value` above 0.75 only, which drops the cloudy scenes (cloud radiance fraction
  above 0.5), the snow and ice and the failed retrievals. Negative columns are kept: they are
  noise around a clean scene, and dropping them would bias a mean upwards.
- **Cells**: a pixel (5.5 by 3.5 km since August 2019) goes to the 0.1° cell holding its centre,
  on CAMS's grid since 2020 (edges on whole tenths, 30-72° N, 25° W-45° E: 420 by 700 cells). A
  day's value is the mean of the pixels that fell in the cell over its overpasses, and their
  number is kept.
- **Unit**: 10¹⁵ molecules cm⁻² (1 mol m⁻² = 6.022e4 of them).

One asset per month, `tropomi-no2-<year>-<month>.npz` of the release `tropomi-v1`: `mean`
(float32, NaN where no pixel passed) and `count` (uint16), both shaped (day, row, column) with
rows from the south, and `about` (JSON: unit, grid, QA, files, processor versions).
"""

import calendar
import json
import logging
import re
import shutil
import threading
import urllib.request
import xml.etree.ElementTree as ElementTree
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final
from urllib.parse import quote

import netCDF4
import numpy as np
from numpy.typing import NDArray

from panache_archive import web
from panache_archive.grid import DOWNSCALED_DOMAIN as DOMAIN

FloatArray = NDArray[np.float64]

RELEASE: Final = "tropomi-v1"
BUCKET: Final = "https://meeo-s5p.s3.amazonaws.com"
STREAM: Final = "OFFL/L2__NO2___"
"""The offline level-2 NO₂ files: `<stream>/<year>/<month>/<day>/S5P_OFFL_L2__NO2____...nc`."""
FIRST_YEAR: Final = 2019
"""The first year of the 5.5 by 3.5 km pixels (from August 2019)."""
STEP: Final = 0.1
ROWS: Final = round((DOMAIN.north - DOMAIN.south) / STEP)
COLUMNS: Final = round((DOMAIN.east - DOMAIN.west) / STEP)
QA_MIN: Final = 0.75
"""Pixels whose `qa_value` is above this are kept (the product's recommendation)."""
MOLECULES: Final = 6.02214076e19 / 1e15
"""10¹⁵ molecules cm⁻² in one mol m⁻²."""
WINDOW: Final = (9.0, 16.75)
"""Hours of the UTC day, within which a Sentinel-5P orbit can see the CAMS domain at 13:30 local."""
WORKERS: Final = 4
"""Orbits downloaded and read at once: each is ~620 MB on the runner's disk and ~100 MB read."""
SETTLED_DAYS: Final = 14
"""A month is built once its last day is this old: the offline stream is complete within days."""
ORBIT_FILE: Final = re.compile(
    r"S5P_OFFL_L2__NO2____(?P<start>\d{8}T\d{6})_(?P<end>\d{8}T\d{6})_(?P<orbit>\d{5})"
    r"_(?P<collection>\d\d)_(?P<processor>\d{6})_\d{8}T\d{6}\.nc"
)
ATTRIBUTION: Final = (
    "Contains modified Copernicus Sentinel-5P data (ESA, the European Union), tropospheric NO2 "
    "level-2 offline product, read from the AWS Open Data bucket of MEEO and binned by Panache."
)

logger = logging.getLogger(__name__)

NETCDF_LOCK: Final = threading.Lock()
"""netCDF-C and HDF5 are not thread-safe: two orbits read at once crashed the first run (exit 139).
The downloads and the binning run in parallel; the files are opened one at a time."""

Fetch = Callable[[str], bytes]
"""Answers a URL with its body."""
Download = Callable[[str, Path], None]
"""Writes a URL's body to a file."""


@dataclass(frozen=True, slots=True)
class Orbit:
    key: str
    start: datetime
    end: datetime
    processor: str
    """The processor's version in the file's name: `020800` is 2.8.0."""

    @property
    def url(self) -> str:
        return f"{BUCKET}/{quote(self.key)}"

    def sees_europe(self) -> bool:
        """Whether the orbit's time span meets `WINDOW` of its starting day."""
        midnight = self.start.replace(hour=0, minute=0, second=0, microsecond=0)
        first = midnight + timedelta(hours=WINDOW[0])
        last = midnight + timedelta(hours=WINDOW[1])
        return self.start < last and self.end > first


@dataclass(frozen=True, slots=True)
class Pixels:
    """The valid pixels of one orbit inside the domain."""

    lat: FloatArray
    lon: FloatArray
    column: FloatArray
    """10¹⁵ molecules cm⁻²."""


@dataclass(slots=True)
class Binned:
    """Sums and pixel counts on the domain's cells, rows from the south."""

    total: FloatArray
    count: NDArray[np.int64]

    @classmethod
    def empty(cls) -> "Binned":
        return cls(np.zeros((ROWS, COLUMNS)), np.zeros((ROWS, COLUMNS), dtype=np.int64))

    def add(self, other: "Binned") -> None:
        self.total += other.total
        self.count += other.count

    def mean(self) -> NDArray[np.float32]:
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(self.count > 0, self.total / np.maximum(self.count, 1), np.nan)
        return mean.astype(np.float32)


@dataclass(frozen=True, slots=True)
class TropomiJob:
    year: int
    month: int

    @property
    def asset_name(self) -> str:
        return f"tropomi-no2-{self.year}-{self.month:02d}.npz"

    @property
    def days(self) -> int:
        return calendar.monthrange(self.year, self.month)[1]


def plan(years: Sequence[int], built: set[str], today: date) -> list[TropomiJob]:
    """The settled months of `years` the release lacks, oldest first."""
    jobs = []
    for year in sorted(years):
        for month in range(1, 13):
            job = TropomiJob(year, month)
            last = date(year, month, job.days)
            if job.asset_name not in built and last + timedelta(days=SETTLED_DAYS) <= today:
                jobs.append(job)
    return jobs


def parse_listing(body: bytes) -> list[tuple[str, int]]:
    """The keys and sizes of an S3 listing (`ListObjectsV2`)."""
    root = ElementTree.fromstring(body)
    namespace = {"s3": root.tag.partition("}")[0].lstrip("{")}
    return [
        (key, int(size))
        for item in root.findall("s3:Contents", namespace)
        if (key := item.findtext("s3:Key", namespaces=namespace))
        and (size := item.findtext("s3:Size", namespaces=namespace))
    ]


def orbits_of(day: date, fetch: Fetch) -> list[Orbit]:
    """The orbits of `day` that see Europe, by start."""
    prefix = f"{STREAM}/{day:%Y/%m/%d}/"
    found = []
    for key, _ in parse_listing(fetch(f"{BUCKET}/?list-type=2&prefix={quote(prefix)}")):
        match = ORBIT_FILE.fullmatch(key.rpartition("/")[2])
        if match is None:
            continue
        orbit = Orbit(
            key=key,
            start=_instant(match["start"]),
            end=_instant(match["end"]),
            processor=match["processor"],
        )
        if orbit.sees_europe():
            found.append(orbit)
    return sorted(found, key=lambda orbit: orbit.start)


def _instant(text: str) -> datetime:
    return datetime.strptime(text, "%Y%m%dT%H%M%S").replace(tzinfo=UTC)


def read_pixels(path: Path) -> Pixels:
    """The orbit file's pixels with a QA above `QA_MIN` and a centre inside the domain."""
    with netCDF4.Dataset(path) as dataset:
        product = dataset.groups["PRODUCT"]
        column = product["nitrogendioxide_tropospheric_column"]
        if column.units != "mol m-2":
            raise ValueError(f"the column is in {column.units!r}, not mol m-2")
        lat = np.ma.filled(product["latitude"][0], np.nan).astype(np.float64)
        lon = np.ma.filled(product["longitude"][0], np.nan).astype(np.float64)
        quality = np.ma.filled(product["qa_value"][0], 0.0).astype(np.float64)
        values = np.ma.filled(column[0], np.nan).astype(np.float64)
    if np.nanmax(quality, initial=0.0) > 1.0:
        quality = quality / 100.0  # the unscaled bytes of an older file
    keep = (
        (quality > QA_MIN)
        & np.isfinite(values)
        & (lat >= DOMAIN.south)
        & (lat < DOMAIN.north)
        & (lon >= DOMAIN.west)
        & (lon < DOMAIN.east)
    )
    return Pixels(lat[keep], lon[keep], values[keep] * MOLECULES)


def bin_pixels(pixels: Pixels) -> Binned:
    """The pixels summed on the domain's 0.1° cells by their centres."""
    rows = np.floor(np.round((pixels.lat - DOMAIN.south) / STEP, 9)).astype(np.intp)
    columns = np.floor(np.round((pixels.lon - DOMAIN.west) / STEP, 9)).astype(np.intp)
    inside = (rows >= 0) & (rows < ROWS) & (columns >= 0) & (columns < COLUMNS)
    flat = rows[inside] * COLUMNS + columns[inside]
    size = ROWS * COLUMNS
    total = np.bincount(flat, weights=pixels.column[inside], minlength=size)
    count = np.bincount(flat, minlength=size)
    return Binned(total.reshape(ROWS, COLUMNS), count.reshape(ROWS, COLUMNS).astype(np.int64))


def download(url: str, destination: Path) -> None:
    """Streams `url` to `destination`, again after a lost connection."""
    for attempt in range(1, web.ATTEMPTS + 1):
        try:
            with (
                urllib.request.urlopen(url, timeout=web.TIMEOUT_SECONDS) as answer,
                destination.open("wb") as target,
            ):
                shutil.copyfileobj(answer, target, length=1 << 22)
            return
        except OSError as error:
            if attempt == web.ATTEMPTS:
                raise
            logger.warning("%s on attempt %d of %d", error, attempt, web.ATTEMPTS)


def read_one(
    orbit: Orbit, workdir: Path, fetch_file: Download, read: Callable[[Path], Pixels] = read_pixels
) -> Binned:
    """One orbit downloaded, binned and deleted."""
    path = workdir / orbit.key.rpartition("/")[2]
    try:
        fetch_file(orbit.url, path)
        with NETCDF_LOCK:
            pixels = read(path)
        return bin_pixels(pixels)
    finally:
        path.unlink(missing_ok=True)


def build(
    job: TropomiJob,
    out: Path,
    workdir: Path,
    fetch: Fetch = web.read,
    fetch_file: Download = download,
    read: Callable[[Path], Pixels] = read_pixels,
) -> Path:
    """The month's asset, written to `out`."""
    first = date(job.year, job.month, 1)
    days = [first + timedelta(days=offset) for offset in range(job.days)]
    listed = [(day, orbit) for day in days for orbit in orbits_of(day, fetch)]
    if not listed:
        raise ValueError(f"{job.asset_name}: the bucket lists no orbit over Europe")
    workdir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    binned = [Binned.empty() for _ in days]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results = pool.map(lambda item: read_one(item[1], workdir, fetch_file, read), listed)
        for (day, _), one in zip(listed, results, strict=True):
            binned[day.day - 1].add(one)
    about = {
        "unit": "1e15 molecules cm-2",
        "variable": "nitrogendioxide_tropospheric_column",
        "grid": {
            "south": DOMAIN.south,
            "west": DOMAIN.west,
            "step": STEP,
            "rows": ROWS,
            "columns": COLUMNS,
        },
        "first_day": first.isoformat(),
        "qa_value_above": QA_MIN,
        "window_utc_hours": WINDOW,
        "orbits": len(listed),
        "processors": sorted({orbit.processor for _, orbit in listed}),
        "attribution": ATTRIBUTION,
    }
    path = out / job.asset_name
    np.savez_compressed(
        path,
        mean=np.stack([one.mean() for one in binned]),
        count=np.stack([np.minimum(one.count, np.iinfo(np.uint16).max) for one in binned]).astype(
            np.uint16
        ),
        about=json.dumps(about),
    )
    return path
