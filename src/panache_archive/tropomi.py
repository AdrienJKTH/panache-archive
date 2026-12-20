"""TROPOMI's level-2 products over the CAMS domain, a month at a time, on the 0.1° cells of CAMS:
the tropospheric NO₂ column (Panache's D143, check D6), and the total CO column and the UV aerosol
index (Panache's D161, the independent reference of the smoke calls).

Sentinel-5P's level-2 files, one a ~100-minute orbit and a product (~620 MB for NO₂, 14 a day),
are read from the open bucket `meeo-s5p` (AWS Open Data, eu-central-1, MEEO), where they are
served without an account. The offline stream (`OFFL`) is used; the Sentinel data legal notice
(https://sentinel.esa.int/documents/247904/690755/Sentinel_Data_Legal_Notice) makes it free,
full and open, redistribution included, with the source named.

- **Which orbits**: Sentinel-5P crosses at 13:30 local time, so Europe (25° W-45° E) lies under
  the swath between about 09:00 and 16:45 UTC. A file is read when its time span meets that
  window; the others are not even downloaded. A day is the date the file starts on.
- **QA**: each product's own recommendation for its `qa_value` (`Product.qa_min`): above 0.75
  for NO₂ (Product User Manual S5P-KNMI-L2-0021-MA: no cloudy scene, snow or ice, nor a failed
  retrieval), above 0.5 for CO, above 0.8 for the aerosol index. Negative values are kept: they
  are noise around a clean scene, and dropping them would bias a mean upwards.
- **Cells**: a pixel goes to the 0.1° cell holding its centre, on CAMS's grid (edges on whole
  tenths, 30-72° N, 25° W-45° E: 420 by 700 cells). A day's value is the mean of the pixels that
  fell in the cell over its overpasses, and their number is kept.
- **Units**: NO₂ in 10¹⁵ molecules cm⁻², CO in 10¹⁸ (1 mol m⁻² = 6.022e19 molecules cm⁻²), the
  aerosol index has none.

One asset per month and product, `tropomi-<product>-<year>-<month>.npz` of the release
`tropomi-v1`: `mean` (float32, NaN where no pixel passed) and `count` (uint16), both shaped
(day, row, column) with rows from the south, and `about` (JSON: unit, grid, QA, files, processor
versions).

The bucket holds a few orbit files that are empty or cut short. Such a file, downloaded as long as
the bucket lists it and still unreadable, is left out and named in `about["unreadable"]`; more
than `MAX_UNREADABLE` of a month's orbits stops the build.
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
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from functools import partial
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
FIRST_YEAR: Final = 2019
"""The first year of the smaller pixels (from August 2019) and of the map's smoke calls."""
STEP: Final = 0.1
ROWS: Final = round((DOMAIN.north - DOMAIN.south) / STEP)
COLUMNS: Final = round((DOMAIN.east - DOMAIN.west) / STEP)
MOLES_TO_MOLECULES_CM2: Final = 6.02214076e19
"""Molecules cm⁻² in one mol m⁻²."""
WINDOW: Final = (9.0, 16.75)
"""Hours of the UTC day, within which a Sentinel-5P orbit can see the CAMS domain at 13:30 local."""
WORKERS: Final = 4
"""Orbits downloaded and read at once: each is up to ~620 MB on the runner's disk."""
SETTLED_DAYS: Final = 14
"""A month is built once its last day is this old: the offline stream is complete within days."""
MAX_UNREADABLE: Final = 0.1
"""The share of a month's orbits that may be broken in the bucket before the month is refused."""


@dataclass(frozen=True, slots=True)
class Product:
    """A level-2 product: where its files are, which variable is binned and how."""

    name: str
    """In the assets' names: `tropomi-<name>-<year>-<month>.npz`."""
    kind: str
    """The product type of its files' names, ten characters: `L2__NO2___`."""
    variable: str
    """The variable of the file's group `PRODUCT` that is binned."""
    units: frozenset[str]
    """The units the variable may declare; any other is refused."""
    scale: float
    """What the variable is multiplied by to be in `unit`."""
    unit: str
    qa_min: float
    """Pixels whose `qa_value` is above this are kept (the product's recommendation)."""
    described: str
    orbit_file: re.Pattern[str] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "orbit_file",
            re.compile(
                rf"S5P_OFFL_{re.escape(self.kind)}_(?P<start>\d{{8}}T\d{{6}})_(?P<end>\d{{8}}T\d{{6}})"
                r"_(?P<orbit>\d{5})_(?P<collection>\d\d)_(?P<processor>\d{6})_\d{8}T\d{6}\.nc"
            ),
        )

    @property
    def stream(self) -> str:
        """The bucket's folder of the files: `<stream>/<year>/<month>/<day>/S5P_OFFL_...nc`."""
        return f"OFFL/{self.kind}"

    @property
    def attribution(self) -> str:
        return (
            "Contains modified Copernicus Sentinel-5P data (ESA, the European Union), "
            f"{self.described} level-2 offline product, read from the AWS Open Data bucket of "
            "MEEO and binned by Panache."
        )


NO2: Final = Product(
    name="no2",
    kind="L2__NO2___",
    variable="nitrogendioxide_tropospheric_column",
    units=frozenset({"mol m-2"}),
    scale=MOLES_TO_MOLECULES_CM2 / 1e15,
    unit="1e15 molecules cm-2",
    qa_min=0.75,
    described="tropospheric NO2",
)
CO: Final = Product(
    name="co",
    kind="L2__CO____",
    variable="carbonmonoxide_total_column",
    units=frozenset({"mol m-2"}),
    scale=MOLES_TO_MOLECULES_CM2 / 1e18,
    unit="1e18 molecules cm-2",
    qa_min=0.5,
    described="total CO column",
)
AAI: Final = Product(
    name="aai",
    kind="L2__AER_AI",
    variable="aerosol_index_354_388",
    units=frozenset({"1", "-", ""}),
    scale=1.0,
    unit="none",
    qa_min=0.8,
    described="UV aerosol index (354/388 nm)",
)
PRODUCTS: Final = {product.name: product for product in (NO2, CO, AAI)}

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
    size: int = 0
    """The file's bytes, as the bucket lists them."""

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
    value: FloatArray
    """In the product's `unit`."""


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
    product: Product = NO2

    @property
    def asset_name(self) -> str:
        return f"tropomi-{self.product.name}-{self.year}-{self.month:02d}.npz"

    @property
    def days(self) -> int:
        return calendar.monthrange(self.year, self.month)[1]


def plan(
    years: Sequence[int],
    built: set[str],
    today: date,
    product: Product = NO2,
    months: Sequence[int] = tuple(range(1, 13)),
) -> list[TropomiJob]:
    """The settled months of `years` (among `months`) the release lacks, oldest first."""
    jobs = []
    for year in sorted(years):
        for month in sorted(months):
            job = TropomiJob(year, month, product)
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


def orbits_of(day: date, fetch: Fetch, product: Product = NO2) -> list[Orbit]:
    """The orbits of `day` that see Europe, by start."""
    prefix = f"{product.stream}/{day:%Y/%m/%d}/"
    found = []
    for key, size in parse_listing(fetch(f"{BUCKET}/?list-type=2&prefix={quote(prefix)}")):
        match = product.orbit_file.fullmatch(key.rpartition("/")[2])
        if match is None:
            continue
        orbit = Orbit(
            key=key,
            start=_instant(match["start"]),
            end=_instant(match["end"]),
            processor=match["processor"],
            size=size,
        )
        if orbit.sees_europe():
            found.append(orbit)
    return sorted(found, key=lambda orbit: orbit.start)


def _instant(text: str) -> datetime:
    return datetime.strptime(text, "%Y%m%dT%H%M%S").replace(tzinfo=UTC)


def read_pixels(path: Path, product: Product = NO2) -> Pixels:
    """The orbit file's pixels with a QA above the product's and a centre inside the domain."""
    with netCDF4.Dataset(path) as dataset:
        group = dataset.groups["PRODUCT"]
        variable = group[product.variable]
        units = str(getattr(variable, "units", ""))
        if units not in product.units:
            raise ValueError(f"{product.variable} is in {units!r}, not {sorted(product.units)}")
        lat = np.ma.filled(group["latitude"][0], np.nan).astype(np.float64)
        lon = np.ma.filled(group["longitude"][0], np.nan).astype(np.float64)
        quality = np.ma.filled(group["qa_value"][0], 0.0).astype(np.float64)
        values = np.ma.filled(variable[0], np.nan).astype(np.float64)
    if np.nanmax(quality, initial=0.0) > 1.0:
        quality = quality / 100.0  # the unscaled bytes of an older file
    keep = (
        (quality > product.qa_min)
        & np.isfinite(values)
        & (lat >= DOMAIN.south)
        & (lat < DOMAIN.north)
        & (lon >= DOMAIN.west)
        & (lon < DOMAIN.east)
    )
    return Pixels(lat[keep], lon[keep], values[keep] * product.scale)


def bin_pixels(pixels: Pixels) -> Binned:
    """The pixels summed on the domain's 0.1° cells by their centres."""
    rows = np.floor(np.round((pixels.lat - DOMAIN.south) / STEP, 9)).astype(np.intp)
    columns = np.floor(np.round((pixels.lon - DOMAIN.west) / STEP, 9)).astype(np.intp)
    inside = (rows >= 0) & (rows < ROWS) & (columns >= 0) & (columns < COLUMNS)
    flat = rows[inside] * COLUMNS + columns[inside]
    size = ROWS * COLUMNS
    total = np.bincount(flat, weights=pixels.value[inside], minlength=size)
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
) -> Binned | None:
    """One orbit downloaded, binned and deleted; `None` where the bucket's own file is broken."""
    path = workdir / orbit.key.rpartition("/")[2]
    try:
        fetch_file(orbit.url, path)
        try:
            with NETCDF_LOCK:
                pixels = read(path)
        except (OSError, RuntimeError) as error:
            if path.stat().st_size < orbit.size:
                raise  # the download was cut short, not the bucket's file
            logger.warning("%s is broken in the bucket: %s", path.name, error)
            return None
        return bin_pixels(pixels)
    finally:
        path.unlink(missing_ok=True)


def build(
    job: TropomiJob,
    out: Path,
    workdir: Path,
    fetch: Fetch = web.read,
    fetch_file: Download = download,
    read: Callable[[Path], Pixels] | None = None,
) -> Path:
    """The month's asset, written to `out`."""
    product = job.product
    reader = read or partial(read_pixels, product=product)
    first = date(job.year, job.month, 1)
    days = [first + timedelta(days=offset) for offset in range(job.days)]
    listed = [(day, orbit) for day in days for orbit in orbits_of(day, fetch, product)]
    if not listed:
        raise ValueError(f"{job.asset_name}: the bucket lists no orbit over Europe")
    workdir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    binned = [Binned.empty() for _ in days]
    read_orbits: list[Orbit] = []
    unreadable: list[str] = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results = pool.map(lambda item: read_one(item[1], workdir, fetch_file, reader), listed)
        for (day, orbit), one in zip(listed, results, strict=True):
            if one is None:
                unreadable.append(orbit.key.rpartition("/")[2])
            else:
                read_orbits.append(orbit)
                binned[day.day - 1].add(one)
    if len(unreadable) > MAX_UNREADABLE * len(listed):
        raise ValueError(
            f"{job.asset_name}: {len(unreadable)} of {len(listed)} orbits are broken in the bucket"
        )
    about = {
        "unit": product.unit,
        "variable": product.variable,
        "grid": {
            "south": DOMAIN.south,
            "west": DOMAIN.west,
            "step": STEP,
            "rows": ROWS,
            "columns": COLUMNS,
        },
        "first_day": first.isoformat(),
        "qa_value_above": product.qa_min,
        "window_utc_hours": WINDOW,
        "orbits": len(read_orbits),
        "unreadable": unreadable,
        "processors": sorted({orbit.processor for orbit in read_orbits}),
        "attribution": product.attribution,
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
