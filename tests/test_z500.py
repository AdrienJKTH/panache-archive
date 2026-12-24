import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import netCDF4
import numcodecs
import numpy as np
import pytest
from numpy.typing import NDArray

from panache_archive import cli, winds, z500

URL = "https://store.test/arco"
BLOSC = numcodecs.Blosc(cname="lz4", clevel=5, shuffle=numcodecs.Blosc.SHUFFLE)


def height(moment: datetime, lats: NDArray[np.float64], lons: NDArray[np.float64]) -> np.ndarray:
    """A smooth field, higher in the south, that moves with the hour and the day."""
    lat, lon = np.meshgrid(lats, lons, indexing="ij")
    return 6000 - 12 * (lat - 25) + 0.5 * lon + moment.day + moment.hour / 6


@dataclass
class FakeCds:
    """Answers CDS requests with netCDF files laid out as the CDS writes them."""

    hours_cut: int = 0
    add: float = 0.0
    lons: NDArray[np.float64] = field(default_factory=lambda: z500.BOX.lons)
    requests: list[z500.Request] = field(default_factory=list)

    def __call__(self, request: z500.Request, target: Path) -> None:
        self.requests.append(request)
        moments = []
        for year in request["year"]:  # type: ignore[attr-defined]
            for month in request["month"]:  # type: ignore[attr-defined]
                for day in request["day"]:  # type: ignore[attr-defined]
                    for time in request["time"]:  # type: ignore[attr-defined]
                        try:
                            moments.append(datetime(int(year), int(month), int(day), int(time[:2])))
                        except ValueError:
                            continue  # the month lacks this day
        moments = moments[: len(moments) - self.hours_cut]
        lats = z500.BOX.lats[::-1]  # north first, as the CDS sends them
        with netCDF4.Dataset(target, "w") as dataset:
            dataset.createDimension("valid_time", len(moments))
            dataset.createDimension("pressure_level", 1)
            dataset.createDimension("latitude", lats.size)
            dataset.createDimension("longitude", self.lons.size)
            times = dataset.createVariable("valid_time", "i8", ("valid_time",))
            times.units = "seconds since 1970-01-01"
            times[:] = [(moment - datetime(1970, 1, 1)).total_seconds() for moment in moments]
            dataset.createVariable("latitude", "f8", ("latitude",))[:] = lats
            dataset.createVariable("longitude", "f8", ("longitude",))[:] = self.lons
            z = dataset.createVariable(
                "z", "f4", ("valid_time", "pressure_level", "latitude", "longitude")
            )
            values = np.stack([height(moment, lats, self.lons) for moment in moments]) + self.add
            z[:] = values[:, None] * z500.GRAVITY


def test_a_month_is_the_daily_means_south_first(tmp_path: Path) -> None:
    cds = FakeCds()

    path = z500.build(2021, tmp_path, cds, month=2)

    assert path.name == "z500-2021-02.npz"
    assert not list(tmp_path.glob("*.nc"))
    (asked,) = cds.requests
    assert asked["area"] == [80, -40, 25, 60]
    assert asked["pressure_level"] == ["500"]
    with np.load(path) as asset:
        assert asset["height"].shape == (28, 56, 101)
        assert asset["height"].dtype == np.int16
        assert asset["lats"][0] == 25
        assert asset["lons"][-1] == 60
        assert asset["days"][0] == (date(2021, 2, 1) - date(1970, 1, 1)).days
        assert json.loads(str(asset["metadata"]))["level_hpa"] == 500
        # 1 February at 25° N, 40° W: the four hours' mean is 6000 - 20 + 1 + 1.5.
        assert asset["height"][0, 0, 0] == round(6000 - 20 + 1 + 1.5)
    heights = z500.read(path)
    assert heights.days[0] == date(2021, 2, 1)
    assert heights.days[-1] == date(2021, 2, 28)


@pytest.mark.parametrize(("month", "days"), [(None, 365), (12, 31)])
def test_a_year_and_december_hold_their_days(tmp_path: Path, month: int | None, days: int) -> None:
    path = z500.build(2021, tmp_path, FakeCds(), month=month)

    assert len(z500.read(path).days) == days


@pytest.mark.parametrize(
    ("cds", "message"),
    [
        (FakeCds(hours_cut=1), "does not hold"),
        (FakeCds(lons=z500.BOX.lons + 0.5), "grid"),
        (FakeCds(add=5000.0), "impossible"),
        (FakeCds(add=np.nan), "missing"),
    ],
)
def test_a_wrong_download_is_refused(tmp_path: Path, cds: FakeCds, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        z500.build(2021, tmp_path, cds, month=2)

    assert not list(tmp_path.glob("*.npz"))


def test_a_year_is_asked_a_month_at_a_time(tmp_path: Path) -> None:
    cds = FakeCds()

    path = z500.build(2020, tmp_path, cds)

    assert [asked["month"] for asked in cds.requests] == [[f"{m:02d}"] for m in range(1, 13)]
    days = z500.read(path).days
    assert days == [date(2020, 1, 1) + timedelta(days=n) for n in range(366)]
    assert not list(tmp_path.glob("*.nc"))


def test_the_finished_years_not_built_are_missing() -> None:
    built = {f"z500-{year}.npz" for year in range(2013, 2024)}

    assert z500.missing(built, date(2026, 12, 24)) == [2024, 2025]


def arco(day: date, add: float = 0.0) -> Callable[[str], bytes]:
    """A tiny ARCO-ERA5 at 1° holding one day's geopotential on two levels."""
    lats = np.arange(90.0, -90.5, -1.0)
    lons = np.arange(0.0, 360.0, 1.0)
    levels = np.array([1, *sorted(winds.LEVELS)])
    shape = [1_500_000, levels.size, lats.size, lons.size]
    meta = {
        "u_component_of_wind/.zarray": {
            "shape": shape,
            "chunks": [1, *shape[1:]],
            "compressor": BLOSC.get_config(),
        }
    }
    files: dict[str, bytes] = {}
    for name, axis in (("latitude", lats), ("longitude", lons), ("level", levels)):
        meta[f"{name}/.zarray"] = {"shape": [axis.size], "dtype": "<f8", "compressor": None}
        files[f"{name}/0"] = axis.astype("<f8").tobytes()
    files[".zmetadata"] = json.dumps({"metadata": meta}).encode()
    signed = np.where(lons >= 180, lons - 360, lons)
    for hour in z500.HOURS:
        moment = datetime(day.year, day.month, day.day, hour, tzinfo=UTC)
        field = np.zeros((levels.size, lats.size, lons.size), dtype="<f4")
        field[list(levels).index(500)] = (height(moment, lats, signed) + add) * z500.GRAVITY
        key = f"geopotential/{winds.hour_of(moment)}.0.0.0"
        files[key] = bytes(BLOSC.encode(np.ascontiguousarray(field)))
    return lambda url: files[url.removeprefix(f"{URL}/")]


def test_an_asset_agrees_with_arco_era5(tmp_path: Path) -> None:
    path = z500.build(2021, tmp_path, FakeCds(), month=2)
    day = date(2021, 2, 15)

    gaps = z500.compare(path, day, arco(day), URL)

    assert gaps.shape == (56, 101)
    assert gaps.max() < 0.6  # the rounding to whole metres
    assert z500.compare(path, day, arco(day, add=10), URL).max() > z500.TOLERANCE_M


def test_the_commands_plan_build_and_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(z500, "download", FakeCds())
    monkeypatch.setattr(z500.build, "__defaults__", (FakeCds(),))
    built = tmp_path / "built.txt"
    built.write_text("z500-2013.npz\n", encoding="utf-8")

    assert cli.main(["z500-plan", "--built", str(built)]) == 0
    assert capsys.readouterr().out.split()[0] == "2014"

    assert cli.main(["z500-build", "--year", "2021", "--month", "2", "--out", str(tmp_path)]) == 0
    path = tmp_path / "z500-2021-02.npz"
    assert capsys.readouterr().out.strip() == str(path)

    asked: list[date] = []

    def gaps(_path: Path, day: date) -> np.ndarray:
        asked.append(day)
        return np.full((2, 2), 1.0 if len(asked) == 1 else 10.0)

    monkeypatch.setattr(z500, "compare", gaps)
    assert cli.main(["z500-check", str(path)]) == 0
    assert cli.main(["z500-check", str(path), "--day", "2021-02-02"]) == 1
    assert asked == [date(2021, 2, 15), date(2021, 2, 2)]
    assert "largest gap 1.00 m" in capsys.readouterr().out
