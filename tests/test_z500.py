import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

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
class Writer:
    """Writes netCDF files laid out as the CDS writes them."""

    hours_cut: int = 0
    add: float = 0.0
    lons: NDArray[np.float64] = field(default_factory=lambda: z500.BOX.lons)

    def __call__(self, request: z500.Request, target: Path) -> None:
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


@dataclass
class FakeCds:
    """A store whose requests end after `waits` looks, with the file a `Writer` writes."""

    writer: Writer = field(default_factory=Writer)
    waits: int = 0
    ends: dict[str, str] = field(default_factory=dict)
    """By its first year, a request that ends otherwise than well."""
    known: list[z500.Job] = field(default_factory=list)
    sent: list[z500.Request] = field(default_factory=list)
    requests: dict[str, z500.Request] = field(default_factory=dict)
    looks: dict[str, int] = field(default_factory=dict)

    def jobs(self) -> list[z500.Job]:
        self.requests.update({job.id: job.request for job in self.known})
        return self.known

    def submit(self, request: z500.Request) -> str:
        self.sent.append(request)
        job = f"job-{len(self.sent)}"
        self.requests[job] = request
        return job

    def status(self, job: str) -> str:
        self.looks[job] = self.looks.get(job, 0) + 1
        if self.looks[job] <= self.waits:
            return "accepted" if self.looks[job] == 1 else "running"
        return self.ends.get(self.requests[job]["year"][0], "successful")  # type: ignore[index]

    def fetch(self, job: str, target: Path) -> None:
        self.writer(self.requests[job], target)

    def why(self, job: str) -> str:
        return f"{job} said no"


def built(out: Path, cds: FakeCds, *years: int, month: int | None = None) -> list[Path]:
    return list(z500.build(years, out, cds, month=month, sleep=lambda _: None))


def february(*years: int) -> z500.Request:
    return z500.request(years, 2)


def test_a_month_is_the_daily_means_south_first(tmp_path: Path) -> None:
    cds = FakeCds()

    (path,) = built(tmp_path, cds, 2021, month=2)

    assert path.name == "z500-2021-02.npz"
    assert not list(tmp_path.glob("*.nc"))
    (asked,) = cds.sent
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


@pytest.mark.parametrize(("year", "month", "days"), [(2020, None, 366), (2021, 12, 31)])
def test_a_year_and_december_hold_their_days(
    tmp_path: Path, year: int, month: int | None, days: int
) -> None:
    (path,) = built(tmp_path, FakeCds(), year, month=month)

    assert len(z500.read(path).days) == days


def test_years_are_asked_three_at_a_time_each_after_the_one_before(tmp_path: Path) -> None:
    cds = FakeCds(waits=2)
    waited: list[tuple[int, float]] = []
    years = [2019, 2020, 2021, 2022]

    paths = list(
        z500.build(years, tmp_path, cds, month=2, sleep=lambda s: waited.append((len(cds.sent), s)))
    )

    assert [path.name for path in paths] == [f"z500-{year}-02.npz" for year in years]
    assert cds.sent == [february(2019, 2020, 2021), february(2022)]
    assert waited == [(1, z500.POLL_SECONDS)] * 2 + [(2, z500.POLL_SECONDS)] * 2
    assert [len(z500.read(path).days) for path in paths] == [28, 29, 28, 28]
    assert z500.read(paths[1]).days[0] == date(2020, 2, 1)
    with np.load(paths[1]) as asset:
        assert asset["height"][-1, 0, 0] == round(6000 - 20 + 29 + 1.5)
    assert not list(tmp_path.glob("*.nc"))


def test_a_request_already_made_is_taken_up_and_a_done_one_first(tmp_path: Path) -> None:
    cds = FakeCds(
        known=[
            z500.Job("waiting", "accepted", february(2021)),
            z500.Job("done", "successful", february(2021)),
            z500.Job("another", "successful", february(2019)),
        ]
    )

    built(tmp_path, cds, 2021, month=2)

    assert cds.sent == []
    assert list(cds.looks) == ["done"]


def test_a_request_still_waiting_at_the_end_is_left_for_a_later_run(tmp_path: Path) -> None:
    cds = FakeCds(waits=10)
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    paths = list(
        z500.build([2021], tmp_path, cds, month=2, within=150, sleep=sleep, clock=lambda: now[0])
    )

    assert paths == []
    assert now[0] == 180  # three waits of a minute, then past the 150 s
    assert len(cds.sent) == 1
    assert not list(tmp_path.iterdir())


def test_a_refused_request_stops_the_run_with_the_store_s_reason(tmp_path: Path) -> None:
    cds = FakeCds(ends={"2022": "rejected"})

    with pytest.raises(RuntimeError, match=r"2022-2022 \(rejected\): job-2 said no"):
        built(tmp_path, cds, 2019, 2020, 2021, 2022, month=2)

    assert len(list(tmp_path.glob("*.npz"))) == 3


@pytest.mark.parametrize(
    ("writer", "message"),
    [
        (Writer(hours_cut=1), "does not hold"),
        (Writer(lons=z500.BOX.lons + 0.5), "grid"),
        (Writer(add=5000.0), "impossible"),
        (Writer(add=np.nan), "missing"),
    ],
)
def test_a_wrong_download_is_refused(tmp_path: Path, writer: Writer, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        built(tmp_path, FakeCds(writer), 2021, month=2)

    assert not list(tmp_path.glob("*.npz"))


def test_the_finished_years_not_built_are_missing() -> None:
    names = {f"z500-{year}.npz" for year in range(2013, 2024)}

    assert z500.missing(names, date(2026, 12, 24)) == [2024, 2025]


@dataclass
class FakeRemote:
    json: dict[str, object]
    saved: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        return str(self.json["status"])

    def download(self, target: str) -> None:
        self.saved.append(target)

    def get_results(self) -> object:
        if self.status != "successful":
            raise RuntimeError("too many queued requests")
        return object()


class FakeClient:
    """The parts of the store's client that `Cds` calls."""

    def __init__(self) -> None:
        answers = [("a", z500.DATASET), ("b", "reanalysis-era5-single-levels")]
        self.remotes = {
            job: FakeRemote(
                {
                    "jobID": job,
                    "status": "successful",
                    "processID": dataset,
                    "metadata": {"request": {"ids": {"year": ["2021"]}}},
                }
            )
            for job, dataset in answers
        }
        self.asked: list[object] = []

    def get_jobs(self, **options: object) -> SimpleNamespace:
        self.asked.append(options)
        return SimpleNamespace(request_ids=list(self.remotes))

    def get_remote(self, job: str) -> FakeRemote:
        return self.remotes[job]

    def submit(self, dataset: str, request: z500.Request) -> SimpleNamespace:
        self.asked.append((dataset, request))
        return SimpleNamespace(request_id="c")


def test_the_store_lists_sends_and_fetches_this_dataset_s_requests(tmp_path: Path) -> None:
    client = FakeClient()
    cds = z500.Cds(client)

    assert cds.jobs() == [z500.Job("a", "successful", {"year": ["2021"]})]
    assert cds.submit({"year": ["2022"]}) == "c"
    assert cds.status("a") == "successful"
    cds.fetch("a", tmp_path / "a.nc")

    assert client.remotes["a"].saved == [str(tmp_path / "a.nc")]
    assert cds.why("a") == "no reason given"
    client.remotes["a"].json["status"] = "rejected"
    assert cds.why("a") == "too many queued requests"
    assert client.asked == [
        {"limit": 100, "sortby": "-created", "status": ["accepted", "running", "successful"]},
        (z500.DATASET, {"year": ["2022"]}),
    ]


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
    (path,) = built(tmp_path, FakeCds(), 2021, month=2)
    day = date(2021, 2, 15)

    gaps = z500.compare(path, day, arco(day), URL)

    assert gaps.shape == (56, 101)
    assert gaps.max() < 0.6  # the rounding to whole metres
    assert z500.compare(path, day, arco(day, add=10), URL).max() > z500.TOLERANCE_M


def test_the_commands_plan_build_and_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(z500, "Cds", FakeCds)
    listed = tmp_path / "built.txt"
    listed.write_text("z500-2013.npz\n", encoding="utf-8")

    assert cli.main(["z500-plan", "--built", str(listed)]) == 0
    assert capsys.readouterr().out.split()[0] == "2014"

    assert cli.main(["z500-build", "--years", "2021", "--month", "2", "--out", str(tmp_path)]) == 0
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


def test_a_whole_release_is_verified_and_its_faults_named(tmp_path: Path) -> None:
    paths = built(tmp_path, FakeCds(), 2013, 2014)

    assert [found.problems for found in z500.verify(paths)] == [[], []]
    first, second = z500.verify(paths)
    assert (first.year, first.days, second.year) == (2013, 365, 2014)

    heights = z500.read(paths[1])
    heights.values[3] = heights.values[2]
    heights.values[0] += 500
    heights.values[5, 0, 0] = 9000
    z500.write(paths[1], z500.Heights(heights.days[:-1], heights.values[:-1]))

    assert z500.verify(paths)[1].problems == [
        "days missing or out of order",
        "impossible heights",
        "a day repeated",
    ]
    assert z500.verify(paths[1:])[0].problems[-1] == "the release does not start in 2013"


def test_a_year_missing_and_a_jump_between_years_are_named(tmp_path: Path) -> None:
    paths = built(tmp_path, FakeCds(), 2013, 2015)
    assert z500.verify(paths)[1].problems == ["a year missing before it"]

    paths = built(tmp_path, FakeCds(), 2013, 2014)
    heights = z500.read(paths[1])
    z500.write(paths[1], z500.Heights(heights.days, heights.values + 100))

    assert z500.verify(paths)[1].problems == ["a jump from the year before"]


def test_the_verify_command_fails_on_a_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = [str(path) for path in built(tmp_path, FakeCds(), 2013, 2014)]
    gap = [1.0]
    monkeypatch.setattr(z500, "compare", lambda _path, _day: np.full((2, 2), gap[0]))

    assert cli.main(["z500-verify", *paths]) == 0
    assert "| 2014 | 365 |" in capsys.readouterr().out
    gap[0] = 10.0
    assert cli.main(["z500-verify", *paths]) == 1
    assert "far from ARCO-ERA5" in capsys.readouterr().out
