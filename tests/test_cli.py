import json
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from helpers import REGULAR_LATS, REGULAR_LONS, FakeAds, FakeOpenMeteo, on_regular_grid
from panache_archive import cells, cli, era5, merra2, static, winds
from panache_archive.build import Job, to_table
from panache_archive.check import EUROPE_PLACES, PLACES
from panache_archive.variables import Reanalysis, Variable


def test_plan_prints_the_missing_assets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def complete_years(variable: Variable, stream: Reanalysis) -> frozenset[int]:
        if variable is not Variable.PM10:
            return frozenset()
        return frozenset({2023, 2024}) if stream is Reanalysis.VALIDATED else frozenset({2025})

    monkeypatch.setattr("panache_archive.ads.complete_years", complete_years)
    built = tmp_path / "built.txt"
    built.write_text("cams-pm10-2023-validated.parquet\nother.parquet\n", encoding="utf-8")

    asked = ["plan", "--variables", "pm10,dust", "--years", "2023-2025", "--built", str(built)]

    code = cli.main([*asked, "--skip", "cams-pm10-2025-interim.parquet,"])

    assert code == 0
    assert json.loads(capsys.readouterr().out) == [
        {
            "asset": "cams-pm10-2024-validated.parquet",
            "variable": "pm10",
            "year": 2024,
            "stream": "validated_reanalysis",
            "domain": "france",
        }
    ]


def test_build_writes_the_asset(
    monkeypatch: pytest.MonkeyPatch,
    fake_ads: FakeAds,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("panache_archive.ads.download", fake_ads)
    out = tmp_path / "dist"
    workdir = tmp_path / "work"
    workdir.mkdir()

    asked = ["build", "--variable", "dust", "--year", "2021", "--months", "2"]

    code = cli.main([*asked, "--out", str(out), "--workdir", str(workdir)])

    assert code == 0
    assert capsys.readouterr().out.strip() == str(out / "cams-dust-2021-02-validated.parquet")
    assert list(workdir.iterdir()) == []


def test_a_whole_year_is_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    jobs: list[Job] = []

    def build(job: Job, *_: object, **__: object) -> Path:
        jobs.append(job)
        return Path("built.parquet")

    monkeypatch.setattr(cli, "build", build)

    cli.main(["build", "--variable", "pm10", "--year", "2021", "--stream", "interim_reanalysis"])

    (job,) = jobs
    assert job.months == tuple(range(1, 13))
    assert job.stream is Reanalysis.INTERIM


@pytest.mark.parametrize(("offset", "expected"), [(0.0, 0), (1.0, 1)])
def test_check_reports_and_fails_on_disagreement(
    monkeypatch: pytest.MonkeyPatch,
    fake_ads: FakeAds,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    offset: float,
    expected: int,
) -> None:
    monkeypatch.setattr("panache_archive.ads.download", fake_ads)
    cli.main(
        ["build", "--variable", "pm10", "--year", "2021", "--months", "2", "--out", str(tmp_path)]
    )
    asset = tmp_path / "cams-pm10-2021-02-validated.parquet"
    capsys.readouterr()

    monkeypatch.setattr("panache_archive.check.http_get", FakeOpenMeteo(Variable.PM10, offset))
    summary = tmp_path / "summary.md"

    code = cli.main(["check", str(asset), "--summary", str(summary)])

    assert code == expected
    report = summary.read_text(encoding="utf-8")
    assert report.count("| mean |") == len(PLACES)
    assert report in capsys.readouterr().out + "\n"


def test_supervise_writes_its_decision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def complete_years(variable: Variable, stream: Reanalysis) -> frozenset[int]:
        offered = variable is Variable.PM10 and stream is Reanalysis.VALIDATED
        return frozenset({2013}) if offered else frozenset()

    monkeypatch.setattr("panache_archive.ads.complete_years", complete_years)
    state = tmp_path / "state"
    state.mkdir()
    for name in ("built", "runs", "jobs", "issue"):
        (state / f"{name}.json").write_text("[]", encoding="utf-8")

    code = cli.main(["supervise", "--state", str(state), "--out", str(tmp_path / "out")])

    assert code == 0
    assert "dispatch=True" in capsys.readouterr().out
    decision = json.loads((tmp_path / "out" / "decision.json").read_text(encoding="utf-8"))
    assert decision == {"dispatch": True, "skip": [], "delete": []}


def test_era5_plan_lists_the_missing_years(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(era5, "data_end", lambda _get: datetime(2026, 10, 27, tzinfo=UTC))
    built = tmp_path / "built.txt"
    built.write_text("era5-2013.parquet\n", encoding="utf-8")

    code = cli.main(["era5-plan", "--years", "2013-2015", "--built", str(built)])

    assert code == 0
    assert json.loads(capsys.readouterr().out) == [
        {"asset": "era5-2014.parquet", "year": 2014, "months": 12},
        {"asset": "era5-2015.parquet", "year": 2015, "months": 12},
    ]


def test_era5_plan_of_the_whole_domain_lists_what_the_year_under_way_supersedes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(era5, "data_end", lambda _get: datetime(2026, 10, 27, tzinfo=UTC))
    built, superseded = tmp_path / "built.txt", tmp_path / "superseded.txt"
    built.write_text("era5-2025.cells\nera5-2026-01-08.cells\n", encoding="utf-8")

    asked_for = ["era5-plan", "--built", str(built), "--domain", "europe"]
    code = cli.main([*asked_for, "--superseded", str(superseded)])

    assert code == 0
    planned = json.loads(capsys.readouterr().out)
    assert planned[-1] == {"asset": "era5-2026-01-09.cells", "year": 2026, "months": 9}
    assert [p["asset"] for p in planned[:-1]] == [f"era5-{y}.cells" for y in range(2013, 2025)]
    assert superseded.read_text(encoding="utf-8") == "era5-2026-01-08.cells"


def test_era5_build_goes_through_the_bucket(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    jobs: list[era5.Era5Job] = []

    async def build(job: era5.Era5Job, out: Path) -> Path:
        jobs.append(job)
        return out / job.asset_name

    monkeypatch.setattr(cli, "_era5_build_with_bucket", build)

    code = cli.main(["era5-build", "--year", "2021", "--months", "1", "--out", str(tmp_path)])

    assert code == 0
    assert jobs == [era5.Era5Job(2021, (1,))]
    assert capsys.readouterr().out.strip() == str(tmp_path / "era5-2021-01.parquet")


def test_check_compares_an_era5_asset_with_the_archive_api(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    asset = tmp_path / "era5-2021-01.parquet"
    pq.write_table(
        to_table(
            np.array([45.75]),
            np.array([4.75]),
            date(2021, 1, 1),
            {"temperature_2m_mean": np.ones((1, 1, 1))},
            metadata={"source": "era5"},
        ),
        asset,
    )
    compared: list[Path] = []

    def compare(path: Path, **_: object) -> list[object]:
        compared.append(path)
        return []

    monkeypatch.setattr("panache_archive.era5.compare", compare)

    assert cli.main(["check", str(asset)]) == 0
    assert compared == [asset]


def test_plan_and_build_the_whole_domain(
    monkeypatch: pytest.MonkeyPatch,
    fake_ads: FakeAds,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def complete_years(variable: Variable, stream: Reanalysis) -> frozenset[int]:
        offered = variable is Variable.PM10 and stream is Reanalysis.VALIDATED
        return frozenset({2021}) if offered else frozenset()

    monkeypatch.setattr("panache_archive.ads.complete_years", complete_years)
    monkeypatch.setattr("panache_archive.ads.download", fake_ads)
    fake_ads.alter = on_regular_grid

    cli.main(["plan", "--variables", "pm10", "--domain", "europe"])
    planned = json.loads(capsys.readouterr().out)
    asked = ["build", "--variable", "pm10", "--year", "2021", "--months", "2"]
    code = cli.main([*asked, "--domain", "europe", "--out", str(tmp_path / "dist")])

    assert planned[0]["asset"] == "cams-pm10-2021-validated.cells"
    assert planned[0]["domain"] == "europe"
    assert code == 0
    assert capsys.readouterr().out.strip().endswith("cams-pm10-2021-02-validated.cells")


@pytest.mark.parametrize(("altered", "expected"), [(False, 0), (True, 1)])
def test_check_compares_the_whole_domain_with_its_france_twin(
    monkeypatch: pytest.MonkeyPatch,
    fake_ads: FakeAds,
    tmp_path: Path,
    altered: bool,
    expected: int,
) -> None:
    monkeypatch.setattr("panache_archive.ads.download", fake_ads)
    fake_ads.alter = on_regular_grid
    base = ["build", "--variable", "pm10", "--year", "2021", "--months", "2"]
    cli.main([*base, "--domain", "europe", "--out", str(tmp_path / "dist")])
    cli.main([*base, "--out", str(tmp_path / "twins")])
    twin = tmp_path / "twins" / "cams-pm10-2021-02-validated.parquet"
    if altered:
        table = pq.read_table(twin)
        mean = table["mean"].to_numpy(zero_copy_only=False) + 0.01
        pq.write_table(table.set_column(3, "mean", pa.array(mean)), twin)
    open_meteo = FakeOpenMeteo(Variable.PM10, lats=REGULAR_LATS, lons=REGULAR_LONS)
    monkeypatch.setattr("panache_archive.check.http_get", open_meteo)
    summary = tmp_path / "summary.md"

    asset = tmp_path / "dist" / "cams-pm10-2021-02-validated.cells"
    code = cli.main(
        ["check", str(asset), "--twins", str(tmp_path / "twins"), "--summary", str(summary)]
    )

    assert code == expected
    report = summary.read_text(encoding="utf-8")
    assert report.count("| mean |") == len(EUROPE_PLACES)
    assert "against France's `cams-pm10-2021-02-validated.parquet`: 70 cells by 28 days" in report


def test_merra2_commands_need_the_earthdata_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EARTHDATA_TOKEN", raising=False)

    with pytest.raises(SystemExit, match="EARTHDATA_TOKEN"):
        cli.main(["merra2-build", "--year", "2021", "--months", "2"])


def test_merra2_plan_lists_the_jobs_and_what_they_supersede(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    asked: list[tuple[list[int], set[str]]] = []

    def plan(
        years: list[int], built: set[str], _today: date, _fetch: object
    ) -> tuple[list[merra2.Merra2Job], list[str]]:
        asked.append((list(years), built))
        return [merra2.Merra2Job(2026, tuple(range(1, 10)))], ["merra2-2026-01-08.cells"]

    monkeypatch.setenv("EARTHDATA_TOKEN", "token")
    monkeypatch.setattr(merra2, "plan", plan)
    built = tmp_path / "built.txt"
    built.write_text("merra2-2026-01-08.cells\n", encoding="utf-8")
    superseded = tmp_path / "superseded.txt"

    asked_for = ["merra2-plan", "--years", "2025-2026", "--built", str(built)]
    code = cli.main([*asked_for, "--superseded", str(superseded)])

    assert code == 0
    assert json.loads(capsys.readouterr().out) == [
        {"asset": "merra2-2026-01-09.cells", "year": 2026, "months": 9}
    ]
    assert asked == [([2025, 2026], {"merra2-2026-01-08.cells"})]
    assert superseded.read_text(encoding="utf-8") == "merra2-2026-01-08.cells"


def test_merra2_build_and_check_go_through_the_token(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    jobs: list[merra2.Merra2Job] = []

    def build(job: merra2.Merra2Job, out: Path, _fetch: object) -> Path:
        jobs.append(job)
        path = out / job.asset_name
        out.mkdir(parents=True, exist_ok=True)
        cells.write(
            path,
            merra2.LATS[:2],
            merra2.LONS[:2],
            date(2021, 2, 1),
            [np.ones((28, 2, 2))] * 3,
            metadata={"source": "merra2"},
        )
        return path

    compared: list[Path] = []

    def compare(path: Path, **_: object) -> list[object]:
        compared.append(path)
        return []

    monkeypatch.setenv("EARTHDATA_TOKEN", "token")
    monkeypatch.setattr(merra2, "build", build)
    monkeypatch.setattr(merra2, "compare", compare)

    cli.main(["merra2-build", "--year", "2021", "--months", "2", "--out", str(tmp_path)])
    asset = tmp_path / "merra2-2021-02.cells"
    code = cli.main(["check", str(asset)])

    assert jobs == [merra2.Merra2Job(2021, (2,))]
    out = capsys.readouterr().out
    assert out.startswith(str(asset))
    assert f"### `{asset.name}` against Giovanni" in out
    assert (code, compared) == (0, [asset])


def test_stations_builds_last_years_means_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    asked: list[tuple[str, str, Path, int, Path | None]] = []

    def build(
        country: str, pollutant: str, out: Path, *, last_year: int, metadata_copy: Path | None
    ) -> Path:
        asked.append((country, pollutant, out, last_year, metadata_copy))
        return out / "stations.parquet"

    monkeypatch.setattr("panache_archive.stations.build", build)

    code = cli.main(["stations", "--pollutant", "nitrogen_dioxide", "--out", str(tmp_path)])

    assert code == 0
    assert asked == [("FR", "nitrogen_dioxide", tmp_path, date.today().year - 1, None)]
    assert capsys.readouterr().out.strip() == str(tmp_path / "stations.parquet")


def test_static_reads_gdals_four_cuts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    asked: list[tuple[object, ...]] = []

    def build(
        population: Path,
        built_up: Path,
        elevation: Path,
        land: Path,
        out: Path,
        *,
        region: static.Region,
        country: tuple[Path, Path] | None,
    ) -> Path:
        asked.append((population, built_up, elevation, land, out, region, country))
        return out / "static.npz"

    monkeypatch.setattr("panache_archive.static.build", build)

    code = cli.main(["static", "--layers", str(tmp_path), "--out", "dist"])
    europe = cli.main(["static", "--layers", str(tmp_path), "--out", "dist", "--region", "europe"])
    (tmp_path / "country.tif").touch()
    (tmp_path / "countries.csv").touch()
    domain = cli.main(["static", "--layers", str(tmp_path), "--out", "dist", "--region", "domain"])

    assert code == europe == domain == 0
    assert asked[0] == (
        tmp_path / "population.tif",
        tmp_path / "built_up.tif",
        tmp_path / "elevation.tif",
        tmp_path / "land.tif",
        Path("dist"),
        static.REGIONS["france"],
        None,
    )
    assert asked[1][-2:] == (static.REGIONS["europe"], None)
    assert asked[2][-2:] == (
        static.REGIONS["domain"],
        (tmp_path / "country.tif", tmp_path / "countries.csv"),
    )
    assert capsys.readouterr().out.split()[0] == str(Path("dist") / "static.npz")


def test_countries_builds_and_describes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asked: list[tuple[Path, Path, Path]] = []

    def build(raster: Path, geojson: Path, out: Path) -> Path:
        asked.append((raster, geojson, out))
        return out / "countries.npz"

    monkeypatch.setattr("panache_archive.countries.build", build)
    monkeypatch.setattr("panache_archive.countries.describe", lambda _: ["2 countries"])
    code = cli.main(["countries", "--raster", "a.tif", "--geojson", "b.geojson", "--out", "d"])
    assert code == 0
    assert asked == [(Path("a.tif"), Path("b.geojson"), Path("d"))]
    assert capsys.readouterr().out.splitlines() == [str(Path("d") / "countries.npz"), "2 countries"]


def test_winds_commands(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[object, ...]] = []

    def fake_plan(years: list[int], built: set[str]) -> list[dict[str, object]]:
        calls.append(("plan", tuple(years), frozenset(built)))
        return [{"year": 2021, "months": "2 3"}]

    def fake_build(year: int, month: int, out: Path, *, days: int | None) -> Path:
        calls.append(("build", year, month, out, days))
        return out / "winds-2021-02.winds"

    monkeypatch.setattr(winds, "plan", fake_plan)
    monkeypatch.setattr(winds, "build", fake_build)
    built = tmp_path / "built.txt"
    built.write_text("winds-2021-01.winds", encoding="utf-8")
    assert cli.main(["winds-plan", "--years", "2021", "--built", str(built)]) == 0
    assert json.loads(capsys.readouterr().out) == [{"year": 2021, "months": "2 3"}]
    assert cli.main(["winds-build", "--year", "2021", "--month", "2", "--days", "3"]) == 0
    assert calls == [
        ("plan", (2021,), frozenset({"winds-2021-01.winds"})),
        ("build", 2021, 2, Path("dist"), 3),
    ]


def test_targets_describes_each_asset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("panache_archive.targets.build", lambda out: [out / "a.parquet"])
    monkeypatch.setattr("panache_archive.targets.describe", lambda path: f"table of {path.name}")

    assert cli.main(["targets", "--out", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == "table of a.parquet"
