import asyncio
import json
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from panache_archive import cams_stream, cells, cli, private
from panache_archive.cams_stream import (
    CHUNK_HOURS,
    StreamJob,
    build,
    check,
    daily,
    day_of,
    hour_of,
    hours,
    last_whole_day,
    plan,
    render,
)
from panache_archive.check import Place
from panache_archive.daily import daily_max_8h_means, daily_means
from panache_archive.variables import Statistic, Variable

FloatArray = NDArray[np.float64]
ROWS, COLUMNS = 6, 9
"""A small grid: the real one is 420 by 700."""
TODAY = date(2026, 12, 4)
LAST_DAY = date(2026, 1, 20)
JOB = StreamJob(Variable.PM2_5, 2026, LAST_DAY)
OZONE = StreamJob(Variable.OZONE, 2026, LAST_DAY)


def run(coroutine: Any) -> Any:
    return asyncio.run(coroutine)


def synthetic(variable: Variable, absolute: NDArray[np.int64], y: int, x: int) -> FloatArray:
    """Hourly values at the cell `y` rows from the north and `x` columns from the west."""
    cycle = np.sin(2 * np.pi * (absolute % 24) / 24)
    slow = np.sin(2 * np.pi * absolute / (24 * 5.3))
    values = 40 + 25 * cycle + 10 * slow + 3 * y + x / 3 + 5 * list(Variable).index(variable)
    return np.asarray(np.round(values, 1), dtype=np.float64)


class FakeBucket:
    """The stream's chunks: `synthetic` hours up to hour `until` since 1970, NaN after, and NaN
    for the `missing` hours (a gap in the stream)."""

    def __init__(
        self,
        until: int | None = None,
        gaps: set[str] | None = None,
        missing: range | None = None,
        shift: float = 0.0,
    ) -> None:
        self.until = until
        self.gaps = gaps or set()
        """Chunk files the bucket lacks."""
        self.missing = missing or range(0)
        self.shift = shift
        self.reads: list[str] = []

    async def exists(self, path: str) -> bool:
        return path not in self.gaps

    async def read(self, path: str, rows: slice, cols: slice, hours: slice) -> FloatArray:
        self.reads.append(path)
        variable, name = path.split("/")
        chunk = re.fullmatch(r"chunk_(\d+)\.om", name)
        assert chunk is not None
        absolute = int(chunk.group(1)) * CHUNK_HOURS + np.arange(hours.start, hours.stop)
        values = np.stack(
            [
                np.stack(
                    [
                        synthetic(Variable(variable), absolute, y, x) + self.shift
                        for x in range(cols.start, cols.stop)
                    ]
                )
                for y in range(rows.start, rows.stop)
            ]
        )
        if self.until is not None:
            values[..., absolute >= self.until] = np.nan
        for hour in self.missing:
            values[..., absolute == hour] = np.nan
        return values


def test_a_day_is_counted_from_1970_in_utc() -> None:
    assert hour_of(date(1970, 1, 2)) == 24
    assert day_of(hour_of(date(2026, 1, 20)) + 23) == date(2026, 1, 20)
    assert day_of(hour_of(date(2026, 1, 20)) + 24) == date(2026, 1, 21)


def test_the_last_whole_day_is_the_one_before_the_hours_stop() -> None:
    # The stream holds every hour up to 05:00 on the 19th: the 18th is the last whole day.
    bucket = FakeBucket(until=hour_of(date(2026, 1, 19)) + 6)
    assert run(last_whole_day(bucket, Variable.PM10, date(2026, 1, 21))) == date(2026, 1, 18)


def test_a_day_is_whole_when_its_last_hour_is_there() -> None:
    bucket = FakeBucket(until=hour_of(date(2026, 1, 19)))
    assert run(last_whole_day(bucket, Variable.PM10, date(2026, 1, 21))) == date(2026, 1, 18)
    one_short = FakeBucket(until=hour_of(date(2026, 1, 19)) - 1)
    assert run(last_whole_day(one_short, Variable.PM10, date(2026, 1, 21))) == date(2026, 1, 17)


def test_the_last_runs_forecast_is_never_a_final_day() -> None:
    # Hours to 07:00 on the 24th, three days past today: today's and later days are forecasts.
    bucket = FakeBucket(until=hour_of(date(2026, 1, 24)) + 8)
    assert run(last_whole_day(bucket, Variable.PM10, date(2026, 1, 21))) == date(2026, 1, 20)


def test_the_chunk_before_is_looked_at_when_the_newest_is_not_there_yet() -> None:
    today = date(2026, 1, 21)
    newest = hour_of(today + timedelta(days=cams_stream.FORECAST_DAYS + 1)) // CHUNK_HOURS
    bucket = FakeBucket(gaps={f"{Variable.PM10.value}/chunk_{newest}.om"})
    # Every hour of the chunk before is there: its last hour ends a day or not, never past today.
    last_hour = newest * CHUNK_HOURS - 1
    expected = min(day_of(last_hour + 1 - 24), today - timedelta(days=1))
    assert run(last_whole_day(bucket, Variable.PM10, today)) == expected


def test_a_stream_without_hours_has_no_last_day() -> None:
    bucket = FakeBucket(until=0)
    assert run(last_whole_day(bucket, Variable.PM10, TODAY)) is None


def test_a_year_is_planned_up_to_the_pollutants_last_whole_day() -> None:
    jobs, superseded = plan({Variable.PM10: LAST_DAY, Variable.OZONE: None}, set())
    assert jobs == [StreamJob(Variable.PM10, 2026, LAST_DAY)]
    assert jobs[0].asset_name == "cams-stream-pm10-2026-to-2026-01-20.cells"
    assert jobs[0].days == 20
    assert superseded == []


def test_an_asset_already_built_is_not_planned_again_and_an_older_one_is_superseded() -> None:
    built = {
        "cams-stream-pm10-2026-to-2026-01-20.cells",
        "cams-stream-pm10-2026-to-2026-01-13.cells",
        "cams-stream-pm10-2025-to-2025-12-31.cells",
        "cams-stream-ozone-2026-to-2026-01-13.cells",
        "cams-pm10-2025-interim.cells",
    }
    jobs, superseded = plan({Variable.PM10: LAST_DAY}, built)
    assert jobs == []
    assert superseded == ["cams-stream-pm10-2026-to-2026-01-13.cells"]


def test_hours_are_read_from_the_chunks_south_first() -> None:
    first, end = hour_of(date(2026, 1, 1)), hour_of(date(2026, 1, 13))
    bucket = FakeBucket()
    found = run(hours(bucket, Variable.PM10, first, end, slice(1, 3), slice(2, 5)))
    assert found.shape == (end - first, 2, 3)
    # The south row of the band is the chunks' second one from the north.
    absolute = np.arange(first, end)
    assert np.array_equal(found[:, 0, 0], synthetic(Variable.PM10, absolute, 2, 2))
    assert np.array_equal(found[:, 1, 2], synthetic(Variable.PM10, absolute, 1, 4))
    assert len(set(bucket.reads)) == len(bucket.reads) > 1  # more than one chunk


def test_hours_of_a_chunk_the_bucket_lacks_are_missing() -> None:
    first, end = hour_of(date(2026, 1, 1)), hour_of(date(2026, 1, 13))
    gap = f"{Variable.PM10.value}/chunk_{first // CHUNK_HOURS}.om"
    found = run(hours(FakeBucket(gaps={gap}), Variable.PM10, first, end, slice(0, 1), slice(0, 1)))
    assert found.shape == (end - first, 1, 1)
    in_gap = (first // CHUNK_HOURS + 1) * CHUNK_HOURS - first
    assert np.isnan(found[:in_gap]).all()
    assert not np.isnan(found[in_gap:]).any()


def test_a_missing_chunk_cannot_make_the_hours_short() -> None:
    class Short(FakeBucket):
        async def read(self, path: str, rows: slice, cols: slice, hours: slice) -> FloatArray:
            return await super().read(path, rows, cols, slice(hours.start, hours.stop - 1))

    with pytest.raises(ValueError, match="hours, expected"):
        run(
            hours(
                Short(),
                Variable.PM10,
                hour_of(date(2026, 1, 1)),
                hour_of(date(2026, 1, 3)),
                slice(0, 1),
                slice(0, 1),
            )
        )


def test_daily_values_follow_the_archives_rules() -> None:
    values = np.arange(24 * 3, dtype=np.float64).reshape(-1, 1)
    values[30:35] = np.nan  # 19 hours left of the first day: enough for a mean
    values[50:57] = np.nan  # 17 left of the second: too few
    [mean] = daily(Variable.PM10, values)
    assert mean.shape == (2, 1)
    assert mean[0, 0] == pytest.approx(np.nanmean(values[24:48]))
    assert np.isnan(mean[1, 0])
    mean, maximum = daily(Variable.OZONE, values)
    np.testing.assert_allclose(
        maximum, daily_max_8h_means(values[24:], values[:24]), equal_nan=True
    )
    assert mean.shape == maximum.shape


def test_the_asset_holds_the_days_each_cell_would_have_read(tmp_path: Path) -> None:
    path = run(build(JOB, tmp_path, FakeBucket(), band_rows=4, rows=ROWS, columns=COLUMNS))

    assert path.name == "cams-stream-pm2_5-2026-to-2026-01-20.cells"
    header = cells.read_header(path)
    assert (header.rows, header.columns, header.cells_per_frame) == (ROWS, COLUMNS, 1)
    assert (header.first_day, header.days, header.statistics) == (date(2026, 1, 1), 20, 1)
    first = hour_of(date(2026, 1, 1))
    absolute = np.arange(first - 24, hour_of(LAST_DAY) + 24)
    for row, column in [(0, 0), (2, 5), (ROWS - 1, COLUMNS - 1)]:
        north = ROWS - 1 - row
        expected = daily_means(synthetic(Variable.PM2_5, absolute, north, column)[24:, None])
        found = cells.to_values(cells.read_cell(path, row, column), header.scale)
        assert np.allclose(found[0], expected[:, 0], atol=0.005 + 1e-9)
    metadata = cells.read_metadata(path)
    assert metadata["source"] == "cams-stream"
    assert metadata["variable"] == "pm2_5"
    assert metadata["licence"] == "CC-BY-4.0"


def test_ozone_holds_its_mean_and_its_8_hour_maximum(tmp_path: Path) -> None:
    path = run(build(OZONE, tmp_path, FakeBucket(), band_rows=ROWS, rows=ROWS, columns=COLUMNS))

    header = cells.read_header(path)
    assert header.statistics == 2
    absolute = np.arange(hour_of(date(2026, 1, 1)) - 24, hour_of(LAST_DAY) + 24)
    hourly = synthetic(Variable.OZONE, absolute, ROWS - 1 - 3, 4)[:, None]
    found = cells.to_values(cells.read_cell(path, 3, 4), header.scale)
    assert np.allclose(found[0], daily_means(hourly[24:])[:, 0], atol=0.0051)
    assert np.allclose(found[1], daily_max_8h_means(hourly[24:], hourly[:24])[:, 0], atol=0.0051)
    assert (found[1] >= found[0]).all()
    assert cells.read_metadata(path)["statistics"] == ["mean", "max_8h_mean"]


def test_a_day_the_stream_lacks_is_missing_in_the_asset(tmp_path: Path) -> None:
    gap = range(hour_of(date(2026, 1, 5)), hour_of(date(2026, 1, 6)))
    path = run(
        build(JOB, tmp_path, FakeBucket(missing=gap), band_rows=ROWS, rows=ROWS, columns=COLUMNS)
    )

    found = cells.read_cell(path, 1, 1)[0]
    assert found[4] == cells.NULL
    assert (np.delete(found, 4) != cells.NULL).all()


def test_the_bands_must_hold_some_rows(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="hold nothing"):
        run(build(JOB, tmp_path, FakeBucket(), band_rows=0, rows=ROWS, columns=COLUMNS))


def test_a_good_asset_agrees_with_the_bucket_at_each_place(tmp_path: Path) -> None:
    path = run(build(OZONE, tmp_path, FakeBucket(), band_rows=4, rows=ROWS, columns=COLUMNS))
    places = [Place("A", 30.3, -24.7), Place("B", 30.5, -24.1)]

    agreements = run(check(path, FakeBucket(), places))

    assert [(a.place, a.statistic) for a in agreements] == [
        ("A", Statistic.MEAN),
        ("A", Statistic.MAX_8H_MEAN),
        ("B", Statistic.MEAN),
        ("B", Statistic.MAX_8H_MEAN),
    ]
    assert all(a.agrees and a.days == 20 for a in agreements)
    table = render(path.name, agreements)
    assert table.count("✓") == 4
    assert "✗" not in table


def test_an_asset_that_differs_from_the_bucket_does_not_agree(tmp_path: Path) -> None:
    path = run(build(JOB, tmp_path, FakeBucket(), band_rows=ROWS, rows=ROWS, columns=COLUMNS))

    shifted = run(check(path, FakeBucket(shift=1.0), [Place("A", 30.3, -24.7)]))
    gapped = run(
        check(
            path,
            FakeBucket(missing=range(hour_of(date(2026, 1, 5)), hour_of(date(2026, 1, 6)))),
            [Place("A", 30.3, -24.7)],
        )
    )

    assert not shifted[0].agrees
    assert shifted[0].worst == pytest.approx(1.0, abs=0.01)
    assert not gapped[0].agrees
    assert gapped[0].only_one == 1
    assert "✗" in render(path.name, shifted)


def test_the_bucket_is_the_cams_stream() -> None:
    assert cams_stream.open_bucket()._base_url == cams_stream.BASE_URL


def test_the_release_is_private() -> None:
    assert private.is_private(cams_stream.RELEASE)
    assert private.is_private(cams_stream.RELEASE, "cams-stream-pm10-2026-to-2026-01-20.cells")


def test_the_plan_command_prints_the_matrix_and_the_superseded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    async def last_days(variables: list[Variable]) -> dict[Variable, date | None]:
        return dict.fromkeys(variables, LAST_DAY) | {Variable.DUST: None}

    monkeypatch.setattr(cli, "_cams_stream_last_days", last_days)
    built = tmp_path / "built.txt"
    built.write_text(
        "cams-stream-pm10-2026-to-2026-01-13.cells\ncams-stream-ozone-2026-to-2026-01-20.cells\n",
        encoding="utf-8",
    )
    superseded = tmp_path / "superseded.txt"

    code = cli.main(
        [
            "cams-stream-plan",
            "--variables",
            "pm10,ozone,dust",
            "--built",
            str(built),
            "--superseded",
            str(superseded),
        ]
    )

    assert code == 0
    assert json.loads(capsys.readouterr().out) == [
        {
            "asset": "cams-stream-pm10-2026-to-2026-01-20.cells",
            "variable": "pm10",
            "year": 2026,
            "last_day": "2026-01-20",
        }
    ]
    assert superseded.read_text(encoding="utf-8") == "cams-stream-pm10-2026-to-2026-01-13.cells"


def test_the_last_days_are_asked_of_the_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    class Open:
        async def __aenter__(self) -> FakeBucket:
            return FakeBucket(until=hour_of(datetime.now(UTC).date()) - 3)

        async def __aexit__(self, *_: object) -> None:
            return None

    monkeypatch.setattr(cams_stream, "open_bucket", Open)

    found = run(cli._cams_stream_last_days([Variable.PM10, Variable.OZONE]))

    expected = datetime.now(UTC).date() - timedelta(days=2)
    assert found == {Variable.PM10: expected, Variable.OZONE: expected}


def test_the_build_command_builds_the_asked_year(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    jobs: list[StreamJob] = []

    async def fake(job: StreamJob, out: Path) -> Path:
        jobs.append(job)
        return out / job.asset_name

    monkeypatch.setattr(cli, "_cams_stream_build_with_bucket", fake)

    code = cli.main(
        [
            "cams-stream-build",
            "--variable",
            "ozone",
            "--year",
            "2026",
            "--last-day",
            "2026-01-20",
            "--out",
            str(tmp_path),
        ]
    )

    assert code == 0
    assert jobs == [OZONE]
    assert capsys.readouterr().out.strip() == str(tmp_path / OZONE.asset_name)


def test_the_build_command_reads_the_real_bucket_through_its_class(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Open:
        async def __aenter__(self) -> FakeBucket:
            return FakeBucket()

        async def __aexit__(self, *_: object) -> None:
            return None

    monkeypatch.setattr(cams_stream, "open_bucket", Open)
    monkeypatch.setattr(cams_stream, "build", _small(cams_stream.build))

    path = run(cli._cams_stream_build_with_bucket(JOB, tmp_path))

    assert path.exists()


def _small(real: Any) -> Any:
    async def build_small(job: StreamJob, out: Path, bucket: Any) -> Path:
        path: Path = await real(job, out, bucket, band_rows=4, rows=ROWS, columns=COLUMNS)
        return path

    return build_small


def test_the_check_command_fails_on_an_asset_that_disagrees(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = run(build(JOB, tmp_path, FakeBucket(), band_rows=ROWS, rows=ROWS, columns=COLUMNS))
    summary = tmp_path / "summary.md"

    class Open:
        shift = 0.0

        async def __aenter__(self) -> FakeBucket:
            return FakeBucket(shift=Open.shift)

        async def __aexit__(self, *_: object) -> None:
            return None

    monkeypatch.setattr(cams_stream, "open_bucket", Open)

    assert cli.main(["cams-stream-check", str(path), "--summary", str(summary)]) == 0
    Open.shift = 2.0
    assert cli.main(["cams-stream-check", str(path), "--summary", str(summary)]) == 1
    assert summary.read_text(encoding="utf-8").count("###") == 2
    assert "✗" in capsys.readouterr().out
