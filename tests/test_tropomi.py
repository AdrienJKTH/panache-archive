import json
import shutil
import time
from datetime import UTC, date, datetime
from pathlib import Path

import netCDF4
import numpy as np
import pytest

from panache_archive import cli, tropomi


def orbit_name(start: str, end: str, number: int = 39550, processor: str = "020800") -> str:
    return f"S5P_OFFL_L2__NO2____{start}_{end}_{number}_03_{processor}_20250602T172338.nc"


def listing(*names: str) -> bytes:
    contents = "".join(
        f"<Contents><Key>OFFL/L2__NO2___/2025/06/01/{name}</Key><Size>1</Size></Contents>"
        for name in names
    )
    return (
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"{contents}</ListBucketResult>"
    ).encode()


def write_orbit(
    path: Path,
    lat: list[float],
    lon: list[float],
    column: list[float],
    quality: list[float],
    *,
    units: str = "mol m-2",
    scale_quality: bool = True,
) -> None:
    """A level-2 file's group `PRODUCT` with one scanline of pixels."""
    count = len(lat)
    with netCDF4.Dataset(path, "w") as dataset:
        product = dataset.createGroup("PRODUCT")
        product.createDimension("time", 1)
        product.createDimension("scanline", 1)
        product.createDimension("ground_pixel", count)
        for name, values in (("latitude", lat), ("longitude", lon)):
            variable = product.createVariable(name, "f4", ("time", "scanline", "ground_pixel"))
            variable[0, 0, :] = values
        variable = product.createVariable(
            "nitrogendioxide_tropospheric_column",
            "f4",
            ("time", "scanline", "ground_pixel"),
            fill_value=9.96921e36,
        )
        variable.units = units
        variable[0, 0, :] = np.ma.masked_invalid(column)
        if scale_quality:
            qa = product.createVariable("qa_value", "u1", ("time", "scanline", "ground_pixel"))
            qa.scale_factor = 0.01
            qa[0, 0, :] = quality
        else:
            qa = product.createVariable("qa_value", "u1", ("time", "scanline", "ground_pixel"))
            qa.set_auto_maskandscale(False)
            qa[0, 0, :] = np.round(np.asarray(quality) * 100)


def test_the_listing_gives_its_keys_and_sizes() -> None:
    body = (
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        "<Contents><Key>a/b.nc</Key><Size>615632888</Size></Contents>"
        "<Contents><Key>a/no-size</Key></Contents>"
        "</ListBucketResult>"
    )

    assert tropomi.parse_listing(body.encode()) == [("a/b.nc", 615632888)]


def test_only_the_orbits_over_europe_are_kept_in_order_of_start() -> None:
    names = (
        orbit_name("20250601T112941", "20250601T131111", 39556),
        orbit_name("20250601T012040", "20250601T030210", 39550),  # the night side
        orbit_name("20250601T080641", "20250601T094811", 39554, "020900"),
        orbit_name("20250601T174340", "20250601T192511", 39560),  # after the window
        orbit_name("20250601T150000", "20250601T163000", 39559),
    )
    asked: list[str] = []

    def fetch(url: str) -> bytes:
        asked.append(url)
        return listing(*names, "not-an-orbit.txt")

    found = tropomi.orbits_of(date(2025, 6, 1), fetch)

    assert [orbit.start.hour for orbit in found] == [8, 11, 15]
    assert [orbit.processor for orbit in found] == ["020900", "020800", "020800"]
    assert asked == [
        "https://meeo-s5p.s3.amazonaws.com/?list-type=2&prefix=OFFL/L2__NO2___/2025/06/01/"
    ]
    assert found[0].url == (
        "https://meeo-s5p.s3.amazonaws.com/OFFL/L2__NO2___/2025/06/01/" + names[2]
    )


def test_the_pixels_are_filtered_by_quality_and_domain(tmp_path: Path) -> None:
    path = tmp_path / "orbit.nc"
    write_orbit(
        path,
        lat=[45.76, 45.76, 45.76, 10.0, 45.76, 45.76],
        lon=[4.86, 4.86, 4.86, 4.86, 50.0, 4.86],
        column=[1e-4, 2e-4, np.nan, 1e-4, 1e-4, -1e-5],
        quality=[0.9, 0.5, 0.9, 0.9, 0.9, 0.76],
    )

    pixels = tropomi.read_pixels(path)

    # Kept: the first (QA 0.9) and the last (QA 0.76, a negative column stays); not the cloudy
    # one, the missing one, nor those outside the domain.
    np.testing.assert_allclose(pixels.column, [1e-4 * 60221.4076, -1e-5 * 60221.4076], rtol=1e-6)
    np.testing.assert_allclose(pixels.lat, [45.76, 45.76], rtol=1e-6)


def test_unscaled_quality_bytes_are_read_as_hundredths(tmp_path: Path) -> None:
    path = tmp_path / "orbit.nc"
    write_orbit(path, [45.76, 45.76], [4.86, 4.86], [1e-4, 1e-4], [0.9, 0.5], scale_quality=False)

    assert tropomi.read_pixels(path).column.size == 1


def test_another_unit_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "orbit.nc"
    write_orbit(path, [45.76], [4.86], [1e-4], [0.9], units="molec cm-2")

    with pytest.raises(ValueError, match="molec cm-2"):
        tropomi.read_pixels(path)


def test_pixels_are_summed_on_the_cell_holding_their_centre() -> None:
    pixels = tropomi.Pixels(
        lat=np.array([45.76, 45.79, 45.81, 30.0, 71.99]),
        lon=np.array([4.86, 4.80, 4.86, -25.0, 44.99]),
        column=np.array([4.0, 8.0, 10.0, 1.0, 2.0]),
    )

    binned = tropomi.bin_pixels(pixels)

    row, column = 157, 298  # Lyon's cell: 45.7-45.8° N, 4.8-4.9° E
    assert binned.count[row, column] == 2
    assert binned.total[row, column] == 12.0
    assert binned.count[row + 1, column] == 1
    assert binned.count[0, 0] == 1
    assert binned.count[-1, -1] == 1
    assert binned.count.sum() == 5
    mean = binned.mean()
    assert mean[row, column] == 6.0
    assert np.isnan(mean[10, 10])
    assert mean.dtype == np.float32


def test_a_pixel_on_the_edge_of_a_cell_is_not_taken_for_the_cell_below() -> None:
    pixels = tropomi.Pixels(np.array([45.8]), np.array([4.8]), np.array([1.0]))

    binned = tropomi.bin_pixels(pixels)

    assert binned.count[158, 298] == 1


def test_the_months_to_build_are_the_settled_ones_the_release_lacks() -> None:
    built = {"tropomi-no2-2025-01.npz"}

    jobs = tropomi.plan([2025], built, date(2025, 3, 20))

    # February ends on the 28th, 14 days before the 14th of March; March is not over.
    assert [job.month for job in jobs] == [2]
    assert jobs[0].asset_name == "tropomi-no2-2025-02.npz"
    assert [job.month for job in tropomi.plan([2025], set(), date(2026, 6, 1))] == list(
        range(1, 13)
    )


def test_a_month_is_binned_from_its_orbits_and_the_files_are_deleted(tmp_path: Path) -> None:
    names = {
        1: [orbit_name("20250201T104340", "20250201T122511", 39701)],
        2: [
            orbit_name("20250202T104340", "20250202T122511", 39702),
            orbit_name("20250202T122511", "20250202T140641", 39703, "020900"),
            orbit_name("20250202T000000", "20250202T014000", 39704),
        ],
    }

    def fetch(url: str) -> bytes:
        return listing(*names.get(int(url.split("/")[-2]), []))

    # The orbits are written here, before the build: `fetch_file` runs on the build's threads,
    # outside `NETCDF_LOCK`, so like a real download it only moves bytes (netCDF-C segfaults).
    served = {}
    for number, value in (("39701", 2e-4), ("39702", 4e-4), ("39703", 8e-4)):
        served[number] = tmp_path / f"{number}.nc"
        write_orbit(served[number], [45.76], [4.86], [value], [0.9])

    def fetch_file(url: str, destination: Path) -> None:
        shutil.copyfile(served[url.split("_")[-4]], destination)

    out = tmp_path / "out"
    work = tmp_path / "work"

    path = tropomi.build(tropomi.TropomiJob(2025, 2), out, work, fetch=fetch, fetch_file=fetch_file)

    assert path == out / "tropomi-no2-2025-02.npz"
    assert list(work.iterdir()) == []
    row, column = 157, 298
    with np.load(path) as asset:
        mean, count = asset["mean"], asset["count"]
        about = json.loads(str(asset["about"]))
    assert mean.shape == (28, tropomi.ROWS, tropomi.COLUMNS)
    assert count.dtype == np.uint16
    assert mean[0, row, column] == pytest.approx(2e-4 * 60221.4076, rel=1e-5)
    assert mean[1, row, column] == pytest.approx(6e-4 * 60221.4076, rel=1e-5)
    assert count[1, row, column] == 2
    assert np.isnan(mean[2, row, column])
    assert about["orbits"] == 3
    assert about["processors"] == ["020800", "020900"]
    assert about["grid"]["rows"] == 420
    assert "Copernicus" in about["attribution"]


def test_a_month_without_orbits_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no orbit over Europe"):
        tropomi.build(
            tropomi.TropomiJob(2025, 2),
            tmp_path / "out",
            tmp_path / "work",
            fetch=lambda _url: listing(),
        )


def test_a_download_is_tried_again_then_raised(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    attempts: list[str] = []

    class Answer:
        def __init__(self, body: bytes) -> None:
            self._body, self._sent = body, False

        def __enter__(self) -> "Answer":
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def read(self, _size: int = -1) -> bytes:
            body, self._body = self._body, b""
            return body

    def urlopen(url: str, **_: object) -> Answer:
        attempts.append(url)
        if len(attempts) == 1:
            raise ConnectionResetError("reset")
        return Answer(b"orbit")

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    tropomi.download("https://example.com/orbit.nc", tmp_path / "orbit.nc")

    assert (tmp_path / "orbit.nc").read_bytes() == b"orbit"
    assert len(attempts) == 2

    def always(_url: str, **_: object) -> Answer:
        raise ConnectionResetError("reset")

    monkeypatch.setattr("urllib.request.urlopen", always)
    with pytest.raises(ConnectionResetError):
        tropomi.download("https://example.com/orbit.nc", tmp_path / "orbit.nc")


def test_the_plan_command_prints_the_matrix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    built = tmp_path / "built.txt"
    built.write_text("tropomi-no2-2025-01.npz\n", encoding="utf-8")
    monkeypatch.setattr(tropomi, "SETTLED_DAYS", 0)

    code = cli.main(["tropomi-plan", "--years", "2019", "--built", str(built)])

    assert code == 0
    jobs = json.loads(capsys.readouterr().out)
    assert len(jobs) == 12
    assert jobs[0] == {"asset": "tropomi-no2-2019-01.npz", "year": 2019, "month": 1}


def test_the_build_command_prints_the_asset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    built: list[tuple[tropomi.TropomiJob, Path]] = []

    def build(job: tropomi.TropomiJob, out: Path, _workdir: Path) -> Path:
        built.append((job, out))
        return out / job.asset_name

    monkeypatch.setattr(tropomi, "build", build)

    code = cli.main(["tropomi-build", "--year", "2025", "--month", "3", "--out", str(tmp_path)])

    assert code == 0
    assert built == [(tropomi.TropomiJob(2025, 3), tmp_path)]
    assert capsys.readouterr().out.strip() == str(tmp_path / "tropomi-no2-2025-03.npz")


def test_an_orbit_meets_the_window_by_its_span() -> None:
    def orbit(start: datetime, end: datetime) -> tropomi.Orbit:
        return tropomi.Orbit("key", start, end, "020800")

    day = datetime(2025, 6, 1, tzinfo=UTC)
    assert orbit(day.replace(hour=8), day.replace(hour=9, minute=30)).sees_europe()
    assert not orbit(day.replace(hour=7), day.replace(hour=8, minute=59)).sees_europe()
    assert not orbit(day.replace(hour=16, minute=45), day.replace(hour=18)).sees_europe()


def test_orbits_are_opened_one_at_a_time(tmp_path: Path) -> None:
    """netCDF-C is not thread-safe: two orbits read at once crashed the first run."""
    names = [orbit_name("20250201T104340", "20250201T122511", 39700 + n) for n in range(8)]
    inside = []
    overlaps = []

    def read(_path: Path) -> tropomi.Pixels:
        inside.append(1)
        overlaps.append(len(inside))
        time.sleep(0.01)
        inside.pop()
        return tropomi.Pixels(np.array([45.76]), np.array([4.86]), np.array([1.0]))

    def fetch(url: str) -> bytes:
        return listing(*names) if url.split("/")[-2] == "01" else listing()

    tropomi.build(
        tropomi.TropomiJob(2025, 2),
        tmp_path / "out",
        tmp_path / "work",
        fetch=fetch,
        fetch_file=lambda _url, destination: destination.touch(),
        read=read,
    )

    assert len(overlaps) == 8
    assert max(overlaps) == 1
