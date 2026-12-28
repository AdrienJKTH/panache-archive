"""Fetches other producers' annual NO2 maps for Panache's comparison (Panache's D253), only the
files needed out of each remote zip, by HTTP ranges:

- CHROMAP v1.0 (Ineris, CC BY 4.0, https://zenodo.org/records/24775710), each year's NetCDF file
  written as `chromap-no2-<year>.npz` (lat, lon, no2);
- London's emissions inventory (GLA, OGL v3), NO2 of 2019 and 2022, as ASCII grids.

Usage: uv run --no-project --with h5py --with numpy scripts/fetch-rival-maps.py DIR
"""

import struct
import sys
import time
import urllib.request
import zipfile
import zlib
from io import RawIOBase
from pathlib import Path

import h5py
import numpy as np

CHROMAP = "https://zenodo.org/api/records/24775710/files/NO2.zip/content"
LONDON = {
    "london-2019.asc": (
        "https://data.london.gov.uk/download/e758q/173ed1c2-26c4-4286-96d8-12da40a0c94f/"
        "LAEI2019-Concentrations-Data-ASCII.zip",
        "LAEI2019-Concentrations-Data-ASCII/laei_LAEI2019_2019_Base_Final_CorNOx15_NO2.asc",
    ),
    "london-2022.asc": (
        "https://data.london.gov.uk/download/2lg5g/d44/LAEI2022-Concentrations-Data-ASCII.zip",
        "ASCII/LAEI2022_V1_NO2.asc",
    ),
}
LOCAL_HEADER = struct.Struct("<4s5H3I2H")
CHUNK = 1 << 20


def opened(url: str, first: int, last: int):
    for attempt in range(6):
        try:
            headers = {"Range": f"bytes={first}-{last}", "User-Agent": "panache-archive"}
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120)
        except OSError:
            if attempt == 5:
                raise
            time.sleep(10 * (attempt + 1))
    raise AssertionError


class Remote(RawIOBase):
    """A remote file, enough of one for `zipfile` to read its directory."""

    def __init__(self, url: str) -> None:
        self.url, self.at = url, 0
        with opened(url, 0, 0) as answer:
            self.size = int(answer.headers["Content-Range"].rsplit("/", 1)[1])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, offset: int, whence: int = 0) -> int:
        self.at = offset + {0: 0, 1: self.at, 2: self.size}[whence]
        return self.at

    def read(self, size: int = -1) -> bytes:
        size = self.size - self.at if size < 0 else min(size, self.size - self.at)
        if size <= 0:
            return b""
        with opened(self.url, self.at, self.at + size - 1) as answer:
            data = answer.read()
        self.at += len(data)
        return data


def extract(url: str, held: zipfile.ZipInfo, target: Path) -> None:
    """One file of a remote zip, in one range, checked by its size and CRC."""
    remote = Remote(url)
    remote.seek(held.header_offset)
    *_, name, extra = LOCAL_HEADER.unpack(remote.read(LOCAL_HEADER.size))
    first = held.header_offset + LOCAL_HEADER.size + name + extra
    for attempt in range(4):
        inflate = zlib.decompressobj(-15) if held.compress_type else None
        crc = size = 0
        with opened(url, first, first + held.compress_size - 1) as answer, target.open("wb") as out:
            try:
                while chunk := answer.read(CHUNK):
                    data = inflate.decompress(chunk) if inflate else chunk
                    out.write(data)
                    crc, size = zlib.crc32(data, crc), size + len(data)
            except OSError as error:
                print(f"cut, again: {error!r}", flush=True)
        if (size, crc) == (held.file_size, held.CRC):
            return
        time.sleep(15 * (attempt + 1))
    raise SystemExit(f"{held.filename} was not downloaded whole")


def main(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, inside) in LONDON.items():
        extract(url, zipfile.ZipFile(Remote(url)).getinfo(inside), folder / name)
        print(name, flush=True)
    for held in zipfile.ZipFile(Remote(CHROMAP)).infolist():
        if not held.filename.endswith(".nc"):
            continue
        year = held.filename[-7:-3]
        path = folder / "chromap.nc"
        extract(CHROMAP, held, path)
        with h5py.File(path) as read:
            values = read["no2_average"]
            missing = values.attrs.get("_FillValue")
            no2 = np.asarray(values[...], dtype=np.float32)
            if missing is not None:
                no2[no2 == np.float32(np.ravel(missing)[0])] = np.nan
            shown = no2[np.isfinite(no2)]
            print(year, no2.shape, f"{shown.size} cells", flush=True)
            np.savez(
                folder / f"chromap-no2-{year}.npz",
                lat=read["lat"][...],
                lon=read["lon"][...],
                no2=no2,
            )
        path.unlink()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
