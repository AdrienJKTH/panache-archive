ERA5's height of the 500 hPa surface over Europe and the North Atlantic's edge, for [Panache](https://github.com/AdrienJKTH/panache)'s circulation analogues (its D203).

- **Content**: the geopotential height (m) of 500 hPa, the mean of 00, 06, 12 and 18 UTC, each day.
- **Grid**: ERA5 at 1°, from 25° N to 80° N and from 40° W to 60° E: 56 rows (south first) by 101 columns.
- **Assets**: one per finished year, `z500-2021.npz`, 2013 onwards: `height` (day, row, column) in whole metres (int16), `lats`, `lons`, `days` (days since 1970-01-01) and `metadata` (JSON). Read with `numpy.load`, without pickle. `src/panache_archive/z500.py` describes it in full.
- **Source**: ERA5 (Hersbach et al. 2020, doi:10.1002/qj.3803), hourly data on pressure levels (doi:10.24381/cds.bd0915c6), Copernicus Climate Change Service, CC-BY 4.0. Contains modified Copernicus Climate Change Service information.
