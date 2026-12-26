# Panache archive

Daily air quality and weather since 2013, from the CAMS European air quality reanalyses and ERA5, for **Panache**, the pollution episode detective: over France, and air quality over the whole CAMS Europe domain.

Panache explains pollution episodes at a place: was a day unusual, and why? It reads each place's history from Open-Meteo, whose free tier allows only a few new places a day, and which serves the reanalysis until 2021 only. This archive holds the reanalysis for every cell at once, so that a history costs no call: France's, which can be drawn as a map, and the whole domain's, read one cell at a time from afar.

## What it holds

One asset per variable and year in the release [`cams-v1`](../../releases/tag/cams-v1), such as `cams-pm10-2021-validated.parquet`:

| Column | Type | |
|---|---|---|
| `lat`, `lon` | float64 | Cell centre, in degrees: cells of 0.1°, centred on x.x0° until 2019 and on x.x5° since 2020 (see below) |
| `day` | date32 | UTC day |
| `mean` | float32 | Daily mean, μg/m³; null with fewer than 18 hours |
| `max_8h_mean` | float32 | Ozone only: the day's highest running 8-hour mean, μg/m³ |

- **Box**: 41 to 51.5° N, 5.5° W to 10° E (mainland France and Corsica, sea included): about 10 MB a variable-year (20 for ozone, with its two columns).
- **Two grids**: the reanalysis moved its grid on 1 January 2020, half a cell north-east. Until 2019 the cells are centred on x.x0° (104 by 154 cells in the box, 41.1 to 51.4° N; Lyon's on 45.8° N, 4.8° E); since 2020 on x.x5° (105 by 155, 41.05 to 51.45° N; Lyon's on 45.75° N, 4.85° E). Each asset keeps its year's own grid. To compare years cell by cell, each of today's cells covers a quarter of four old ones.
- **Variables**, by their Open-Meteo names: `pm10`, `pm2_5`, `nitrogen_dioxide`, `ozone` since 2013; `carbon_monoxide`, `sulphur_dioxide` since 2016; `ammonia`, `dust`, `secondary_inorganic_aerosol` since 2018; `pm10_wildfires` since 2019.
- **Source**: the ensemble median at the surface. The validated reanalysis where it exists (until 2024 today), the interim one after it (`-interim` in the name). An interim year is built again once the validated stream covers it.
- **Days** follow Panache's rules, which are those of EU Directive 2008/50/EC: UTC days, 75 % of the data (18 hours for a daily mean; 6 hours for an 8-hour mean and 18 such means for the day's maximum). Each 8-hour mean belongs to the day it ends; 1 January misses the evening before, as in Panache.
- **Values** are rounded to 0.01 μg/m³: far below the reanalysis's own uncertainty, and the files shrink by half or more.
- Each asset's Parquet metadata (key `panache_archive`) repeats its variable, stream, box, rules, licence and attribution.

## The whole domain

One asset per variable and year in the release [`cams-europe-v1`](../../releases/tag/cams-europe-v1), such as `cams-pm10-2021-validated.cells`: the same daily values as France's assets (the same downloads, rules and rounding; each build checks it holds France's numbers exactly), over the whole CAMS Europe grid, 30 to 72° N and 25° W to 45° E: 420 by 700 cells since 2020, about 150 MB a variable-year.

Such a file is too large to read whole for one place, so it is laid out to give one cell's year in two small requests (Panache's decision D66), little-endian throughout:

| Part | Bytes | |
|---|---|---|
| Header | 64 | `PANCELLS`, version (1), statistics, cells per frame (8), then the grid: centre of the south-west cell, step (0.1°), rows and columns; the first day (days since 1970-01-01), the days, the scale (100) and the length of the metadata |
| Offset table | 8 per frame, plus 8 | Where each frame starts, and where the last one ends. A frame holds 8 cells of a latitude row: the frame of row `r` and column `c` is `r × ceil(columns / 8) + c // 8`, so its two offsets lie at byte `64 + 8 × frame` |
| Frames | ~4 KB each | 16 bytes saying which cells follow (row, first column, cells, days), then zstd over the int32 values in hundredths of μg/m³ (−2³¹ where missing), shaped (statistic, cell, day) and byte-stream split (the first byte of every value, then the second, …) |
| Metadata | | JSON: variable, unit, statistics, stream, box, licence, attribution |

- **Statistics**: the daily mean, and for ozone the daily mean then the highest 8-hour mean, in one file.
- **Reading one cell** (`panache_archive.cells.read_cell`, or from afar with HTTP ranges): read the 16 bytes of its frame's offsets, then the frame; check its 16 first bytes; decompress; un-split; pick the cell.
- **The two grids** are kept as for France: each file holds its year's own grid, given by its header. Until 2017 the reanalysis stops at 70° N: its files of 2013-2017 have 401 rows, not 421 (Panache's D78).

**Each cell's record** (Panache's D134): the release [`cams-europe-records-v1`](../../releases/tag/cams-europe-records-v1) stacks a variable's consecutive validated years of one grid into one file of the same format, one cell a frame, such as `cams-pm10-2020-2024.cells`: a cell's years in two requests, where the yearly assets take two a year and hold seven neighbours beside it. A cell compresses less alone: wildfire PM10 2020-2024 takes 190 MB where its years take 110 MB, but a cell's five years read 0.65 KB where they read 2.9 KB. One record a grid: 2013-2019 (421 rows, the northern ones null until 2017) and 2020 onwards. The values are the yearly assets' very hundredths: the [`Records`](.github/workflows/records.yml) workflow checks every day of 400 cells and the grid's corners against them before publishing, and builds only what the release lacks (`panache-archive records-plan`, `records-build`, `records-check`). Run it again when the archive gains a validated year: the longer record is built beside the shorter one.

## How it is built

The ADS cannot cut its reanalysis to an area: every request returns the whole European grid, 0.8 GB per variable and month, about 1 TB for the archive. So the [`CAMS`](.github/workflows/cams.yml) workflow runs on GitHub's machines:

1. **Plan**: asks the ADS which years each variable offers whole, and lists those the release lacks.
2. **Build**, one job per variable-year: downloads each month, keeps the domain's box, sums up its days band of latitudes by band (a whole month of the grid would take 1.75 GB per array), deletes the month, then publishes the asset.
3. **Check**: compares each asset with what Open-Meteo serves at Paris, Lyon, Grenoble and Bordeaux (Lyon, Madrid, Warsaw, Athens and Helsinki for the whole domain). Both come from the same reanalysis until 2021, so their daily values must agree but for rounding: Open-Meteo rounds its hours to 0.1 μg/m³, or to whole μg/m³ for some variables such as ozone, so a day may differ by half that step (plus 0.005 for the archive's own rounding). A whole-domain asset must also hold its France twin's numbers exactly, every year.

Run it from the Actions tab, or:

```bash
gh workflow run cams.yml -f domain=europe -f variables=all -f years=all
```

Labelling a pull request `pilot` tries its code on February 2021 (PM10 and ozone, over France and the whole domain) and February 2019 (the old grid), with each build's time and peak memory, and attaches the assets to the run.

### The supervisor

The [`Supervise`](.github/workflows/supervise.yml) workflow pilots the runs of each domain: after each build job, whenever a CAMS run ends, and every 15 minutes (GitHub's cron is late at times), it

- launches a CAMS run when assets are missing and none is on (a run builds only what the release lacks, so failures are retried);
- leaves out an asset that failed 3 times, until someone looks (the CAMS input `skip`);
- deletes an interim asset once its validated twin is built;
- reports progress in the domain's issue, **Archive progress** and **Archive progress, whole domain**: every asset in a grid, the pace and the time left, and a comment on each event (a run ended, an asset stuck, a check that disagrees, the archive complete), which GitHub notifies.

Its decisions are `panache-archive supervise`'s, tested like the rest; it keeps its last snapshot in the issue's body.

### The Hugging Face mirror

Every release (the whole domain's, France's, and the downscaling's) is mirrored on Hugging Face, in the public dataset [`adrien4916/air_qual_indicators`](https://huggingface.co/datasets/adrien4916/air_qual_indicators) (one folder per release), which Panache reads when GitHub fails (its decisions D66, D71 and D72). After each run that publishes assets and every three hours, the [`Mirror`](.github/workflows/mirror.yml) workflow (`panache-archive mirror`, through `huggingface_hub`):

- uploads every asset the mirror lacks, or holds with another size or SHA-256 (in batches of at most 4 GB, one commit each, each file checked against the release's digest);
- deletes the files the release no longer holds (an interim year replaced by its validated twin);
- keeps the dataset card, [`docs/hugging-face-card.md`](docs/hugging-face-card.md), which describes the format and how to read one cell.

It writes with the repository secret `HF_TOKEN` (a token of the dataset's owner, with write access).

### The private dataset

What the archive's data are used to learn is not published: the trained models (the forecast's boosters and their calibration, the downscaling's `*.lgb.txt`, whose text files carry the feature names), the experiments' tables and scores, and the maps built from them (the 1 km maps, the maps of causes, of the unusual and of the index, the day's maps and their correction by the stations, the seasonal edges and the stations' innovations) live in the private Hugging Face dataset `adrien4916/panache-models` (`panache-archive private`, `panache_archive.private`), one folder per release name. The workflows that build them (`Forecast models`, `Downscaled maps`, `Downscaled maps, Europe`, `Forecast experiment`) write there with `HF_TOKEN` and publish nothing of them to a release, an artifact, a log or a step summary; `Mirror` leaves them out; the bands and parts that wait between jobs go there too (`scratch/`, `pilots/`), never into an artifact, and `Squash the private dataset` frees the quota every Monday. [`Delete from the private dataset`](.github/workflows/private-delete.yml) takes a folder or some of its files out by hand, the owner's choice when the quota is short, its name typed twice. The sections below say what the releases held and how the files are laid out: the maps are no longer published, their workflows write to the private dataset. Panache's backend reads them with a read token. [`Move to the private dataset`](.github/workflows/private-move.yml) copied the ones published before.

## CAMS stream, the year under way

The reanalysis comes months late; the days since come from Open-Meteo's open-data bucket (CC BY 4.0), which stitches the first 24 hours of each daily run of CAMS Europe (`cams_europe/<variable>/chunk_N.om`, from 12 December 2023). Panache read a new place's year under way from it one cell at a time, about 1,390 requests (its decision D137). The [`CAMS stream`](.github/workflows/cams-stream.yml) workflow (`panache-archive cams-stream-plan`, `cams-stream-build` and `cams-stream-check`) sums those days up for the whole domain each Wednesday and writes one `.cells` asset a pollutant (one cell a frame, as the records), `cams-stream-pm10-2026-to-2026-12-02.cells`, from 1 January to the last day the stream holds final (the bucket's last hours are the latest run's forecast, so yesterday at the latest). A published file never changes: the new one replaces the earlier. Each build is checked against the bucket's hours read at five cells. Panache's backend reads the asset first, and the bucket only for the days after it (Panache's D142).

These are the stream's days, forecasts and not the reanalysis, so they are kept apart from `cams-europe-v1`, and private like what Panache computes: the folder `cams-europe-stream-v1` of the private dataset (`panache-archive private`), never a release nor the public mirror. Labelling a pull request `pilot-cams-stream` builds ozone's January and checks it.

## ERA5 daily weather

The release [`era5-v1`](../../releases/tag/era5-v1) holds one asset per year, such as `era5-2021.parquet`: France's daily weather from ERA5 (0.25°, 43 by 63 grid points, the same box), with the nine daily variables of Panache's weather model:

| Column | Unit | |
|---|---|---|
| `temperature_2m_mean` | °C | The grid's: Open-Meteo's archive API adds an altitude correction, a constant at a place (+1.22 °C at Lyon) |
| `relative_humidity_2m_mean` | % | From hourly temperature and dew point (Magnus) |
| `wind_speed_10m_mean` | m/s | From each hour's components |
| `wind_direction_10m_dominant` | ° | Of the day's mean wind, where it blows from |
| `pressure_msl_mean` | hPa | |
| `precipitation_sum` | mm | The 24 hours ending in the day (01:00 to 24:00 UTC): ERA5's accumulations end at their time stamp |
| `shortwave_radiation_sum` | MJ/m² | Same hours |
| `cloud_cover_mean` | % | |
| `boundary_layer_height` | m | The day's mean, as Panache averages it |

- **Source**: Open-Meteo keeps ERA5 hourly in its public bucket on AWS Open Data, read over HTTPS with no account and no quota (`year_YYYY.om` files, then 504-hour chunks), with [omfiles](https://github.com/open-meteo/python-omfiles).
- **Days**: UTC; a mean needs 18 hours, a total all 24, as in the CAMS assets.
- **Check**: against the archive API at the four places. Temperature agrees once its constant offset is removed. Humidity is judged by correlation (r ≥ 0.99), since the API derives it from altitude-corrected temperature and dew point. Rain is checked against the API's hours summed over the archive's day (01:00 to 24:00), since the API's own daily sum now takes the hours stamped 00:00 to 23:00 (Panache's D62). The other columns agree within rounding.
- The [`ERA5`](.github/workflows/era5.yml) workflow builds the years the release lacks, from 2013 to the last year the bucket holds whole; labelling a pull request `pilot-era5` tries it on January 2021. Where the bucket's hours stop comes from its [`meta.json`](https://openmeteo.s3.amazonaws.com/data/copernicus_era5/static/meta.json) (`data_end_time`, about five days back); a month counts once the bucket holds the next month's first hour, for its last day's rain, and a day more.

**The whole domain** (Panache's D71): the release [`era5-europe-v1`](../../releases/tag/era5-europe-v1) holds the same nine columns over the whole CAMS Europe domain, 30 to 72° N and 25° W to 45° E (169 by 281 points), as `.cells` files such as `era5-2021.cells` ([the format](#the-whole-domain), one point a frame: a point's year is ~6 KB). The domain is read from the bucket in bands of 24 latitudes. Each asset is checked against the archive API at Lyon, Madrid, Warsaw, Athens and Helsinki, and must hold its France twin's numbers exactly.

The whole domain also keeps **the year under way** as its months out so far, such as `era5-2026-01-09.cells` (Panache's D75), so that a click reads this year's ERA5 from the archive too. Each Monday the workflow adds the months the bucket completed since, then deletes the year's earlier part. The last months are ERA5T, ERA5's first release, which ECMWF confirms two to three months later and very rarely corrects. France's archive, downloaded whole, keeps whole years only. Run it by hand with:

```bash
gh workflow run era5.yml -f domain=europe -f years=all
```

## ERA5's 500 hPa height

The release [`era5-z500-v1`](../../releases/tag/era5-z500-v1) holds the daily height of the 500 hPa surface at 1°, over 25-80° N and 40° W-60° E, one `.npz` a finished year since 2013 (Panache's D203, for its circulation analogues). The [`Z500`](.github/workflows/z500.yml) workflow asks the Climate Data Store for each missing year and compares a day with ARCO-ERA5; labelling a pull request `pilot-z500` tries its code on January 2021. See [`docs/era5-z500-release.md`](docs/era5-z500-release.md).

## MERRA-2 daily aerosols

The release [`merra2-europe-v1`](../../releases/tag/merra2-europe-v1) holds NASA's MERRA-2 aerosols over the whole CAMS domain (Panache's D72), for the second opinion on an episode's aerosols (its D68): one `.cells` asset per year, such as `merra2-2021.cells`, and the year under way as its months out so far, such as `merra2-2026-01-09.cells`.

| Statistic | Unit | |
|---|---|---|
| `DUSMASS` | μg/m³ | Dust, its five bins up to 20 µm |
| `OCSMASS` | μg/m³ | Organic carbon, from every source |
| `BCSMASS` | μg/m³ | Black carbon, from every source |

- **Source**: MERRA-2 tavg1_2d_aer_Nx (M2T1NXAER) V5.12.4, hourly, 0.5° by 0.625°, doi:[10.5067/KLICLTZ8EM9D](https://doi.org/10.5067/KLICLTZ8EM9D). NASA's Cloud OPeNDAP cuts each daily file to the domain and the three species (~1.8 MB a day), with an Earthdata Login token (the secret `EARTHDATA_TOKEN`). A few months were reprocessed: their files are `MERRA2_401`, read when `MERRA2_400` is not found.
- **Days**: UTC daily means of at least 18 hours.
- **Grid**: 85 by 113 cells, from 30° N every 0.5° and from 25° W every 0.625°: version 2 of the format, for its two steps; one cell a frame.
- **Check**: against Giovanni's hours at Lyon, Madrid, Warsaw, Athens and Helsinki, the same values but for the archive's rounding (0.005 μg/m³) and Giovanni's 6 significant digits (up to 5 millionths of the value, 0.0013 μg/m³ on 259 μg/m³ of dust).
- The [`MERRA-2`](.github/workflows/merra2.yml) workflow builds what the release lacks, and each Monday the months MERRA-2 put out since (it comes out a few weeks after each month), replacing the year under way's asset. Labelling a pull request `pilot-merra2` tries it on February 2021.

```bash
gh workflow run merra2.yml -f years=all
```

## Downscaling inputs

What Panache's downscaling of CAMS to 1 km over France learns from and maps with (Panache's D74), built by the `Downscaling inputs` workflow into the release `downscaling-v1`:

- `stations-fr-<pollutant>.parquet` (`pm2_5`, `nitrogen_dioxide`, `pm10`, `ozone`, `sulphur_dioxide`): one row per sampling point and UTC day (`sampling_point`, `day`, `mean` in µg/m³, `hours`, the day's valid hours), from the EEA's validated hours (E1a), 2013 to the last complete year. `mean` is the statistic the European Air Quality Index classes the pollutant by, named in the metadata (`statistic`) and computed as the CAMS days are (`daily`): the daily mean, from at least 18 valid hours; for ozone, the day's maximum 8-hour mean, from at least 18 valid 8-hour means of at least 6 hours. The files' hours are UTC+1. Each point's station, position, altitude, type and area, from the EEA's metadata, are in the asset's `panache_archive` metadata (`points`).
- `static-fr-1km.npz`: `population` (inhabitants/km², GHS-POP 2020), `built_up` (share of the cell, GHS-BUILT-S 2020) and `elevation` (m, Copernicus DEM GLO-90 averaged; 0 or NaN at sea) and `land` (share of the cell on land, Natural Earth 1:10m land without its lakes) on a 1/120° grid over France's box (1,260 by 1,860 cells, twelve by twelve per CAMS cell, rows from the south), with `lats`, `lons` and `about` (JSON). GDAL cuts the sources onto the grid (`scripts/static-layers.sh`).

The same inputs beyond France (Panache's D78), built by the [`Downscaling inputs, Europe`](.github/workflows/downscaling-europe.yml) workflow into the release `downscaling-europe-v1`, France's staying as it is:

- `stations-<country>-<pollutant>.parquet` for 18 countries (FR, GB, IE, ES, PT, IT, CH, DE, AT, CZ, PL, SE, NO, FI, DK, NL, BE, LU) and four pollutants (not SO₂, which did not beat CAMS over France), every station type kept. The EEA's validated series of Great Britain end in 2019. Besides the hours, a mean takes the value a network reports for the whole day on the days without enough hours (`hours` 0, the file's own day): many networks weigh their particles on a filter, all of Switzerland's and nearly all of Ireland's.
- `static-europe-1km.npz`: the same four layers on a 1/120° grid over 35-71.5° N, 11° W-32° E, 4,380 by 5,160 cells, `land` being the share of each cell on the land of those countries and their small neighbours (Natural Earth's countries, by `ADM0_A3`).

```bash
gh workflow run downscaling-europe.yml
```

Labelling a pull request `pilot-downscaling-europe` builds two countries' PM2.5 and the whole fixed layers as the run's artifacts.

Beyond those 18 countries (Panache's P7), the [`Downscaling inputs, domain`](.github/workflows/downscaling-domain.yml) workflow builds the release `downscaling-domain-v1`: the same stations' assets for the 21 other countries with the EEA's stations (TR, RO, GR, SK, MK, BA, BG, HU, RS, HR, IS, EE, LV, LT, SI, CY, MT, AL, ME, XK, AD), and `static-domain-1km.npz`, the four layers on a 1/120° grid over the whole CAMS Europe domain (30-72° N, 25° W-45° E, 5,040 by 8,400 cells). It is a release of its own, so that the 18 countries' learning data stay as they are. No map is built from it before the model is judged there.

```bash
gh workflow run downscaling-domain.yml
```

## Domain maps

Panache's map colourings over the whole CAMS Europe domain (Panache's D78), every day from 2013, in the release `maps-europe-v1`: one `map-<layer>-<year>.days` file per colouring and year, ~2 to 20 KB a day, read a day at a time over HTTP ranges (the format of the downscaled maps below, classes stored at a step of 1):

- `eaqi`: the EAQI band of the day's worst pollutant, 1 to 6;
- `unusual`: the most unusual of PM2.5, PM10 and ozone's 8-hour maximum for the season, 1 (up to p5) to 7 (p99 or more);
- `causes`: the leading mechanism of Panache's verdict on the cell's day, 3 to 12; 1 not in an episode, 2 none standing out;
- `pm2_5`, `pm10`, `nitrogen_dioxide`, `ozone`: a pollutant's own EAQI band, 1 to 6 (Panache's D117).

0 means no class. Each file's JSON counts each day's cells per class.

- **Built by Panache's own backend** (`panache-domain-maps`, checked out at the commit the run is given with the deploy key `PANACHE_DEPLOY_KEY`), from this repository's releases alone: nothing comes from the ADS.
- The [`Domain maps`](.github/workflows/maps.yml) workflow shares the 420 rows out among 12 jobs. Each reads its rows of `cams-europe-v1` and `era5-europe-v1` over HTTP ranges (~1 GB), writes them as France's Parquet assets and weighs every day by the rules of Panache's map of France, which it then matches exactly. A last job stacks the bands and publishes them, and the mirror copies them to Hugging Face. With `pilot`, one band is built as the run's artifact and nothing is published.

```bash
gh workflow run maps.yml -f panache=main -f pilot=6 -f years=2021
gh workflow run maps.yml -f panache=main -f years=all
gh workflow run maps.yml -f panache=main -f years=all -f layers=pollutants
```

## Live maps

Panache's map of today and the next days (Panache's D80), in the release `maps-live-v1`: one `map-<layer>-run-<day>.days` file a run and layer, ~30 KB, holding its four whole UTC days; one `map-<layer>-stream-<year>-to-<day>.days` file for the days between the archive and the run, ~2 MB a year, from CAMS's daily stream; then `live.json`, which names them. These are CAMS's forecasts, not the reanalysis.

- The [`Live maps`](.github/workflows/live.yml) workflow reads CAMS Europe's daily run from Open-Meteo's public bucket, ~50 MB, out about 11:35 UTC, with no account and no quota, and classes it by Panache's own rules (`panache-domain-maps live`).
- It starts every hour, since GitHub's cron is late by hours or skips starts at times (on 2026-11-08, the 12:05 start had not come by 12:45). Each start writes only what changed (`panache-domain-maps live`), so a start with nothing new publishes nothing.
- The stream's days come from the bucket's chunks, 193 hours a file. A first fill of the year adds three months a pass, so it takes a few passes.
- A file never changes once published, and `live.json` is replaced last, so a reader never meets a half-published day. The files `live.json` no longer names are deleted after a week.
- GitHub turns scheduled workflows off after 60 days without activity in a repository: Panache shows the run's age, so a stopped workflow can be seen.

```bash
gh workflow run live.yml -f panache=main
```

## Seasons

Each cell's seasonal edges of Panache's *unusual* colouring (Panache's D80), in the release `seasons-europe-v1`: for every calendar date, the six order statistics (p5, p25, p75, p90, p95, p99) of the same season's daily values in every year of the archive, for PM2.5, PM10 and ozone's 8-hour maximum. They class the days after the archive (CAMS's daily stream and latest run) as the archive's are classed. One `.days` file an indicator and edge, 366 frames at 0.1 µg/m³.

- The [`Seasons`](.github/workflows/seasons.yml) workflow shares the rows out among 12 jobs, which read their band of `cams-europe-v1` as the `Domain maps` workflow does, then one job stacks them and publishes. Run it again when the archive gains a year.

```bash
gh workflow run seasons.yml -f panache=main -f pilot=6
gh workflow run seasons.yml -f panache=main
```

## Downscaled maps

Daily values of the European Air Quality Index's pollutants at 1 km over the land of France's box (PM2.5 and NO₂ first, then PM10, ozone's daily maximum 8-hour mean and SO₂), 2013 to the last complete year (Panache's D74), in the release `downscaled-v1`: one `downscaled-<pollutant>-<year>.days` file per pollutant and year (~1 MB a day, read a day at a time over HTTP ranges), and each pollutant's model (`downscaling-<pollutant>.lgb.txt`).

- **Built by Panache's own backend** (`panache-downscaling-maps`, checked out at the commit the run is given with the read-only deploy key `PANACHE_DEPLOY_KEY`, Panache's repository being private): each pollutant's model is trained once on the EEA's background stations (release `downscaling-v1`), then each year's days are predicted cell by cell from the archive's CAMS (`cams-v1`), ERA5 (`era5-v1`) and the 1 km fixed layers, ~25 s a day.
- The [`Downscaling experiment`](.github/workflows/experiment.yml) workflow measures a pollutant's model against CAMS alone at stations it never saw, before its maps are built.
- The [`Downscaled maps`](.github/workflows/downscaled.yml) workflow trains the models and builds the pollutant-years the release lacks, among the pollutants asked, one job each; a published model is never replaced. With `days`, a pilot builds each year's first days as the run's artifacts.

```bash
gh workflow run downscaled.yml -f panache=main -f years=2021 -f days=3
gh workflow run downscaled.yml -f panache=main -f years=all
```

Over the 18 countries of `downscaling-europe-v1` (Panache's D79), the [`Downscaled maps, Europe`](.github/workflows/downscaled-europe.yml) workflow builds the release `downscaled-europe-v1`, NO₂ in 2025 first. Its models learn from every country's stations and read CAMS and ERA5 over the whole domain (`cams-europe-v1`, `era5-europe-v1`), a year at a time in memory. A year of ~7.8 million cells a day outlasts a job's 6 hours (~85 s a day), so each pollutant-year is shared between `parts` jobs; each publishes its part, and the last one in joins them into the year's `.days` file, so that a year shows as soon as it is built. The latest years come first, 16 jobs at most at once. With `days`, a pilot builds the year's first days, shared between the parts as a year is, and keeps them and the model as the run's artifacts.

```bash
gh workflow run downscaled-europe.yml -f panache=main -f days=6 -f years=2025
gh workflow run downscaled-europe.yml -f panache=main
```

## Town maps

Daily maps of Europe's big towns at 3 arc seconds (~90 by 65 m; Panache's D241): PM2.5, PM10, NO₂ and ozone over the urban centres of 137 towns of 500,000 inhabitants or more in 18 countries, one `downscaled-<pollutant>-<town>-<year>.days` file per pollutant, town (its Eurostat code, `fr001f` for Paris) and year in the format of the downscaled maps, and its monthly means (`typical-…`). The private dataset has no room for them, so they go to the folder `downscaled-towns-v2` of the **public** Hugging Face dataset (`panache-archive public`, `panache_archive.public`, which writes no other folder and refuses a model), without a GitHub release: they would pass its 1,000 assets. The models stay private. The [`Town maps`](.github/workflows/towns.yml) workflow trains the ~100 m models the private dataset lacks, shares a pollutant-year's towns between jobs, and builds those the folder lacks; with `days`, a pilot builds the year's first days into the private dataset. Paris's NO₂ of 2025 by France's own model (D74) stays in the private `downscaled-towns-v1`.

Their days from 1 January 2026 to J+3 (Panache's D245) are in the folder `downscaled-towns-live-v1` of the same dataset, one `.towns` file a pollutant and span of days with every town in it (an index, then each town's `.days` file), named as the 1 km maps of the same days. [`Town maps of the present`](.github/workflows/towns-present.yml) keeps them current after each pass of `Daily 1 km of the present`: the days since the last file, corrected by their stations, then the latest run's forecast, the older ones deleted; by hand, it trains the models and maps every month from a day on.

Before towns beyond France, the [`Fine experiment, Europe`](.github/workflows/fine-experiment-europe.yml) workflow judges the fine model over the 18 countries of `downscaling-europe-v1`: the 1 km model against the same with the fine features of `fine-europe-west-v1` and `fine-europe-east-v1`, at background and traffic stations, out of area and out of country, one job each, each country and station type apart. One day in `every` keeps a job within a runner's memory.

```bash
gh workflow run fine-experiment-europe.yml -f panache=main
```

Before towns of 2026 (Panache's D81), the [`Stream experiment`](.github/workflows/stream-experiment.yml) workflow trains that model on the reanalysis until 2023, then feeds it the reanalysis and CAMS's daily stream over 2024 and 2025 at the same stations: the stream, read from Open-Meteo's bucket on AWS Open Data (~22 GB over the two years, a block at a time), is what a map after the archive would be fed.

```bash
gh workflow run stream-experiment.yml -f panache=main
```

Before 1 km maps of today (Panache's P7), the [`Downscaling the present`](.github/workflows/downscaling-present.yml) workflow judges the 1 km model at the 2025 stations of `downscaling-europe-v1`: on the reanalysis, fed CAMS's daily stream, trained on the stream with ERA5, and trained on it with IFS 0.25°'s weather from the same bucket, one job a pollutant. Its tables and scores go to the private dataset (`present-runs/<run>`), not to the log.

```bash
gh workflow run downscaling-present.yml -f panache=main
```

Before the catch-up, the [`Pilot of the present's 1 km`](.github/workflows/present-pilot.yml) workflow trains the live models of the pollutants that passed (NO2 and ozone), checks a month at the EEA's unverified hours of that month and maps it; models, scores and maps go to the private dataset only.

```bash
gh workflow run present-pilot.yml -f panache=main -f first=2026-10-01 -f last=2026-10-31
```

Then the [`Catch-up of the present's 1 km`](.github/workflows/present-catch-up.yml) workflow maps NO2 and ozone from 1 January 2026 to yesterday with the pilot's models, a job a pollutant and month, into the private dataset's `downscaled-live-v1`; a month already there is skipped.

```bash
gh workflow run present-catch-up.yml
```

From then on the [`Daily 1 km of the present`](.github/workflows/present-daily.yml) workflow maps the days up to yesterday twice a day, a new file each pass, and joins a month's files into one once it is over. It then maps today to J+3 from CAMS's latest run, and stops before writing anything if the private dataset takes more than 95 GB of its 100.

## The compute Space

Panache's button "compute in high definition" calls a free Hugging Face Space, [`adrien4916/panache-compute`](https://huggingface.co/spaces/adrien4916/panache-compute), which computes a view at ~100 m on request (Panache's D74). A public Space's image can be pulled by anyone, and Panache's repository is private, so the [`Compute Space`](.github/workflows/space.yml) workflow (`panache-archive space`) deploys only what `panache.compute_app` and `panache.fetch_archive` import, worked out from their imports, with the Dockerfile and card of [`space/`](space/). The Space builds itself and its data from this repository's public releases.

## Fine layers

Fixed layers at 3 arc seconds (~90 by 65 m) over Europe, as far as CORINE covers it, for Panache's downscaling below 1 km (Panache's D74), in the releases `fine-europe-west-v1` and `fine-europe-east-v1`, split at 15° E since a release holds at most 1,000 assets (`fine-v1` holds France's box, on which the first fine model was trained): one `fine-<south><west>.npz` per 1° tile holding land, rows from the south, ten by ten cells in each 30″ cell of the 1 km layers.

- `corine` (uint8): CORINE Land Cover 2018's class at each cell (the raster's index 1 to 44; `about.corine_codes` gives the CLC codes), requested cut to the box from the Copernicus Land Monitoring Service's API with the secret `CLMS_SERVICE_KEY` (`scripts/clms-corine.sh`). Its objects are at least 25 ha: it tells nothing below ~500 m.
- `population` (uint16, inhabitants/km²) and `built_up` (uint8, 250ths of the cell): GHS-POP and GHS-BUILT-S 2020 at 100 m, averaged onto the grid.
- `elevation` (int16, m): the Copernicus DEM GLO-90.
- `road_major`, `road_primary`, `road_secondary` (uint16, m of road in the cell): OpenStreetMap's motorways and trunks, primary and secondary roads with their links, from Geofabrik's extract of Europe (filtered by osmium, cut into 10 m steps); roads abroad are missing.
- The [`Fine layers`](.github/workflows/fine.yml) workflow fetches CORINE and the roads once, then cuts one block of 10° by 10° a job; labelling a pull request `pilot-fine` builds one block, with the Alps' roads alone, as the run's artifact.

## Development

Python 3.12 with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run ruff check && uv run ruff format --check && uv run mypy && uv run pytest --cov
```

A build on your own machine needs an ADS key (`~/.cdsapirc`, or `CDSAPI_URL` and `CDSAPI_KEY`) and downloads 0.8 GB a month:

```bash
uv run panache-archive build --variable pm10 --year 2021 --months 2
```

## Licence and attribution

The code is under the MIT licence. The data are derived from the CAMS European air quality reanalyses ([DOI 10.24381/7cc0465a](https://doi.org/10.24381/7cc0465a)), under the CC-BY 4.0 licence, and are shared under the same licence:

> Contains modified Copernicus Atmosphere Monitoring Service information [2026]. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.

ERA5 assets are derived from ERA5 hourly data on single levels ([DOI 10.24381/cds.adbb2d47](https://doi.org/10.24381/cds.adbb2d47)), CC-BY 4.0, as stored by [Open-Meteo](https://open-meteo.com/) (CC-BY 4.0):

> Contains modified Copernicus Climate Change Service information [2026]. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains. Weather data by Open-Meteo.com.
