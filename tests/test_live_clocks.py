import numpy as np
import pytest

from panache_archive.live_clocks import (
    COUNTRIES,
    STATED,
    STATIONS,
    Clock,
    clock_of,
    summer_time,
    to_utc,
)


def utc(start: str, clock: Clock) -> str:
    return str(to_utc(np.array([start], "datetime64[s]"), clock)[0].astype("datetime64[h]"))


@pytest.mark.parametrize(
    ("clock", "winter", "summer"),
    [
        (STATED, "2026-01-15T11", "2026-07-15T11"),
        (Clock(2, 2), "2026-01-15T10", "2026-07-15T10"),
        (Clock(1, 2), "2026-01-15T11", "2026-07-15T10"),
    ],
)
def test_an_hour_is_read_on_its_clock(clock: Clock, winter: str, summer: str) -> None:
    assert utc("2026-01-15T12", clock) == winter
    assert utc("2026-07-15T12", clock) == summer


def test_a_clock_that_keeps_summer_time_changes_with_it() -> None:
    local = Clock(1, 2)

    # On 29 March 2026 its 02:00 does not exist: 01:00 UTC is written 03:00.
    assert utc("2026-03-29T01", local) == "2026-03-29T00"
    assert utc("2026-03-29T03", local) == "2026-03-29T01"
    # On 25 October 2026 it writes 02:00 twice, which cannot be told apart.
    assert utc("2026-10-25T01", local) == "2026-10-24T23"
    assert utc("2026-10-25T02", local) == "2026-10-25T00"
    assert utc("2026-10-25T03", local) == "2026-10-25T02"


def test_hours_of_several_years_each_follow_their_own_summer() -> None:
    starts = np.array(["2025-10-20T12", "2026-01-15T12", "2026-07-15T12"], "datetime64[s]")

    found = to_utc(starts, Clock(1, 2)).astype("datetime64[h]").astype(str).tolist()

    assert found == ["2025-10-20T10", "2026-01-15T11", "2026-07-15T10"]
    assert to_utc(starts[:0], Clock(1, 2)).size == 0


def test_summer_time_runs_between_the_last_sundays_of_march_and_october() -> None:
    assert [str(moment) for moment in summer_time(2026)] == ["2026-03-29T01", "2026-10-25T01"]


def test_a_file_has_its_country_s_clock_or_its_station_s_own() -> None:
    assert clock_of("FR", "SPO-FR20062_5") == STATED
    assert clock_of("IT", "SPO.IT1692A_5_beta_2008-01-01") == Clock(1, 2)
    assert clock_of("MK", "SPO-MK0030A_00005_100") == Clock(1, 2)
    assert clock_of("MK", "SPO-MK0045A_00005_100") == STATED
    assert clock_of("ME", "SPO-ME0008A_00005_100a") == Clock(2, 2)


def test_only_the_clocks_that_differ_are_listed() -> None:
    assert STATED not in COUNTRIES.values()
    for station, clock in STATIONS.items():
        assert clock != COUNTRIES[station[:2]]
