import hashlib
from pathlib import Path

import pytest

from panache_archive import cli, fingerprints

ONE, OTHER = "a" * 64, "b" * 64


@pytest.fixture
def listed(tmp_path: Path) -> Path:
    path = tmp_path / "fingerprints.csv"
    path.write_text(f"file,sha256\ncalls-2026-12-25.npz,{ONE}\n", encoding="utf-8")
    return path


def test_each_frozen_file_has_its_line(tmp_path: Path) -> None:
    (tmp_path / "calls-2026-12-26.npz").write_bytes(b"later")
    (tmp_path / "calls-2026-12-25.npz").write_bytes(b"calls")
    (tmp_path / "signs-v2-2026-12-25.npz").write_bytes(b"grades")

    assert fingerprints.lines_of(tmp_path) == [
        f"calls-2026-12-25.npz,{hashlib.sha256(b'calls').hexdigest()}",
        f"calls-2026-12-26.npz,{hashlib.sha256(b'later').hexdigest()}",
    ]


def test_a_new_file_is_added_and_a_published_one_is_left(listed: Path) -> None:
    lines = [f"calls-2026-12-27.npz,{OTHER}", f"calls-2026-12-25.npz,{ONE}"]

    assert fingerprints.add(listed, lines) == ["calls-2026-12-27.npz"]
    assert fingerprints.add(listed, lines) == []

    assert listed.read_text(encoding="utf-8") == (
        f"file,sha256\ncalls-2026-12-25.npz,{ONE}\ncalls-2026-12-27.npz,{OTHER}\n"
    )


def test_a_file_that_changed_since_is_an_error(listed: Path) -> None:
    before = listed.read_bytes()

    with pytest.raises(ValueError, match=r"calls-2026-12-25\.npz is not the file"):
        fingerprints.add(listed, [f"calls-2026-12-27.npz,{OTHER}", f"calls-2026-12-25.npz,{OTHER}"])

    assert listed.read_bytes() == before


@pytest.mark.parametrize(
    "line",
    [
        "calls-2026-12-27.npz,dust over Spain",
        f"calls-2026-12-27.npz,{ONE},dust",
        f"track-record.md,{ONE}",
        f"calls-2026-12-27.npz,{ONE.upper()}",
        "",
    ],
)
def test_nothing_but_a_fingerprint_is_published_nor_repeated(listed: Path, line: str) -> None:
    before = listed.read_bytes()

    with pytest.raises(ValueError, match="not a frozen file's fingerprint") as error:
        fingerprints.add(listed, [line])

    assert "dust" not in str(error.value)
    assert listed.read_bytes() == before


def test_a_list_without_its_header_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "fingerprints.csv"
    path.write_text(f"calls-2026-12-25.npz,{ONE}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="does not start with"):
        fingerprints.add(path, [])


def test_the_commands_hand_the_lines_from_one_job_to_the_next(
    listed: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "calls-2026-12-26.npz").write_bytes(b"calls")

    assert cli.main(["fingerprints", "print", "--dir", str(tmp_path)]) == 0
    monkeypatch.setenv("FINGERPRINTS", capsys.readouterr().out)
    assert cli.main(["fingerprints", "add", "--list", str(listed)]) == 0

    assert capsys.readouterr().out == "calls-2026-12-26.npz\n"
    assert len(listed.read_text(encoding="utf-8").splitlines()) == 3


def test_the_published_list_is_sound() -> None:
    listed = Path(__file__).parents[1] / "track-record" / "fingerprints.csv"

    assert fingerprints.add(listed, []) == []
