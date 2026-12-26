"""The big towns' maps on the public dataset (Panache's D241)."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from huggingface_hub.hf_api import RepoFile

from panache_archive import cli, mirror, public

TOWNS = "downscaled-towns-v2"
LIVE = "downscaled-towns-live-v1"


class FakeApi:
    """The public dataset's files, and the commits made to it."""

    def __init__(self) -> None:
        self.commits: list[tuple[str, list[str]]] = []

    def list_repo_tree(self, repo_id: str, *, path_in_repo: str, repo_type: str) -> list[object]:
        assert (repo_id, repo_type) == (mirror.REPO_ID, "dataset")
        path = f"{path_in_repo}/downscaled-ozone-fr001f-2025.days"
        return [RepoFile(path=path, size=3, oid="x")]  # type: ignore[no-untyped-call]

    def create_commit(
        self, repo_id: str, operations: Sequence[Any], *, commit_message: str, repo_type: str
    ) -> None:
        assert commit_message.removeprefix("Delete ").startswith((TOWNS, LIVE))
        assert repo_type == "dataset"
        self.commits.append((repo_id, [operation.path_in_repo for operation in operations]))


def _store(api: FakeApi) -> public.PublicStore:
    return public.PublicStore("token", api)  # type: ignore[arg-type]


def _written(folder: Path, *names: str) -> list[Path]:
    paths = [folder / name for name in names]
    for path in paths:
        path.write_bytes(b"map")
    return paths


def test_the_towns_maps_go_to_their_public_folder_in_one_commit(tmp_path: Path) -> None:
    api = FakeApi()
    paths = _written(tmp_path, "downscaled-pm10-fr001f-2025.days", "typical-pm10-fr001f-2025.days")

    _store(api).upload(TOWNS, paths)

    assert api.commits == [(mirror.REPO_ID, [f"{TOWNS}/{path.name}" for path in paths])]


def test_a_model_never_goes_public(tmp_path: Path) -> None:
    api = FakeApi()
    paths = _written(tmp_path, "downscaling-fine-pm10.lgb.txt", "a.days")

    with pytest.raises(PermissionError, match=r"downscaling-fine-pm10\.lgb\.txt stays private"):
        _store(api).upload(TOWNS, paths)
    assert api.commits == []


def test_no_other_folder_can_be_written(tmp_path: Path) -> None:
    api = FakeApi()

    with pytest.raises(PermissionError, match="cams-europe-v1"):
        _store(api).upload("cams-europe-v1", _written(tmp_path, "a.days"))
    assert api.commits == []


def test_the_cli_lists_and_uploads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    api = FakeApi()
    monkeypatch.setattr(cli, "_public_store", lambda: _store(api))
    paths = _written(tmp_path, "downscaled-pm10-fr001f-2025.days")

    assert cli.main(["public", "list", "--folder", TOWNS]) == 0
    assert cli.main(["public", "upload", "--folder", TOWNS, str(paths[0])]) == 0

    out = capsys.readouterr().out.splitlines()
    assert out == [
        "downscaled-ozone-fr001f-2025.days",
        f"1 files in the public dataset's {TOWNS}",
    ]
    assert len(api.commits) == 1


def test_the_cli_needs_a_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)

    with pytest.raises(SystemExit, match="HF_TOKEN is not set"):
        cli.main(["public", "list", "--folder", TOWNS])


def test_files_leave_a_folder_by_their_names_alone() -> None:
    api = FakeApi()
    old = "downscaled-pm10-forecast-2026-12-25-to-2026-12-28.towns"

    _store(api).delete(LIVE, [old])

    assert api.commits == [(mirror.REPO_ID, [f"{LIVE}/{old}"])]
    for folder, names in ((LIVE, None), (LIVE, []), ("cams-europe-v1", ["a.cells"])):
        with pytest.raises(PermissionError, match="nothing is deleted"):
            _store(api).delete(folder, names)
    assert len(api.commits) == 1


def test_the_cli_deletes_and_downloads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    api = FakeApi()
    monkeypatch.setattr(cli, "_public_store", lambda: _store(api))
    monkeypatch.setattr(public.PublicStore, "download", lambda *_a: [tmp_path / "a.towns"])

    assert cli.main(["public", "delete", "--folder", LIVE, "a.towns"]) == 0
    assert cli.main(["public", "download", "--folder", LIVE, "--dir", str(tmp_path)]) == 0

    assert capsys.readouterr().out.splitlines() == [
        f"1 files out of the public dataset's {LIVE}",
        f"1 files from the public dataset's {LIVE} in {tmp_path}",
    ]
