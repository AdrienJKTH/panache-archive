"""The Hugging Face mirror of the whole domain's release (Panache's D66).

Panache reads the whole domain's assets from GitHub's release `cams-europe-v1`, and from their
mirror on Hugging Face when GitHub fails: the public dataset `adrien4916/air_qual_indicators`,
folder `cams-europe-v1`. The `Mirror` workflow keeps the folder equal to the release:
- an asset missing from the mirror, or of another size or SHA-256, is uploaded again; a small
  file outside LFS has no SHA-256 on Hugging Face, so it is downloaded and compared by its git
  blob id (a pointer such as `maps-live-v1/live.json` keeps its size from run to run);
- a file the release no longer holds (an interim year replaced by its validated twin) is deleted;
- the dataset card (`README.md`) follows `docs/hugging-face-card.md`;
- the parts of a year being built (`downscaled-<pollutant>-<year>-part<k>.days`, Panache's D79)
  stay out: they live an hour or three, until the year they make is published;
- so do the models (`*.lgb.txt`), which a release may still hold: they belong to the private
  dataset (`panache_archive.private`), and are deleted from the mirror if one got there.
A download that GitHub answers with a server error, or that is cut, is tried again.
Assets go in batches of at most `BATCH_BYTES`, one commit each, so that a runner's disk holds one
batch at a time.
"""

import hashlib
import json
import logging
import re
import shutil
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Protocol

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
from huggingface_hub.hf_api import RepoFile

from panache_archive import private, web

REPO_ID: Final = "adrien4916/air_qual_indicators"
FOLDER: Final = "cams-europe-v1"
"""The first release mirrored; each release has a folder of its name (`era5-europe-v1`)."""
CARD: Final = "README.md"
BATCH_BYTES: Final = 4_000_000_000
"""What a batch downloads at most: ~10 assets, well within a runner's disk."""
TRANSIENT: Final = re.compile(r"-part\d+\.days$")
"""The assets a build publishes for a while, never mirrored."""

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Asset:
    """A file on either side: its name, size, and SHA-256 when known."""

    name: str
    size: int
    sha256: str | None = None
    url: str = ""
    """Where GitHub serves it (release assets only)."""
    blob_id: str | None = None
    """The git blob id of a mirrored file kept outside LFS (it has no SHA-256 there)."""


@dataclass(frozen=True, slots=True)
class Plan:
    upload: tuple[Asset, ...]
    delete: tuple[str, ...]
    card: bool
    """Whether the dataset card must be written."""

    @property
    def empty(self) -> bool:
        return not (self.upload or self.delete or self.card)


class Hub(Protocol):
    """What the mirror needs of Hugging Face (`HubApi`, or a fake)."""

    def files(self, folder: str) -> tuple[list[Asset], str | None]:
        """The folder's files, and the card's git blob id (`None` without a card)."""
        ...

    def commit(
        self, uploads: Mapping[str, Path | bytes], deletes: Sequence[str], message: str
    ) -> None:
        """One commit adding (by path in the repository) and deleting files."""
        ...


Download = Callable[[Asset, Path], None]
"""Fetches a release asset into a file."""


def release_assets(listing: Iterable[Mapping[str, Any]]) -> list[Asset]:
    """Every asset of the release, from GitHub's JSON (`name`, `size`, `digest`, and
    `browser_download_url`): its data, models and notes alike."""
    assets = []
    for entry in listing:
        name = str(entry["name"])
        digest = entry.get("digest") or ""
        sha256 = digest.removeprefix("sha256:") if digest.startswith("sha256:") else None
        assets.append(
            Asset(name, int(entry["size"]), sha256, str(entry.get("browser_download_url", "")))
        )
    return assets


def plan(
    release: Sequence[Asset], mirrored: Sequence[Asset], card: bytes, card_blob: str | None
) -> Plan:
    """What to upload and delete so that the mirror holds exactly the release, and its card;
    the release's `TRANSIENT` and private assets left out."""
    release = [
        a for a in release if not TRANSIENT.search(a.name) and not private.is_private("", a.name)
    ]
    there = {a.name: a for a in mirrored}
    upload = tuple(
        asset
        for asset in sorted(release, key=lambda a: a.name)
        if asset.name not in there or not _same(asset, there[asset.name])
    )
    names = {a.name for a in release}
    delete = tuple(sorted(name for name in there if name not in names))
    return Plan(upload=upload, delete=delete, card=git_blob_id(card) != card_blob)


def batches(assets: Sequence[Asset], limit: int = BATCH_BYTES) -> list[list[Asset]]:
    """Consecutive groups of assets, each of at most `limit` bytes (or one larger asset)."""
    groups: list[list[Asset]] = []
    size = 0
    for asset in assets:
        if not groups or size + asset.size > limit:
            groups.append([])
            size = 0
        groups[-1].append(asset)
        size += asset.size
    return groups


def sync(
    hub: Hub,
    release: Sequence[Asset],
    card: bytes,
    workdir: Path,
    download: Download,
    folder: str = FOLDER,
) -> Plan:
    """Bring the mirror's `folder` in line with `release`, and its card; returns what was done.
    A release without any asset never empties a folder that holds some: it is a list GitHub did
    not give, not a release that dropped everything (on 2026-12-26 it emptied the whole mirror)."""
    mirrored, card_blob = hub.files(folder)
    if mirrored and not release:
        raise ValueError(
            f"the release lists no asset and the mirror's {folder} holds {len(mirrored)}: "
            "nothing is deleted"
        )
    todo = plan(release, mirrored, card, card_blob)
    workdir.mkdir(parents=True, exist_ok=True)
    todo = replace(todo, upload=_changed(todo.upload, mirrored, workdir, download))
    if todo.card or todo.delete:
        hub.commit(
            {CARD: card} if todo.card else {},
            [f"{folder}/{name}" for name in todo.delete],
            f"Mirror {folder}: the card, and {len(todo.delete)} assets the release dropped",
        )
    for group in batches(todo.upload):
        paths: dict[str, Path | bytes] = {}
        for asset in group:
            target = workdir / asset.name
            download(asset, target)
            if asset.sha256 is not None and sha256(target) != asset.sha256:
                raise ValueError(f"{asset.name} was not downloaded whole")
            paths[f"{folder}/{asset.name}"] = target
        hub.commit(paths, [], f"Mirror {folder}: {', '.join(a.name for a in group)}")
        for path in paths.values():
            if isinstance(path, Path):
                path.unlink()
        logger.info("mirrored %d assets", len(group))
    return todo


def git_blob_id(content: bytes) -> str:
    """The git blob id of a file, as Hugging Face lists files that are not in LFS."""
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


def download_asset(
    asset: Asset, target: Path, *, sleep: Callable[[float], None] = time.sleep
) -> None:
    """Stream a release asset to `target` (GitHub redirects to its storage). A server error
    (5xx), a lost connection or a timeout is tried again, from the start, as `web.read` does."""
    for attempt in range(1, web.ATTEMPTS + 1):
        try:
            with (
                urllib.request.urlopen(asset.url, timeout=web.TIMEOUT_SECONDS) as answer,
                target.open("wb") as out,
            ):
                shutil.copyfileobj(answer, out, length=1 << 20)
            return
        except urllib.error.HTTPError as error:
            if error.code < 500 or attempt == web.ATTEMPTS:
                raise
            reason = f"HTTP {error.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if attempt == web.ATTEMPTS:
                raise
            reason = str(error)
        wait = web.FIRST_WAIT_SECONDS * 2 ** (attempt - 1)
        logger.warning("%s: %s, again in %.0f s", asset.name, reason, wait)
        sleep(wait)


class HubApi:
    """The mirror's dataset through `huggingface_hub`."""

    def __init__(self, token: str, repo_id: str = REPO_ID) -> None:
        self._api = HfApi(token=token)
        self._repo_id = repo_id

    def files(self, folder: str) -> tuple[list[Asset], str | None]:
        entries = list(self._api.list_repo_tree(self._repo_id, repo_type="dataset", recursive=True))
        files = [e for e in entries if isinstance(e, RepoFile)]
        mirrored = [
            Asset(
                e.path.removeprefix(f"{folder}/"),
                e.size,
                e.lfs.sha256 if e.lfs else None,
                blob_id=None if e.lfs else e.blob_id,
            )
            for e in files
            if e.path.startswith(f"{folder}/")
        ]
        card = next((e.blob_id for e in files if e.path == CARD), None)
        return mirrored, card

    def commit(
        self, uploads: Mapping[str, Path | bytes], deletes: Sequence[str], message: str
    ) -> None:
        operations: list[CommitOperationAdd | CommitOperationDelete] = [
            CommitOperationAdd(
                path_in_repo=path,
                path_or_fileobj=content if isinstance(content, bytes) else str(content),
            )
            for path, content in uploads.items()
        ]
        operations += [CommitOperationDelete(path_in_repo=path) for path in deletes]
        self._api.create_commit(
            self._repo_id, operations, commit_message=message, repo_type="dataset"
        )


def _changed(
    candidates: Sequence[Asset], mirrored: Sequence[Asset], workdir: Path, download: Download
) -> tuple[Asset, ...]:
    """The candidates that really differ: a small file outside LFS, of the mirror's size, is
    downloaded and compared with the mirror's blob id."""
    there = {a.name: a for a in mirrored}
    changed = []
    for asset in candidates:
        twin = there.get(asset.name)
        if twin is not None and twin.blob_id is not None and twin.size == asset.size:
            target = workdir / asset.name
            download(asset, target)
            same = git_blob_id(target.read_bytes()) == twin.blob_id
            target.unlink()
            if same:
                continue
        changed.append(asset)
    return tuple(changed)


def _same(asset: Asset, mirrored: Asset) -> bool:
    if asset.size != mirrored.size:
        return False
    if mirrored.blob_id is not None:
        return False  # its content decides, see `_changed`
    return asset.sha256 is None or mirrored.sha256 is None or asset.sha256 == mirrored.sha256


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_release(path: Path) -> list[Asset]:
    """The release's assets from the JSON the workflow saved (`gh api .../releases/tags/...`)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return release_assets(data.get("assets", []) if isinstance(data, dict) else data)
