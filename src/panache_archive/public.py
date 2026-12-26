"""What Panache computes and publishes: the big towns' maps at ~100 m (Panache's D241, D245).

The private dataset has no room for them, and Adrien chose the public one. They go straight to a
folder of `adrien4916/air_qual_indicators`, without a GitHub release: a file a pollutant, town and
year would pass the 1,000 assets a release holds. `Mirror` goes through GitHub's releases only, so
it leaves the folder alone.

Only the folders of `FOLDERS` can be written, and never a model.
"""

from collections.abc import Callable, Sequence
from pathlib import Path
from time import sleep as pause
from typing import Final

from panache_archive import mirror, private

FOLDERS: Final = frozenset({"downscaled-towns-v2", "downscaled-towns-live-v1"})
"""The past years' maps, and the present's, which come and go twice a day."""


class PublicStore(private.PrivateStore):
    """The public dataset, by folder, for what Panache computes and publishes."""

    def __init__(self, token: str, api: private.Api | None = None) -> None:
        super().__init__(token, mirror.REPO_ID, api)

    def upload(
        self, folder: str, paths: Sequence[Path], *, sleep: Callable[[float], None] = pause
    ) -> None:
        """`paths` into `folder`, in one commit: a `PermissionError` for another folder, or a
        model."""
        refused = [path.name for path in paths if private.is_private(folder, path.name)]
        if folder not in FOLDERS or refused:
            raise PermissionError(f"{folder}: {', '.join(refused) or 'this folder'} stays private")
        super().upload(folder, paths, sleep=sleep)

    def delete(
        self,
        folder: str,
        names: Sequence[str] | None = None,
        *,
        sleep: Callable[[float], None] = pause,
    ) -> None:
        """`names` out of `folder`, in one commit. A folder never goes whole, nor another's
        files."""
        if folder not in FOLDERS or not names:
            raise PermissionError(f"{folder}: nothing is deleted without its folder and names")
        super().delete(folder, names, sleep=sleep)

    def _create(self) -> None:
        """The public dataset exists: nothing to create, nothing to check."""
