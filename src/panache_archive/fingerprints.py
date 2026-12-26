"""The public fingerprints of Panache's frozen calls (Panache's D211).

Each day Panache freezes, in the private dataset, what it calls for the coming days. The SHA-256
of each of these files is published here, in `track-record/fingerprints.csv`: it says nothing of
the calls, and shows later that a file is the one that existed when its line was committed.

Only a line of the exact form `calls-YYYY-MM-DD.npz,<64 hexadecimal digits>` is ever taken, so
that nothing else of a private file can reach the public list; and a line is never changed, as a
frozen file is not.
"""

import hashlib
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Final

HEADER: Final = "file,sha256"
LINE: Final = re.compile(r"(?P<name>calls-\d{4}-\d{2}-\d{2}\.npz),(?P<sha256>[0-9a-f]{64})")


def lines_of(folder: Path) -> list[str]:
    """The line of each frozen file of `folder`, the oldest run first."""
    return [
        f"{path.name},{hashlib.sha256(path.read_bytes()).hexdigest()}"
        for path in sorted(folder.glob("calls-*.npz"))
    ]


def add(listed: Path, lines: Iterable[str]) -> list[str]:
    """Add to the list the `lines` of the files it does not hold, and give their names. An error,
    and nothing written, if a line is not a fingerprint or not the one published for its file."""
    known = _read(listed)
    added = []
    for name, sha256 in map(_parsed, lines):
        if name not in known:
            known[name] = sha256
            added.append(name)
        elif known[name] != sha256:
            raise ValueError(f"{name} is not the file whose fingerprint was published")
    if added:
        text = "\n".join([HEADER, *(f"{name},{known[name]}" for name in sorted(known))])
        listed.write_text(text + "\n", encoding="utf-8", newline="\n")
    return added


def _read(listed: Path) -> dict[str, str]:
    header, *lines = listed.read_text(encoding="utf-8").splitlines()
    if header != HEADER:
        raise ValueError(f"{listed} does not start with {HEADER!r}")
    return dict(map(_parsed, lines))


def _parsed(line: str) -> tuple[str, str]:
    found = LINE.fullmatch(line)
    if found is None:
        raise ValueError("a line is not a frozen file's fingerprint")  # never said which
    return found["name"], found["sha256"]
