# Fingerprints of Panache's frozen calls

Each day, Panache freezes in a private file what it calls for the coming days, before they happen. [`fingerprints.csv`](fingerprints.csv) holds the SHA-256 of each of these files, one line a file, named after the day of the forecast it was made from.

- **A fingerprint says nothing of the calls.** The files are private.
- **What it shows**: a file whose SHA-256 is on a line existed when that line was committed, and has not changed since. Whoever is given the file can check it with `sha256sum`.
- **The date is the commit's, not the one in the file's name.** The first lines, 23 to 26 December 2026, were all published on the 26th or after.
- **A line is never changed or removed.** The [`Track record`](../.github/workflows/track-record.yml) workflow adds them, and stops if a file no longer has the fingerprint published for it.
