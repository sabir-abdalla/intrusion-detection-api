"""Download the NSL-KDD train/test splits used by this project.

The files are headerless CSV with 43 columns (41 features plus ``class`` and
``difficulty``).  Downloads are skipped when a non-empty local file already
exists; row counts are always validated.

Usage::

    python data/download_data.py
    python data/download_data.py --force
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

BASE_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"

#: Local file name -> URL.  ``+`` is percent-encoded as ``%2B``.
SOURCES: dict[str, str] = {
    "KDDTrain+.txt": BASE_URL + "KDDTrain%2B.txt",
    "KDDTest+.txt": BASE_URL + "KDDTest%2B.txt",
}

#: Expected number of data rows for each split.
EXPECTED_ROWS: dict[str, int] = {
    "KDDTrain+.txt": 125_973,
    "KDDTest+.txt": 22_544,
}

_CHUNK_SIZE = 1024 * 1024  # 1 MiB


def count_data_rows(path: str | Path) -> int:
    """Count non-blank lines in a dataset file."""
    with Path(path).open("r", encoding="utf-8", errors="replace") as handle:
        return sum(1 for line in handle if line.strip())


def validate_row_count(path: str | Path, expected: int) -> int:
    """Return the row count, raising ``ValueError`` when it does not match."""
    actual = count_data_rows(path)
    if actual != expected:
        raise ValueError(
            f"{Path(path).name} has {actual:,} data rows, expected {expected:,}; "
            "re-download it with --force."
        )
    return actual


def _download_file(url: str, destination: Path, expected_rows: int) -> None:
    """Stream ``url`` to ``destination`` and validate the row count."""
    partial = destination.with_name(destination.name + ".part")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "nsl-kdd-downloader/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response:
            total = int(response.headers.get("Content-Length") or 0)
            downloaded = 0
            last_decile = -1
            print(f"  downloading {url}")
            with partial.open("wb") as handle:
                while True:
                    chunk = response.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    handle.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        decile = downloaded * 10 // total
                        if decile != last_decile:
                            last_decile = decile
                            print(
                                f"  {destination.name}: {decile * 10:3d}% "
                                f"({downloaded / (1024 * 1024):.1f} MB)"
                            )
            if total and downloaded != total:
                raise ValueError(
                    f"Incomplete download for {destination.name}: "
                    f"got {downloaded} of {total} bytes."
                )
        partial.replace(destination)
        rows = validate_row_count(destination, expected_rows)
        print(f"  [ok] {destination.name}: {rows:,} rows")
    except Exception:
        partial.unlink(missing_ok=True)
        raise


def run(data_dir: str | Path = DEFAULT_DATA_DIR, force: bool = False) -> int:
    """Ensure both splits exist locally and have the expected row counts.

    Args:
        data_dir: Directory that holds ``KDDTrain+.txt`` and ``KDDTest+.txt``.
        force: Re-download files even when a non-empty local copy exists.

    Returns:
        Process exit code (``0`` on success).

    Raises:
        ValueError: If a local file has an unexpected row count.
        urllib.error.URLError: If a required download fails.
    """
    directory = Path(data_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    print(f"NSL-KDD data directory: {directory}")

    for name, url in SOURCES.items():
        destination = directory / name
        expected = EXPECTED_ROWS[name]

        if destination.is_file() and destination.stat().st_size > 0 and not force:
            rows = validate_row_count(destination, expected)
            print(f"  [skip] {name} already present ({rows:,} rows)")
            continue

        _download_file(url, destination, expected)

    print("All NSL-KDD files are present and validated.")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Download and validate the NSL-KDD train/test splits."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-download files even if a non-empty local copy exists",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"directory for the dataset files (default: {DEFAULT_DATA_DIR})",
    )
    args = parser.parse_args(argv)

    try:
        return run(data_dir=args.data_dir, force=args.force)
    except (ValueError, urllib.error.URLError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
