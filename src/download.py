"""Download raw Voyager 2 data.

Fetches the hourly merged magnetic field + plasma files for Voyager 2 from
NASA SPDF (one ``vy2_YYYY.asc`` file per year) plus the format description
``vy2mgd.txt``, and saves them untouched into ``data/raw/``.

Usage (from any folder)::

    python src/download.py                      # 1977-2024
    python src/download.py --start 2007 --end 2007
    python src/download.py --force              # re-download everything
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import requests

BASE_URL = "https://spdf.gsfc.nasa.gov/pub/data/voyager/voyager2/merged"
FORMAT_DOC = "vy2mgd.txt"

DEFAULT_START = 1977
DEFAULT_END = 2024

TIMEOUT = (10, 60)  # (connect, read) seconds
MAX_ATTEMPTS = 3
RETRY_WAIT = 2.0  # seconds; multiplied by the attempt number
CHUNK_SIZE = 1024 * 256

# src/download.py -> project root is two levels up, independent of the cwd.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def yearly_filename(year: int) -> str:
    """Return the remote/local file name for a given year."""
    return f"vy2_{year}.asc"


def is_downloaded(path: Path) -> bool:
    """True if ``path`` exists and is not empty."""
    return path.is_file() and path.stat().st_size > 0


def download_file(url: str, dest: Path) -> int:
    """Download ``url`` to ``dest`` atomically and return the size in bytes.

    The data is streamed into ``<dest>.part`` and renamed only when complete,
    so an interrupted download never leaves a truncated file under the final
    name. Network errors are retried up to ``MAX_ATTEMPTS`` times.

    Raises:
        requests.RequestException: if every attempt fails.
    """
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with requests.get(url, stream=True, timeout=TIMEOUT) as response:
                response.raise_for_status()
                with open(tmp, "wb") as fh:
                    for chunk in response.iter_content(CHUNK_SIZE):
                        fh.write(chunk)
            tmp.replace(dest)  # atomic on the same filesystem
            return dest.stat().st_size
        except requests.RequestException:
            tmp.unlink(missing_ok=True)
            if attempt == MAX_ATTEMPTS:
                raise
            time.sleep(RETRY_WAIT * attempt)
    raise AssertionError("unreachable")  # pragma: no cover


def fetch(name: str, force: bool = False) -> str:
    """Fetch one file into ``RAW_DIR`` and log the result.

    Returns:
        ``"downloaded"``, ``"skipped"`` or ``"failed"``.
    """
    dest = RAW_DIR / name
    if not force and is_downloaded(dest):
        print(f"[skipped]    {name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return "skipped"
    try:
        size = download_file(f"{BASE_URL}/{name}", dest)
    except requests.RequestException as exc:
        print(f"[failed]     {name}: {exc}")
        return "failed"
    print(f"[downloaded] {name} ({size / 1e6:.2f} MB)")
    return "downloaded"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--start", type=int, default=DEFAULT_START,
                        help=f"first year (default {DEFAULT_START})")
    parser.add_argument("--end", type=int, default=DEFAULT_END,
                        help=f"last year, inclusive (default {DEFAULT_END})")
    parser.add_argument("--force", action="store_true",
                        help="re-download files that already exist")
    args = parser.parse_args(argv)
    if args.start > args.end:
        parser.error("--start must be <= --end")
    return args


def main(argv: list[str] | None = None) -> int:
    """Download the format doc and all yearly files. Returns an exit code."""
    args = parse_args(argv)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    names = [FORMAT_DOC] + [yearly_filename(y) for y in range(args.start, args.end + 1)]
    counts = {"downloaded": 0, "skipped": 0, "failed": 0}
    for name in names:
        counts[fetch(name, force=args.force)] += 1

    print(f"\nDone: {counts['downloaded']} downloaded, "
          f"{counts['skipped']} skipped, {counts['failed']} failed "
          f"(out of {len(names)}).")
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
