"""Fetch or verify the seven optional SpaceNet 7 monthly mosaics for Figure 1.

Run "python revision/seven/tools/imagery.py fetch" to download missing GeoTIFFs.
Use "verify" to check local files entirely offline. Add --include-boundaries
for the Census Bureau 2018 state ZIP used by Figure 1. Existing files are
verified in place. Figure S1 does not require these external resources.
Only the Python standard library is required.
"""

import argparse
import csv
import hashlib
from pathlib import Path
import re
import struct
import sys
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "metadata" / "imagery.csv"
BASE_URL = "https://spacenet-dataset.s3.amazonaws.com/spacenet/SN7_buildings/train"
BOUNDARY = "cb_2018_us_state_20m.zip"
BOUNDARY_URL = "https://www2.census.gov/geo/tiger/GENZ2018/shp/" + BOUNDARY
BOUNDARY_SHA256 = "95902e4cda23f5f403e576d1bcd0e54a0f453d9b81893b080f4c15029302e348"


def boundary_bytes(path, fetch=False):
    """Verify the 1:20,000,000 state file and optionally fetch a missing copy."""
    download = fetch and not path.exists()
    if download:
        with urlopen(BOUNDARY_URL, timeout=60) as response:
            data = response.read(191219)
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != BOUNDARY_SHA256:
        raise ValueError(f"Unexpected Census SHA-256 for {path}")
    if download:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    return data


def read_manifest():
    with MANIFEST.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for key in ("site_slug", "scene", "filename"):
        if len(rows) != 7 or len({row[key] for row in rows}) != 7:
            raise ValueError(f"Expected seven distinct values for {key}")
    for row in rows:
        scene = row["scene"]
        month = row["reference_month"]
        name = f"global_monthly_{month.replace('-', '_')}_mosaic_{scene}.tif"
        if not (
            re.fullmatch(r"L15-[0-9]{4}E-[0-9]{4}N_[0-9]{4}_[0-9]{4}_13", scene)
            and month in ("2019-12", "2020-01")
            and row["filename"] == name
            and row["url"] == f"{BASE_URL}/{scene}/images/{name}"
            and re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
            and 0 < int(row["bytes"]) < 8 * 1024 * 1024
            and int(row["width"]) > 0 and int(row["height"]) > 0
        ):
            raise ValueError(f"Invalid imagery manifest entry for {row['site_slug']}")
    return rows


def dimensions(data):
    """Read the width and height tags from the first classic TIFF directory."""
    order = {b"II": "<", b"MM": ">"}.get(data[:2])
    if order is None or struct.unpack_from(order + "H", data, 2)[0] != 42:
        raise ValueError("Expected a classic TIFF header")
    offset = struct.unpack_from(order + "I", data, 4)[0]
    entries = struct.unpack_from(order + "H", data, offset)[0]
    values = {}
    for index in range(entries):
        start = offset + 2 + index * 12
        tag, kind, count = struct.unpack_from(order + "HHI", data, start)
        if tag in (256, 257) and count == 1 and kind in (3, 4):
            fmt = "H" if kind == 3 else "I"
            values[tag] = struct.unpack_from(order + fmt, data, start + 8)[0]
    if 256 not in values or 257 not in values:
        raise ValueError("Missing TIFF width or height")
    return values[256], values[257]


def verify(data, row):
    if len(data) != int(row["bytes"]):
        raise ValueError(f"Expected {row['bytes']} bytes, received {len(data)}")
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError("SHA-256 mismatch")
    expected = int(row["width"]), int(row["height"])
    actual = dimensions(data)
    if actual != expected:
        raise ValueError(f"Expected dimensions {expected}, found {actual}")


def process(row, directory, fetch):
    target = directory / row["filename"]
    limit = int(row["bytes"]) + 1
    if not fetch or target.exists():
        with target.open("rb") as stream:
            verify(stream.read(limit), row)
        return "Verified"
    with urlopen(row["url"], timeout=60) as response:
        data = response.read(limit)
    verify(data, row)
    directory.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(data)
    return "Downloaded and verified"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("verify", "fetch"),
                        help="verify offline or fetch missing files and verify all seven")
    parser.add_argument("--directory", type=Path, default=Path("imagery"),
                        help="asset directory (default: imagery/ under the working directory)")
    parser.add_argument("--include-boundaries", action="store_true",
                        help=f"also fetch or verify {BOUNDARY} in the same directory")
    args = parser.parse_args()
    try:
        rows = read_manifest()
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        parser.error(f"Cannot read {MANIFEST}: {error}")
    failures = 0
    for row in rows:
        try:
            status = process(row, args.directory, args.command == "fetch")
            print(f"{status} {row['filename']} ({row['width']} x {row['height']})")
        except (OSError, ValueError, struct.error) as error:
            print(f"{row['site_slug']}: {error}", file=sys.stderr)
            failures += 1
    print(f"{len(rows) - failures}/{len(rows)} mosaics verified.")
    if args.include_boundaries:
        try:
            boundary_bytes(args.directory / BOUNDARY, args.command == "fetch")
            print(f"Verified {BOUNDARY}")
        except (OSError, ValueError) as error:
            print(f"{BOUNDARY}: {error}", file=sys.stderr)
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
