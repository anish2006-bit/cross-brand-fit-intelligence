"""Reproducible download and validation for real ModCloth and Rent the Runway datasets."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import requests

from fit_intel.config import PROJECT_ROOT

DATASET_SOURCES: dict[str, dict[str, Any]] = {
    "modcloth": {
        "url": "https://mcauleylab.ucsd.edu/public_datasets/data/modcloth/modcloth_final_data.json.gz",
        "filename": "modcloth_final_data.json.gz",
        "expected_min_rows": 80000,
        "description": "UCSD McAuley Lab ModCloth clothing fit dataset (~82,790 records).",
        "source_page": "https://cseweb.ucsd.edu/~jmcauley/datasets.html#clothing_fit",
        "license_note": "Public academic research dataset; respect original UCSD McAuley Lab terms. Do not redistribute raw data in repo.",
    },
    "renttherunway": {
        "url": "https://mcauleylab.ucsd.edu/public_datasets/data/renttherunway/renttherunway_final_data.json.gz",
        "filename": "renttherunway_final_data.json.gz",
        "expected_min_rows": 180000,
        "description": "UCSD McAuley Lab Rent the Runway clothing fit dataset (~192,544 records).",
        "source_page": "https://cseweb.ucsd.edu/~jmcauley/datasets.html#clothing_fit",
        "license_note": "Public academic research dataset; respect original UCSD McAuley Lab terms. Do not redistribute raw data in repo.",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_json_gz(path: Path, sample_size: int = 3) -> dict[str, Any]:
    count = 0
    invalid_lines = 0
    all_keys: set[str] = set()
    samples: list[dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                invalid_lines += 1
                continue
            count += 1
            all_keys.update(obj.keys())
            if len(samples) < sample_size:
                samples.append(obj)
    return {
        "record_count": count,
        "invalid_lines": invalid_lines,
        "schema_keys": sorted(all_keys),
        "sample_records": samples,
    }


def download_file(url: str, dest: Path, force: bool = False, timeout: int = 120) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"[SKIP] {dest.name} already exists ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest

    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    print(f"[DOWNLOAD] {url} -> {dest}")
    headers = {"User-Agent": "cross-brand-fit-intelligence/0.1 (academic research project)"}
    with requests.get(url, stream=True, timeout=timeout, headers=headers) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        with tmp_dest.open("wb") as out:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    out.write(chunk)
                    downloaded += len(chunk)
        if total and downloaded != total:
            raise RuntimeError(f"Incomplete download for {dest.name}: {downloaded}/{total} bytes")
    tmp_dest.replace(dest)
    print(f"[OK] Saved {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
    return dest


def acquire_datasets(datasets: list[str], raw_dir: Path | None = None, force: bool = False) -> dict[str, Any]:
    raw_dir = raw_dir or (PROJECT_ROOT / "data" / "raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {}

    for name in datasets:
        if name not in DATASET_SOURCES:
            raise ValueError(f"Unknown dataset '{name}'. Valid choices: {list(DATASET_SOURCES)}")
        info = DATASET_SOURCES[name]
        dest = raw_dir / info["filename"]
        try:
            download_file(info["url"], dest, force=force)
            stats = inspect_json_gz(dest)
            if stats["record_count"] < info["expected_min_rows"]:
                raise RuntimeError(
                    f"Dataset {name} has only {stats['record_count']} records "
                    f"(expected >= {info['expected_min_rows']})"
                )
            manifest[name] = {
                "file": info["filename"],
                "size_bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
                "url": info["url"],
                "source_page": info["source_page"],
                "license_note": info["license_note"],
                **stats,
            }
            print(
                f"[VALIDATED] {name}: {stats['record_count']:,} records, "
                f"{stats['invalid_lines']} invalid lines, {len(stats['schema_keys'])} fields"
            )
            print(f"  Schema: {stats['schema_keys']}")
        except Exception as exc:
            manifest[name] = {
                "file": info["filename"],
                "url": info["url"],
                "error": type(exc).__name__,
                "status": "failed",
            }
            print(f"[ERROR] {name}: {type(exc).__name__}")

    manifest_path = raw_dir / "download_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[MANIFEST] Wrote {manifest_path}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and validate clothing fit datasets.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["modcloth", "renttherunway"],
        choices=list(DATASET_SOURCES.keys()),
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    acquire_datasets(args.datasets, force=args.force)


if __name__ == "__main__":
    main()
