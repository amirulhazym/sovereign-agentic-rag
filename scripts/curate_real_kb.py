"""Reproducible downloader and optional API seeder for the 21 curated real public KB documents.

Reads `data/real_kb_manifest.json`, downloads every official public file into `data/real_kb/<collection>/`,
verifies SHA-256 digests into `data/real_kb/checksums.json`, and optionally uploads every document
into a running Sovereign Agentic RAG FastAPI backend.

Usage:
    python scripts/curate_real_kb.py
    python scripts/curate_real_kb.py --seed-api http://localhost:8000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import httpx


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _validate_binary_magic(content: bytes, fmt: str) -> None:
    """Reject HTML error pages disguised as binary documents (PDF/DOCX/XLSX/PNG/JPG)."""
    if fmt == "pdf" and not content.startswith(b"%PDF"):
        raise ValueError("Downloaded payload is not a valid PDF (missing %PDF header).")
    if fmt in {"docx", "xlsx"} and not content.startswith(b"PK\x03\x04"):
        raise ValueError(f"Downloaded payload is not a valid {fmt.upper()} archive.")
    if fmt == "png" and not content.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Downloaded payload is not a valid PNG image.")
    if fmt == "jpg" and not content.startswith(b"\xff\xd8\xff"):
        raise ValueError("Downloaded payload is not a valid JPEG image.")


def download_manifest(
    manifest_path: Path,
    output_dir: Path,
    *,
    force: bool = False,
    timeout_seconds: float = 45.0,
) -> dict[str, Any]:
    """Download all manifest documents idempotently and record SHA-256 checksums."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    checksums: dict[str, dict[str, Any]] = {}
    downloaded = 0
    skipped = 0
    failed: list[dict[str, str]] = []

    with httpx.Client(
        follow_redirects=True,
        timeout=timeout_seconds,
        headers={"User-Agent": "sovereign-agentic-rag-kb-curator/3.2"},
    ) as client:
        for entry in manifest["documents"]:
            col_dir = output_dir / entry["collection_id"]
            col_dir.mkdir(parents=True, exist_ok=True)
            dest = col_dir / entry["filename"]

            if dest.is_file() and dest.stat().st_size > 0 and not force:
                digest = hashlib.sha256(dest.read_bytes()).hexdigest()
                checksums[entry["id"]] = {
                    "collection_id": entry["collection_id"],
                    "filename": entry["filename"],
                    "bytes": dest.stat().st_size,
                    "sha256": digest,
                    "source_url": entry["source_url"],
                }
                skipped += 1
                continue

            try:
                resp = client.get(entry["source_url"])
                resp.raise_for_status()
                _validate_binary_magic(resp.content, entry["format"])
                dest.write_bytes(resp.content)
                digest = hashlib.sha256(resp.content).hexdigest()
                checksums[entry["id"]] = {
                    "collection_id": entry["collection_id"],
                    "filename": entry["filename"],
                    "bytes": len(resp.content),
                    "sha256": digest,
                    "source_url": entry["source_url"],
                }
                downloaded += 1
                print(f"[OK] {entry['collection_id']}/{entry['filename']} ({len(resp.content):,} bytes)")
            except Exception as exc:
                failed.append({"id": entry["id"], "url": entry["source_url"], "error": str(exc)})
                print(f"[FAIL] {entry['id']}: {exc}", file=sys.stderr)

    (output_dir / "checksums.json").write_text(
        json.dumps(checksums, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "total": len(manifest["documents"]),
        "downloaded": downloaded,
        "skipped": skipped,
        "failed": failed,
    }


def seed_into_api(manifest_path: Path, output_dir: Path, api_base_url: str) -> None:
    """Create collections and upload downloaded real KB files to a running FastAPI server."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = api_base_url.rstrip("/")

    with httpx.Client(timeout=120.0) as client:
        for col in manifest["collections"]:
            resp = client.post(
                f"{base}/api/v1/collections",
                json={
                    "id": col["id"],
                    "name": col["name"],
                    "description": col["description"],
                    "is_seeded": True,
                },
            )
            if resp.status_code in (200, 201):
                print(f"[COL] Created {col['id']}")
            elif resp.status_code == 409:
                print(f"[COL] Exists {col['id']}")
            else:
                resp.raise_for_status()

        for entry in manifest["documents"]:
            file_path = output_dir / entry["collection_id"] / entry["filename"]
            if not file_path.is_file():
                print(f"[SKIP] Missing local file {file_path}", file=sys.stderr)
                continue
            with file_path.open("rb") as fh:
                up = client.post(
                    f"{base}/api/v1/collections/{entry['collection_id']}/documents",
                    files={"file": (entry["filename"], fh)},
                )
            print(f"[UP {up.status_code}] {entry['collection_id']}/{entry['filename']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and optionally seed curated real KB.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=_repo_root() / "data" / "real_kb_manifest.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_repo_root() / "data" / "real_kb",
    )
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    parser.add_argument(
        "--seed-api",
        type=str,
        default="",
        help="Optional FastAPI base URL (e.g. http://localhost:8000) to upload downloaded files.",
    )
    args = parser.parse_args()

    summary = download_manifest(args.manifest, args.output_dir, force=args.force)
    print(
        f"Summary: total={summary['total']} downloaded={summary['downloaded']} "
        f"skipped={summary['skipped']} failed={len(summary['failed'])}"
    )
    if args.seed_api:
        seed_into_api(args.manifest, args.output_dir, args.seed_api)
    return 0 if not summary["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
