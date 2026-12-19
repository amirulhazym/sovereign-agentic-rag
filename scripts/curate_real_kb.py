"""Reproducible downloader and authenticated API seeder for the curated real public KB.

Reads `data/real_kb_manifest.json`, downloads every official public file into
`data/real_kb/<collection>/`, verifies SHA-256 digests into `data/real_kb/checksums.json`,
and optionally uploads and polls every document into a running Sovereign Agentic RAG
FastAPI backend (supporting both local unauthenticated mode and protected public demo mode).

Usage:
    python scripts/curate_real_kb.py
    python scripts/curate_real_kb.py --seed-api http://localhost:8000
    python scripts/curate_real_kb.py --skip-download --seed-api https://example.altare.app \\
        --studio-pin-env STUDIO_DEV_PIN
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import sys
import time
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
                print(
                    f"[OK] {entry['collection_id']}/{entry['filename']} "
                    f"({len(resp.content):,} bytes)"
                )
            except (httpx.HTTPError, OSError, ValueError) as exc:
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


def _resolve_auth_headers(
    client: httpx.Client,
    base: str,
    *,
    auth_token: str = "",
    studio_pin: str = "",
) -> dict[str, str]:
    """Build Authorization Bearer header from an existing token or Studio PIN exchange."""
    cleaned_token = auth_token.strip()
    if cleaned_token:
        return {"Authorization": f"Bearer {cleaned_token}"}
    cleaned_pin = studio_pin.strip()
    if not cleaned_pin:
        return {}
    resp = client.post(f"{base}/api/v1/studio/verify-pin", json={"pin": cleaned_pin})
    if resp.status_code != 200:
        raise PermissionError(
            f"Studio PIN verification failed with HTTP {resp.status_code}."
        )
    data = resp.json()
    if not data.get("authorized"):
        raise PermissionError("Studio PIN rejected by target backend (unauthorized).")
    issued = str(data.get("auth_token") or "").strip()
    if not issued:
        return {}
    return {"Authorization": f"Bearer {issued}"}


def _poll_document_status(
    client: httpx.Client,
    base: str,
    doc_id: str,
    headers: dict[str, str],
    *,
    timeout_seconds: float,
    poll_interval: float = 0.5,
) -> tuple[str, str]:
    """Poll GET /api/v1/documents/{doc_id}/status until READY or FAILED."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() <= deadline:
        resp = client.get(f"{base}/api/v1/documents/{doc_id}/status", headers=headers)
        if resp.status_code != 200:
            return "ERROR", f"HTTP {resp.status_code}"
        body = resp.json()
        doc_status = str(body.get("status") or "").upper()
        if doc_status == "READY":
            return "READY", ""
        if doc_status == "FAILED":
            return "FAILED", str(body.get("error_message") or "Ingestion failed")
        time.sleep(poll_interval)
    return "TIMEOUT", f"Timed out after {timeout_seconds:.0f}s"


def seed_into_api(
    manifest_path: Path,
    output_dir: Path,
    api_base_url: str,
    *,
    auth_token: str = "",
    studio_pin: str = "",
    poll_timeout_seconds: float = 120.0,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Create collections, upload real KB files, poll indexing, and verify collection counts."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = api_base_url.rstrip("/")
    summary: dict[str, Any] = {
        "collections_created": 0,
        "collections_existing": 0,
        "uploaded": 0,
        "deduplicated": 0,
        "ready": 0,
        "missing_files": [],
        "failed": [],
        "auth_error": "",
    }

    with httpx.Client(timeout=120.0, transport=transport) as client:
        try:
            headers = _resolve_auth_headers(
                client,
                base,
                auth_token=auth_token,
                studio_pin=studio_pin,
            )
        except PermissionError as exc:
            summary["auth_error"] = str(exc)
            print(f"[AUTH FAIL] {exc}", file=sys.stderr)
            return summary

        for col in manifest["collections"]:
            resp = client.post(
                f"{base}/api/v1/collections",
                json={
                    "id": col["id"],
                    "name": col["name"],
                    "description": col["description"],
                    "is_seeded": True,
                },
                headers=headers,
            )
            if resp.status_code in (200, 201):
                summary["collections_created"] += 1
                print(f"[COL] Created {col['id']}")
            elif resp.status_code == 409:
                summary["collections_existing"] += 1
                print(f"[COL] Exists {col['id']}")
            elif resp.status_code in (401, 403):
                msg = (
                    f"Unauthorized ({resp.status_code}) creating collection '{col['id']}'. "
                    "Provide --studio-pin-env, --auth-token-env, or --prompt-pin."
                )
                summary["auth_error"] = msg
                print(f"[AUTH FAIL] {msg}", file=sys.stderr)
                return summary
            else:
                summary["failed"].append(
                    {"id": col["id"], "error": f"Collection create HTTP {resp.status_code}"}
                )
                print(f"[FAIL] Collection {col['id']}: HTTP {resp.status_code}", file=sys.stderr)
                return summary

        for entry in manifest["documents"]:
            file_path = output_dir / entry["collection_id"] / entry["filename"]
            if not file_path.is_file():
                summary["missing_files"].append(f"{entry['collection_id']}/{entry['filename']}")
                print(f"[SKIP] Missing local file {file_path}", file=sys.stderr)
                continue

            with file_path.open("rb") as fh:
                up = client.post(
                    f"{base}/api/v1/collections/{entry['collection_id']}/documents",
                    files={"file": (entry["filename"], fh)},
                    headers=headers,
                )

            if up.status_code in (401, 403):
                msg = (
                    f"Unauthorized ({up.status_code}) uploading {entry['filename']}. "
                    "Verify Studio Admin credentials."
                )
                summary["auth_error"] = msg
                print(f"[AUTH FAIL] {msg}", file=sys.stderr)
                return summary

            if up.status_code not in (200, 202):
                summary["failed"].append(
                    {"id": entry["id"], "error": f"Upload HTTP {up.status_code}"}
                )
                print(
                    f"[FAIL {up.status_code}] {entry['collection_id']}/{entry['filename']}",
                    file=sys.stderr,
                )
                continue

            payload = up.json()
            deduplicated = bool(payload.get("deduplicated"))
            doc_info = payload.get("document") if isinstance(payload, dict) else {}
            doc_id = str((doc_info or {}).get("doc_id") or "")
            if deduplicated:
                summary["deduplicated"] += 1
                print(f"[DEDUP] {entry['collection_id']}/{entry['filename']} ({doc_id})")
                continue

            summary["uploaded"] += 1
            if doc_id:
                final_status, err_msg = _poll_document_status(
                    client,
                    base,
                    doc_id,
                    headers,
                    timeout_seconds=poll_timeout_seconds,
                )
                if final_status == "READY":
                    summary["ready"] += 1
                    print(f"[READY] {entry['collection_id']}/{entry['filename']} ({doc_id})")
                else:
                    summary["failed"].append(
                        {"id": entry["id"], "error": f"{final_status}: {err_msg}"}
                    )
                    print(
                        f"[{final_status}] {entry['collection_id']}/{entry['filename']}: {err_msg}",
                        file=sys.stderr,
                    )
            else:
                summary["failed"].append({"id": entry["id"], "error": "Missing doc_id in response"})

        col_list = client.get(f"{base}/api/v1/collections", headers=headers)
        if col_list.status_code == 200:
            counts = {
                c.get("id"): c.get("document_count", 0)
                for c in col_list.json()
                if isinstance(c, dict)
            }
            summary["collection_counts"] = counts
            print(f"[VERIFY] Collection document counts: {counts}")

    return summary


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
        "--skip-download",
        action="store_true",
        help="Skip downloading from source URLs and seed existing files in --output-dir.",
    )
    parser.add_argument(
        "--seed-api",
        type=str,
        default="",
        help="Optional FastAPI base URL (e.g. http://localhost:8000) to upload downloaded files.",
    )
    parser.add_argument(
        "--auth-token-env",
        type=str,
        default="",
        help="Name of environment variable containing a pre-issued Studio Bearer token.",
    )
    parser.add_argument(
        "--studio-pin-env",
        type=str,
        default="",
        help="Name of environment variable containing STUDIO_DEV_PIN (never echoed).",
    )
    parser.add_argument(
        "--prompt-pin",
        action="store_true",
        help="Interactively prompt for STUDIO_DEV_PIN via getpass without echoing.",
    )
    parser.add_argument(
        "--poll-timeout-seconds",
        type=float,
        default=120.0,
        help="Max seconds to wait for each uploaded document to reach READY.",
    )
    args = parser.parse_args()

    dl_failed = False
    if not args.skip_download:
        summary = download_manifest(args.manifest, args.output_dir, force=args.force)
        print(
            f"Download summary: total={summary['total']} downloaded={summary['downloaded']} "
            f"skipped={summary['skipped']} failed={len(summary['failed'])}"
        )
        dl_failed = bool(summary["failed"])

    seed_failed = False
    if args.seed_api:
        auth_token = os.environ.get(args.auth_token_env, "") if args.auth_token_env else ""
        studio_pin = os.environ.get(args.studio_pin_env, "") if args.studio_pin_env else ""
        if args.prompt_pin and not auth_token and not studio_pin:
            studio_pin = getpass.getpass("Enter Studio Admin PIN: ")
        if args.auth_token_env and not auth_token:
            print(
                f"[WARN] Environment variable '{args.auth_token_env}' is empty or unset.",
                file=sys.stderr,
            )
        if args.studio_pin_env and not studio_pin:
            print(
                f"[WARN] Environment variable '{args.studio_pin_env}' is empty or unset.",
                file=sys.stderr,
            )
        seed_summary = seed_into_api(
            args.manifest,
            args.output_dir,
            args.seed_api,
            auth_token=auth_token,
            studio_pin=studio_pin,
            poll_timeout_seconds=args.poll_timeout_seconds,
        )
        print(
            f"Seed summary: uploaded={seed_summary['uploaded']} "
            f"ready={seed_summary['ready']} deduplicated={seed_summary['deduplicated']} "
            f"missing={len(seed_summary['missing_files'])} failed={len(seed_summary['failed'])}"
        )
        seed_failed = bool(
            seed_summary["auth_error"]
            or seed_summary["failed"]
            or seed_summary["missing_files"]
        )

    return 1 if (dl_failed or seed_failed) else 0


if __name__ == "__main__":
    raise SystemExit(main())
