"""Atomically merge existing GCS replay manifest + per-season manifest shards.

Parallel Cloud Run season ingestion jobs each write to
`replays/manifests/season_{year}.json` to avoid race conditions on the shared
`replays/manifest.json`. Run this script after ingestion jobs complete to
publish the unified manifest served by `GET /api/sessions/cached`.

Usage:
    python -m trainer.rebuild_manifest --bucket scittse-backend-replays
    python -m trainer.rebuild_manifest --bucket scittse-backend-replays --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any


def rebuild_manifest(
    bucket_name: str,
    manifest_blob: str = "replays/manifest.json",
    shards_prefix: str = "replays/manifests/",
    dry_run: bool = False,
) -> dict[str, Any]:
    from google.cloud import storage

    client = storage.Client()
    bucket = client.bucket(bucket_name)

    merged_by_file: dict[str, dict[str, Any]] = {}

    # 1. Seed from existing manifest.json so pre-existing replays are preserved
    base_blob = bucket.blob(manifest_blob)
    if base_blob.exists():
        raw = base_blob.download_as_text(encoding="utf-8")
        data = json.loads(raw)
        for entry in data.get("sessions", []):
            fname = entry.get("file")
            if fname:
                merged_by_file[fname] = entry

    # 2. Overlay every shard (newer ingested metadata wins)
    shards_read = 0
    for shard_blob in sorted(bucket.list_blobs(prefix=shards_prefix), key=lambda b: b.name):
        if not shard_blob.name.endswith(".json"):
            continue
        shards_read += 1
        data = json.loads(shard_blob.download_as_text(encoding="utf-8"))
        for entry in data.get("sessions", []):
            fname = entry.get("file")
            if fname:
                merged_by_file[fname] = entry

    # 3. Verify every referenced replay blob exists in GCS
    valid_sessions: list[dict[str, Any]] = []
    missing_files: list[str] = []
    for fname, entry in merged_by_file.items():
        if bucket.blob(f"replays/{fname}").exists():
            valid_sessions.append(entry)
        else:
            missing_files.append(fname)

    valid_sessions.sort(key=lambda x: (int(x.get("year", 0)), str(x.get("track", "")), str(x.get("session", ""))), reverse=True)
    payload = {"sessions": valid_sessions}

    if not dry_run:
        base_blob.upload_from_string(
            json.dumps(payload, indent=2),
            content_type="application/json",
        )

    summary = {
        "bucket": bucket_name,
        "shards_read": shards_read,
        "total_sessions": len(valid_sessions),
        "missing_files": missing_files,
        "dry_run": dry_run,
    }
    print(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge per-season GCS replay manifest shards.")
    parser.add_argument("--bucket", type=str, default=os.getenv("REPLAYS_GCS_BUCKET", "scittse-backend-replays"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    rebuild_manifest(bucket_name=args.bucket, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
