"""Automatic raw FastF1 cache cleanup tool for cloud jobs and local dev.

Prevents bulky raw FastF1 `.ff1pkl` and HTTP SQLite caches from filling Cloud Run
ephemeral memory (`/tmp`) or blowing past the 5 GB GCS Always Free storage cap.

Usage (in Python cloud jobs):
    from trainer.cache_cleanup import fastf1_temp_cache

    with fastf1_temp_cache(enable_fastf1=True) as cache_dir:
        session = fastf1.get_session(2024, "British Grand Prix", "R")
        session.load()
        # ... export compact .jsonl.gz / Parquet ...
    # Raw cache is ALWAYS purged on exit, even if an exception occurs.

Usage (CLI):
    python -m trainer.cache_cleanup --target ./cache --dry-run
    python -m trainer.cache_cleanup --target /tmp/fastf1_cache
    python -m trainer.cache_cleanup --gcs-bucket scittse-replays --gcs-prefix fastf1_cache/
    python -m trainer.cache_cleanup --target ./cache --max-age-hours 24 --json
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import shutil
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator

# Only these raw FastF1 cache file patterns are ever targeted by purge_local_cache().
RAW_CACHE_SUFFIXES = (".ff1pkl",)
RAW_CACHE_FILENAMES = (
    "fastf1_http_cache.sqlite",
    "fastf1_http_cache.sqlite-shm",
    "fastf1_http_cache.sqlite-wal",
    "fastf1_http_cache.sqlite-journal",
)

# Protected project artifacts that must NEVER be deleted by this tool.
PROTECTED_SUFFIXES = (
    ".jsonl.gz",
    ".parquet",
    ".json",
    ".csv",
    ".yaml",
    ".yml",
    ".md",
    ".py",
)

# Protected GCS prefixes that this tool will always refuse to sweep.
PROTECTED_GCS_PREFIXES = ("", "replays", "datasets", "models", "evals", "knowledge")


@dataclass
class CleanupReport:
    target: str
    mode: str  # "local" | "gcs" | "temp_context"
    dry_run: bool
    files_matched: int = 0
    files_deleted: int = 0
    dirs_removed: int = 0
    bytes_freed: int = 0
    skipped_protected: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def mb_freed(self) -> float:
        return round(self.bytes_freed / (1024 * 1024), 3)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["mb_freed"] = self.mb_freed
        return data


def _is_raw_fastf1_cache_file(path: Path) -> bool:
    name_low = path.name.lower()
    if any(name_low.endswith(ext) for ext in PROTECTED_SUFFIXES):
        return False
    if name_low.endswith(RAW_CACHE_SUFFIXES):
        return True
    if name_low in RAW_CACHE_FILENAMES:
        return True
    return False


def _validate_local_target(target: Path) -> Path:
    resolved = target.expanduser().resolve()
    # Refuse filesystem root (e.g. "/" or "C:\")
    if resolved == resolved.parent:
        raise ValueError(f"Refusing to scan filesystem root: {resolved}")
    # Refuse user home directory directly
    home = Path.home().resolve()
    if resolved == home:
        raise ValueError(f"Refusing to scan user home directory directly: {resolved}")
    return resolved


def _validate_gcs_prefix(prefix: str) -> str:
    norm = prefix.strip().lstrip("/")
    if not norm:
        raise ValueError("Refusing to purge an empty GCS prefix (would match entire bucket).")
    top = norm.split("/", 1)[0].lower()
    if top in PROTECTED_GCS_PREFIXES:
        raise ValueError(
            f"Refusing to purge protected GCS prefix '{norm}'. "
            f"Allowed raw-cache prefixes must not start with {PROTECTED_GCS_PREFIXES}."
        )
    if not norm.endswith("/"):
        norm += "/"
    return norm


def purge_local_cache(
    target_dir: str | Path,
    max_age_hours: float = 0.0,
    dry_run: bool = False,
    remove_empty_dirs: bool = True,
) -> CleanupReport:
    """Safely delete raw FastF1 `.ff1pkl` and HTTP SQLite cache files under *target_dir*.

    Never deletes `.jsonl.gz`, `.parquet`, `.json`, `.csv`, `.md`, or `.py` files.
    """
    target = _validate_local_target(Path(target_dir))
    report = CleanupReport(target=str(target), mode="local", dry_run=dry_run)

    if not target.exists():
        return report
    if not target.is_dir():
        report.errors.append(f"Target is not a directory: {target}")
        return report

    cutoff_ts = time.time() - (max(0.0, max_age_hours) * 3600.0) if max_age_hours > 0 else None

    for root, _dirs, files in os.walk(target):
        root_path = Path(root)
        for fname in files:
            fpath = root_path / fname
            if not _is_raw_fastf1_cache_file(fpath):
                if any(fname.lower().endswith(ext) for ext in PROTECTED_SUFFIXES):
                    report.skipped_protected += 1
                continue
            try:
                stat = fpath.stat()
            except OSError as exc:
                report.errors.append(f"stat failed for {fpath}: {exc}")
                continue
            if cutoff_ts is not None and stat.st_mtime > cutoff_ts:
                continue

            report.files_matched += 1
            report.bytes_freed += stat.st_size
            if not dry_run:
                try:
                    fpath.unlink()
                    report.files_deleted += 1
                except OSError as exc:
                    report.bytes_freed -= stat.st_size
                    report.errors.append(f"unlink failed for {fpath}: {exc}")

    # Clean up empty subdirectories inside target (never delete target itself)
    if remove_empty_dirs and not dry_run:
        for root, dirs, files in os.walk(target, topdown=False):
            rpath = Path(root)
            if rpath == target:
                continue
            try:
                if not any(rpath.iterdir()):
                    rpath.rmdir()
                    report.dirs_removed += 1
            except OSError:
                pass

    return report


def purge_gcs_cache(
    bucket_name: str,
    prefix: str = "fastf1_cache/",
    max_age_hours: float = 0.0,
    dry_run: bool = False,
) -> CleanupReport:
    """Safely delete stray raw FastF1 cache objects under an allowed GCS prefix."""
    safe_prefix = _validate_gcs_prefix(prefix)
    report = CleanupReport(
        target=f"gs://{bucket_name}/{safe_prefix}",
        mode="gcs",
        dry_run=dry_run,
    )

    try:
        from google.cloud import storage
    except ImportError as exc:
        report.errors.append(f"google-cloud-storage not installed: {exc}")
        return report

    cutoff_ts = time.time() - (max(0.0, max_age_hours) * 3600.0) if max_age_hours > 0 else None

    try:
        client = storage.Client()
        bucket = client.bucket(bucket_name)
        for blob in bucket.list_blobs(prefix=safe_prefix):
            name_low = blob.name.lower()
            if any(name_low.endswith(ext) for ext in PROTECTED_SUFFIXES):
                report.skipped_protected += 1
                continue
            if not (
                name_low.endswith(RAW_CACHE_SUFFIXES)
                or name_low.endswith(RAW_CACHE_FILENAMES)
            ):
                continue
            if cutoff_ts is not None and blob.updated is not None:
                if blob.updated.timestamp() > cutoff_ts:
                    continue

            size = int(blob.size or 0)
            report.files_matched += 1
            report.bytes_freed += size
            if not dry_run:
                try:
                    blob.delete()
                    report.files_deleted += 1
                except Exception as exc:
                    report.bytes_freed -= size
                    report.errors.append(f"GCS delete failed for {blob.name}: {exc}")
    except Exception as exc:
        report.errors.append(f"GCS list/connect failed for gs://{bucket_name}/{safe_prefix}: {exc}")

    return report


def _remove_temp_dir(path: Path, report: CleanupReport) -> None:
    if not path.exists():
        return
    total_bytes = 0
    file_count = 0
    for root, _dirs, files in os.walk(path):
        for fname in files:
            fpath = Path(root) / fname
            try:
                total_bytes += fpath.stat().st_size
                file_count += 1
            except OSError:
                pass
    try:
        shutil.rmtree(path)
        report.files_matched += file_count
        report.files_deleted += file_count
        report.bytes_freed += total_bytes
        report.dirs_removed += 1
    except OSError as exc:
        report.errors.append(f"Failed removing temp cache dir {path}: {exc}")


@contextmanager
def fastf1_temp_cache(
    base_dir: str | Path | None = None,
    enable_fastf1: bool = False,
    prefix: str = "scittse_ff1_",
    verbose: bool = True,
) -> Iterator[Path]:
    """Context manager providing an isolated FastF1 cache dir that auto-purges on exit.

    Guarantees cleanup in `finally:` (even when a race ingestion fails) plus registers
    an `atexit` safety hook in case the process exits unexpectedly.
    """
    cache_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=str(base_dir) if base_dir else None))
    report = CleanupReport(target=str(cache_dir), mode="temp_context", dry_run=False)
    cleaned = {"done": False}

    def _cleanup() -> None:
        if cleaned["done"]:
            return
        cleaned["done"] = True
        _remove_temp_dir(cache_dir, report)
        if verbose:
            print(
                f"[CACHE_CLEANUP] Purged temp FastF1 cache {cache_dir}: "
                f"{report.files_deleted} files, {report.mb_freed:.2f} MB freed"
                + (f" (errors: {len(report.errors)})" if report.errors else "")
            )

    atexit.register(_cleanup)
    try:
        if enable_fastf1:
            import fastf1

            fastf1.Cache.enable_cache(str(cache_dir))
        yield cache_dir
    finally:
        _cleanup()
        try:
            atexit.unregister(_cleanup)
        except Exception:
            pass


def _print_report(report: CleanupReport, as_json: bool) -> None:
    if as_json:
        print(json.dumps(report.to_dict(), indent=2))
        return
    action = "Would delete" if report.dry_run else "Deleted"
    print(
        f"[CACHE_CLEANUP] ({report.mode}) {report.target} | "
        f"{action} {report.files_deleted if not report.dry_run else report.files_matched} raw cache file(s) "
        f"({report.mb_freed:.2f} MB), removed {report.dirs_removed} empty dir(s), "
        f"protected skipped: {report.skipped_protected}"
    )
    for err in report.errors:
        print(f"  [ERROR] {err}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Safely purge raw FastF1 .ff1pkl and SQLite caches (local and/or GCS)."
    )
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="Local directory containing raw FastF1 cache (e.g. ./cache or /tmp/fastf1_cache).",
    )
    parser.add_argument(
        "--gcs-bucket",
        type=str,
        default=os.getenv("REPLAYS_GCS_BUCKET", "").strip() or None,
        help="Optional GCS bucket name to sweep for stray raw FastF1 cache objects.",
    )
    parser.add_argument(
        "--gcs-prefix",
        type=str,
        default="fastf1_cache/",
        help="GCS raw-cache prefix to sweep (default: fastf1_cache/). Protected prefixes are blocked.",
    )
    parser.add_argument(
        "--max-age-hours",
        type=float,
        default=0.0,
        help="Only purge raw cache files older than N hours (default: 0 = all).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be deleted without removing anything.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable JSON reports.",
    )
    args = parser.parse_args(argv)

    if not args.target and not args.gcs_bucket:
        parser.error("Provide --target <dir> and/or --gcs-bucket <bucket>.")

    reports: list[CleanupReport] = []
    if args.target:
        reports.append(
            purge_local_cache(
                args.target,
                max_age_hours=args.max_age_hours,
                dry_run=args.dry_run,
            )
        )
    if args.gcs_bucket:
        reports.append(
            purge_gcs_cache(
                args.gcs_bucket,
                prefix=args.gcs_prefix,
                max_age_hours=args.max_age_hours,
                dry_run=args.dry_run,
            )
        )

    has_errors = any(r.errors for r in reports)
    if args.json:
        print(json.dumps([r.to_dict() for r in reports], indent=2))
    else:
        for r in reports:
            _print_report(r, as_json=False)
    return 1 if has_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
