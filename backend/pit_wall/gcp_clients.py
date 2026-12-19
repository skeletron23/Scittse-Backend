"""Singleton GCP client helpers shared across Pit Wall modules.

Reuses a single `firestore.Client` across `rag.py`, `service.py`, `validator.py`,
and avoids repeating client/TLS initialization overhead on every request.
"""

from __future__ import annotations

import threading
from typing import Any

from backend.pit_wall.config import get_config

_lock = threading.Lock()
_firestore_client: Any = None
_firestore_attempted = False


def get_firestore_client() -> Any:
    """Return a cached `google.cloud.firestore.Client`, or `None` if unavailable."""
    global _firestore_client, _firestore_attempted
    if _firestore_attempted:
        return _firestore_client
    with _lock:
        if _firestore_attempted:
            return _firestore_client
        _firestore_attempted = True
        cfg = get_config()
        if not cfg.gcp_project_id:
            return None
        try:
            from google.cloud import firestore

            _firestore_client = firestore.Client(
                project=cfg.gcp_project_id,
                database=cfg.firestore_database,
            )
        except Exception as exc:
            print(f"[PITWALL_WARN] Firestore client init failed ({type(exc).__name__}: {exc}).")
            _firestore_client = None
        return _firestore_client
