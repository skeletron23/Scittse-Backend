"""Runtime configuration for S.C.I.T.T.S.E. Pit Wall AI Race Engineer (GCP free-tier stack)."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class PitWallConfig:
    gcp_project_id: str = ""
    gcp_region: str = "us-central1"
    gcs_bucket: str = "scittse-backend-replays"
    replays_prefix: str = "replays"
    datasets_prefix: str = "datasets"
    models_prefix: str = "models"
    evals_prefix: str = "evals"
    firestore_database: str = "(default)"
    bigquery_dataset: str = "scittse"
    llm_model: str = "gemini-3.5-flash-lite"
    llm_location: str = "global"
    debrief_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "text-embedding-005"
    gemini_api_key: str = ""

    @classmethod
    def from_env(cls) -> "PitWallConfig":
        return cls(
            gcp_project_id=os.getenv("GCP_PROJECT_ID", os.getenv("GOOGLE_CLOUD_PROJECT", "")).strip(),
            gcp_region=os.getenv("GCP_REGION", "us-central1").strip(),
            gcs_bucket=os.getenv("REPLAYS_GCS_BUCKET", "scittse-backend-replays").strip(),
            replays_prefix=os.getenv("REPLAYS_GCS_PREFIX", "replays").strip().strip("/"),
            datasets_prefix=os.getenv("DATASETS_GCS_PREFIX", "datasets").strip().strip("/"),
            models_prefix=os.getenv("MODELS_GCS_PREFIX", "models").strip().strip("/"),
            evals_prefix=os.getenv("EVALS_GCS_PREFIX", "evals").strip().strip("/"),
            firestore_database=os.getenv("FIRESTORE_DATABASE", "(default)").strip(),
            bigquery_dataset=os.getenv("BIGQUERY_DATASET", "scittse").strip(),
            llm_model=os.getenv("PITWALL_LLM_MODEL", "gemini-3.5-flash-lite").strip(),
            llm_location=os.getenv("PITWALL_LLM_LOCATION", "global").strip(),
            debrief_model=os.getenv("PITWALL_DEBRIEF_MODEL", "gemini-3.5-flash-lite").strip(),
            embedding_model=os.getenv("PITWALL_EMBEDDING_MODEL", "text-embedding-005").strip(),
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        )


def get_config() -> PitWallConfig:
    return PitWallConfig.from_env()
