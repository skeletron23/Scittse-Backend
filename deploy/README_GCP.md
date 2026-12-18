# Deploying S.C.I.T.T.S.E. Backend on Google Cloud Always Free (Cloud Run + GCS)

This setup runs the S.C.I.T.T.S.E. telemetry backend on **Google Cloud Run (`us-central1`)** backed by **Google Cloud Storage (`us-central1`)** for compact `.jsonl.gz` race replays, keeping your monthly cost at **\$0.00** even after the 90-day GCP trial ends.

---

## 1. Prerequisites
- Install the [Google Cloud CLI (`gcloud`)](https://cloud.google.com/sdk/docs/install) and authenticate:
  ```bash
  gcloud auth login
  gcloud config set project YOUR_GCP_PROJECT_ID
  ```
- Enable required APIs:
  ```bash
  gcloud services enable run.googleapis.com storage.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com
  ```

---

## 2. Export Compact Replays Locally (Once)
Convert your local FastF1 `./cache` sessions into lightweight `.jsonl.gz` streams (~50 MB RAM at runtime instead of ~1.5 GB):
```bash
python scripts/export_replay.py
```
This creates `./replays/*.jsonl.gz` and `./replays/manifest.json`.

---

## 3. Create the Always Free GCS Bucket (`us-central1`) & Upload Replays
*(Always Free GCS applies in `us-central1`, `us-west1`, or `us-east1`: 5 GB storage + 100 GB/mo egress.)*
```bash
gsutil mb -l us-central1 -b on gs://YOUR_UNIQUE_REPLAY_BUCKET
gsutil -m cp replays/* gs://YOUR_UNIQUE_REPLAY_BUCKET/replays/
```

---

## 4. Create Artifact Registry Repo (With 512 MB Cleanup Policy)
Artifact Registry Always Free allows **0.5 GB (512 MB)** total storage. Create the repo and keep only the latest image:
```bash
gcloud artifacts repositories create scittse \
  --repository-format=docker \
  --location=us-central1
```

---

## 5. Build & Deploy to Cloud Run (`min=0`, `max=1`, WebSockets Enabled)
```bash
gcloud builds submit --config cloudbuild.yaml \
  --substitutions=_GCS_BUCKET=YOUR_UNIQUE_REPLAY_BUCKET
```
Or build/deploy directly:
```bash
gcloud run deploy scittse-backend \
  --source . \
  --region=us-central1 \
  --min-instances=0 \
  --max-instances=1 \
  --memory=1Gi \
  --cpu=1 \
  --timeout=3600 \
  --session-affinity \
  --allow-unauthenticated \
  --set-env-vars="REPLAYS_GCS_BUCKET=YOUR_UNIQUE_REPLAY_BUCKET,CORS_ALLOW_ORIGINS=https://scittse.netlify.app"
```
*(Ensure your Cloud Run service account has `Storage Object Viewer` on `gs://YOUR_UNIQUE_REPLAY_BUCKET`.)*

---

## 6. Connect Netlify to Cloud Run
1. Copy the deployed Cloud Run URL (e.g. `https://scittse-backend-xxxx-uc.a.run.app`).
2. In **Netlify → Site configuration → Environment variables**, set:
   - `VITE_API_BASE_URL` = `https://scittse-backend-xxxx-uc.a.run.app` *(no trailing slash)*
3. Trigger **Clear cache and deploy site** in Netlify.

---

## 7. Set a \$1 Billing Budget Alert (Post-Trial Safety Guardrail)
In **GCP Console → Billing → Budgets & alerts**, create a **\$1.00/month** budget alert (50%, 90%, 100% email notifications) so you immediately know if traffic ever approaches Cloud Run's `1 GiB/month` free egress cap.
