# Phase 0 GCP Free-Tier Bootstrap (PowerShell, idempotent)
# Project default: scittse-backend | Region: us-central1 (GCS Always Free eligible)
#
# Run manually after setting a billing budget alert in GCP Console:
#   .\deploy\setup_gcp_phase0.ps1 -ProjectId scittse-backend -Region us-central1 -BucketName scittse-replays

param(
    [string]$ProjectId = "scittse-backend",
    [string]$Region = "us-central1",
    [string]$BucketName = "scittse-replays",
    [string]$ArtifactRepo = "scittse",
    [string]$BqDataset = "scittse"
)

$ErrorActionPreference = "Stop"

Write-Host "=== S.C.I.T.T.S.E. Phase 0 GCP Setup ===" -ForegroundColor Cyan
Write-Host "Project: $ProjectId | Region: $Region | Bucket: gs://$BucketName"

gcloud config set project $ProjectId | Out-Null

# 1. Enable required APIs
$apis = @(
    "aiplatform.googleapis.com",
    "firestore.googleapis.com",
    "bigquery.googleapis.com",
    "storage.googleapis.com",
    "run.googleapis.com",
    "cloudbuild.googleapis.com",
    "artifactregistry.googleapis.com",
    "secretmanager.googleapis.com"
)
Write-Host "[1/6] Enabling GCP APIs..."
gcloud services enable @apis --project=$ProjectId

# 2. Ensure GCS bucket exists (us-central1 Always Free) + apply raw-cache lifecycle rule
Write-Host "[2/6] Checking GCS bucket gs://$BucketName..."
$bucketExists = $false
try {
    gcloud storage buckets describe "gs://$BucketName" --project=$ProjectId *> $null
    if ($LASTEXITCODE -eq 0) { $bucketExists = $true }
} catch { $bucketExists = $false }

if (-not $bucketExists) {
    gcloud storage buckets create "gs://$BucketName" `
        --project=$ProjectId `
        --location=$Region `
        --uniform-bucket-level-access
}
$lifecyclePath = Join-Path $PSScriptRoot "gcs_lifecycle_cleanup.json"
gcloud storage buckets update "gs://$BucketName" --lifecycle-file=$lifecyclePath

# 3. Ensure default Firestore Native database exists (required for Always Free tier)
Write-Host "[3/6] Checking Firestore (default) database..."
$fsExists = $false
try {
    gcloud firestore databases describe --database="(default)" --project=$ProjectId *> $null
    if ($LASTEXITCODE -eq 0) { $fsExists = $true }
} catch { $fsExists = $false }

if (-not $fsExists) {
    gcloud firestore databases create `
        --database="(default)" `
        --location=$Region `
        --type=firestore-native `
        --project=$ProjectId
}

# 4. Ensure BigQuery dataset exists
Write-Host "[4/6] Checking BigQuery dataset '$BqDataset'..."
$prevEAP = $ErrorActionPreference
$ErrorActionPreference = "Continue"
bq --project_id=$ProjectId show "$($ProjectId):$BqDataset" *> $null
$bqExists = ($LASTEXITCODE -eq 0)
$ErrorActionPreference = $prevEAP
if (-not $bqExists) {
    bq --project_id=$ProjectId mk --location=$Region --dataset "$($ProjectId):$BqDataset"
}

# 5. Ensure Artifact Registry repo exists
Write-Host "[5/6] Checking Artifact Registry repo '$ArtifactRepo'..."
$prevEAP = $ErrorActionPreference
$ErrorActionPreference = "Continue"
gcloud artifacts repositories describe $ArtifactRepo --location=$Region --project=$ProjectId *> $null
$arExists = ($LASTEXITCODE -eq 0)
$ErrorActionPreference = $prevEAP
if (-not $arExists) {
    gcloud artifacts repositories create $ArtifactRepo `
        --repository-format=docker `
        --location=$Region `
        --project=$ProjectId `
        --description="S.C.I.T.T.S.E. backend & cloud trainer images"
}
$arPolicyPath = Join-Path $PSScriptRoot "ar_cleanup_policy.json"
gcloud artifacts repositories set-cleanup-policies $ArtifactRepo `
    --location=$Region `
    --project=$ProjectId `
    --policy=$arPolicyPath `
    --no-dry-run

# 6. Grant IAM roles to default compute / Cloud Run service account
Write-Host "[6/6] Binding IAM roles to Cloud Run / Compute service account..."
$projectNumber = (gcloud projects describe $ProjectId --format="value(projectNumber)").Trim()
$sa = "$projectNumber-compute@developer.gserviceaccount.com"
$roles = @(
    "roles/aiplatform.user",
    "roles/datastore.user",
    "roles/bigquery.dataEditor",
    "roles/bigquery.jobUser",
    "roles/bigquery.readSessionUser",
    "roles/storage.objectAdmin",
    "roles/artifactregistry.writer",
    "roles/run.admin",
    "roles/iam.serviceAccountUser",
    "roles/logging.logWriter"
)
foreach ($role in $roles) {
    gcloud projects add-iam-policy-binding $ProjectId `
        --member="serviceAccount:$sa" `
        --role=$role `
        --quiet | Out-Null
}

Write-Host ""
Write-Host "[DONE] Phase 0 GCP foundation is ready!" -ForegroundColor Green
Write-Host "Reminder: Set a Billing Budget Alert (`$1-`$5/mo) in GCP Console -> Billing -> Budgets & alerts."
Write-Host "Reminder: Configure Artifact Registry cleanup policy to keep only 2 latest image tags (stay within 0.5 GB free tier)."
