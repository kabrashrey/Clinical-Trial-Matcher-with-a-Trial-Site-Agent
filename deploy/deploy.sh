#!/usr/bin/env bash
# Build and deploy both services to Cloud Run. Settings from .env, secrets from Secret Manager.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] && set -a && . ./.env && set +a
P="${GCP_PROJECT_ID:-csci599-agentic-ai}"
R="${A4_REGION:-us-central1}"
G="gcloud --project=$P"
: "${SMTP_USER:?set SMTP_USER (the Gmail sender) in .env}"
: "${REFERRAL_ALLOWLIST:?set REFERRAL_ALLOWLIST (your test inbox) in .env}"
IMAGE="$R-docker.pkg.dev/$P/assignment4-containers/a4-app:$(date -u +%Y%m%d-%H%M%S)"

SECRETS="ACCESS_KEY=a4-access-key:latest,SMTP_PASSWORD=a4-smtp-password:latest"
$G secrets describe a4-nvidia-key >/dev/null 2>&1 && SECRETS+=",NIM_API_KEY=a4-nvidia-key:latest"
$G secrets describe a4-openai-key >/dev/null 2>&1 && SECRETS+=",OPENAI_API_KEY=a4-openai-key:latest"
# "|" separates env vars (gcloud "^|^" syntax): some values contain commas
ENV_VARS="GCP_PROJECT_ID=$P|A4_REGION=$R|SMTP_USER=$SMTP_USER|REFERRAL_ALLOWLIST=$REFERRAL_ALLOWLIST"
ENV_VARS+="|CLOUD_MODEL=${CLOUD_MODEL:-gpt-6-astra}|LLM_FALLBACKS=${LLM_FALLBACKS:-nim,openai}"

# ---- 1. Trial-site agent (private; only the app's service account may call it) ----
SITE_IMAGE="$R-docker.pkg.dev/$P/assignment4-containers/a4-site-agent:$(date -u +%Y%m%d-%H%M%S)"
$G builds submit . --config=deploy/cloudbuild-site.yaml --substitutions="_IMAGE=$SITE_IMAGE"
$G run deploy a4-site-agent --region="$R" --image="$SITE_IMAGE" \
  --service-account="a4-site@$P.iam.gserviceaccount.com" --no-allow-unauthenticated \
  --min-instances=0 --max-instances=1 --cpu=1 --memory=512Mi --concurrency=10 --timeout=300 \
  --set-env-vars="GCP_PROJECT_ID=$P" --set-secrets="NIM_API_KEY=a4-nvidia-key:latest,SITE_AGENT_TOKEN=a4-site-token:latest"
SITE_URL=$($G run services describe a4-site-agent --region="$R" --format='value(status.url)')
# The agent card must advertise the real URL (the app checks it)
$G run services update a4-site-agent --region="$R" --update-env-vars="SITE_PUBLIC_URL=$SITE_URL" --quiet
$G run services add-iam-policy-binding a4-site-agent --region="$R" \
  --member="serviceAccount:a4-app@$P.iam.gserviceaccount.com" --role=roles/run.invoker >/dev/null
echo "Site agent: $SITE_URL (private)"

# ---- 2. App ----
SECRETS+=",SITE_AGENT_TOKEN=a4-site-token:latest"
ENV_VARS+="|SITE_AGENT_URLS=$SITE_URL|SITE_USE_ID_TOKEN=true"
$G builds submit . --tag="$IMAGE"
# max-instances 1: the rotating OAuth refresh token allows one refresher
$G run deploy a4-app --region="$R" --image="$IMAGE" \
  --service-account="a4-app@$P.iam.gserviceaccount.com" --allow-unauthenticated \
  --min-instances=0 --max-instances=1 --cpu=1 --memory=1Gi --concurrency=20 --timeout=900 \
  --set-env-vars="^|^$ENV_VARS" --set-secrets="$SECRETS"
URL=$($G run services describe a4-app --region="$R" --format='value(status.url)')

# ---- 3. Daily /health call keeps the ChatGPT login fresh while the app is idle ----
$G services enable cloudscheduler.googleapis.com
KEEP=(--location="$R" --schedule="0 9 * * *" --time-zone="America/Los_Angeles" --uri="$URL/health" --http-method=GET)
$G scheduler jobs describe a4-keepalive --location="$R" >/dev/null 2>&1 \
  && $G scheduler jobs update http a4-keepalive "${KEEP[@]}" --quiet \
  || $G scheduler jobs create http a4-keepalive "${KEEP[@]}" --description="Capstone: daily /health keeps the ChatGPT login fresh"
echo "Deployed: $URL"
echo "Check: curl -s $URL/health"
