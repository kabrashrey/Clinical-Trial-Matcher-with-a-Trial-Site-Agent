#!/usr/bin/env bash
# One-time setup for the capstone project. Safe to re-run.
set -euo pipefail
P="${GCP_PROJECT_ID:-csci599-agentic-ai}"
R="${A4_REGION:-us-central1}"
BILLING="${BILLING_ACCOUNT:-}"   # e.g. BILLING_ACCOUNT=XXXXXX-XXXXXX-XXXXXX bash deploy/setup_gcp.sh
SA_EMAIL="a4-app@$P.iam.gserviceaccount.com"
SITE_SA="a4-site@$P.iam.gserviceaccount.com"
CODEX_FILE="${CODEX_AUTH_FILE:-$HOME/.a4-codex-login/auth.json}"
G="gcloud --project=$P"

echo "== APIs"
$G services enable firestore.googleapis.com secretmanager.googleapis.com run.googleapis.com \
  artifactregistry.googleapis.com cloudbuild.googleapis.com billingbudgets.googleapis.com

echo "== Firestore (default) database in $R"
existing=$($G firestore databases list --format='value(name,locationId,type)' 2>/dev/null | grep '/databases/(default)' || true)
if [ -z "$existing" ]; then
  $G firestore databases create --location="$R" --type=firestore-native
elif ! { echo "$existing" | grep -q "$R" && echo "$existing" | grep -q FIRESTORE_NATIVE; }; then
  echo "STOP: a (default) database already exists: $existing"
  echo "Its location/mode cannot be changed. Ask before continuing."; exit 1
fi

echo "== Artifact Registry"
$G artifacts repositories describe assignment4-containers --location="$R" >/dev/null 2>&1 || \
  $G artifacts repositories create assignment4-containers --location="$R" --repository-format=docker

echo "== Service account"
$G iam service-accounts describe "$SA_EMAIL" >/dev/null 2>&1 || \
  $G iam service-accounts create a4-app --display-name="A4 clinical-trial matcher"
$G projects add-iam-policy-binding "$P" --member="serviceAccount:$SA_EMAIL" --role=roles/datastore.user \
  --condition=None >/dev/null
# Trial-site agent: own identity, needs Firestore and two secrets
$G iam service-accounts describe "$SITE_SA" >/dev/null 2>&1 || \
  $G iam service-accounts create a4-site --display-name="A4 trial-site intake agent (A2A)"
$G projects add-iam-policy-binding "$P" --member="serviceAccount:$SITE_SA" --role=roles/datastore.user \
  --condition=None >/dev/null

# Create a secret or add a version (file or stdin "-")
put_secret() {
  if $G secrets describe "$1" >/dev/null 2>&1; then $G secrets versions add "$1" --data-file="$2"
  else $G secrets create "$1" --replication-policy=user-managed --locations="$R" --data-file="$2"; fi
}
grant() { $G secrets add-iam-policy-binding "$1" --member="serviceAccount:${3:-$SA_EMAIL}" --role="$2" >/dev/null; }

echo "== Secrets"
if ! $G secrets describe a4-codex-auth >/dev/null 2>&1; then
  put_secret a4-codex-auth "$CODEX_FILE"
  rm -f "$CODEX_FILE"   # one copy only: the app refreshes it in Secret Manager from now on
  echo "uploaded the ChatGPT login and deleted the local copy"
fi
grant a4-codex-auth roles/secretmanager.secretAccessor
grant a4-codex-auth roles/secretmanager.secretVersionAdder
if ! $G secrets describe a4-access-key >/dev/null 2>&1; then
  openssl rand -hex 24 | tr -d '\n' | put_secret a4-access-key -
  echo "created a4-access-key; read it with: gcloud secrets versions access latest --secret=a4-access-key --project=$P"
fi
grant a4-access-key roles/secretmanager.secretAccessor
if ! $G secrets describe a4-smtp-password >/dev/null 2>&1; then
  read -r -s -p "Gmail app password for the sender account: " PW; echo
  printf %s "$PW" | put_secret a4-smtp-password -; unset PW
fi
grant a4-smtp-password roles/secretmanager.secretAccessor
for s in a4-nvidia-key a4-openai-key; do   # optional fallback keys
  if $G secrets describe "$s" >/dev/null 2>&1; then grant "$s" roles/secretmanager.secretAccessor; fi
done
# Shared app <-> site token, on top of Cloud Run IAM
if ! $G secrets describe a4-site-token >/dev/null 2>&1; then
  openssl rand -hex 24 | tr -d '\n' | put_secret a4-site-token -
fi
grant a4-site-token roles/secretmanager.secretAccessor
grant a4-site-token roles/secretmanager.secretAccessor "$SITE_SA"
grant a4-nvidia-key roles/secretmanager.secretAccessor "$SITE_SA"   # the site agent's LLM

echo "== Budget alerts (gross cost, credits excluded, so they fire as credit is used)"
if [ -z "$BILLING" ]; then
  echo "skipped: set BILLING_ACCOUNT to create the budget alert"
elif ! gcloud billing budgets list --billing-account="$BILLING" --format='value(displayName)' | grep -qx "A4 credit guard"; then
  gcloud billing budgets create --billing-account="$BILLING" --display-name="A4 credit guard" \
    --budget-amount=42.81USD --filter-projects="projects/$P" --credit-types-treatment=exclude-all-credits \
    --threshold-rule=percent=0.70 --threshold-rule=percent=0.84 --threshold-rule=percent=0.93
fi
echo "Setup done."
