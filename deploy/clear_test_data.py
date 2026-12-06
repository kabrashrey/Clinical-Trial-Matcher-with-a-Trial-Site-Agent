"""Delete all of the app's data in Firestore (the five a4_* collections and everything under them). Irreversible.
Usage: .venv/bin/python deploy/clear_test_data.py [--yes]  (set FIRESTORE_EMULATOR_HOST for the emulator)"""
import argparse
import os

from google.cloud import firestore

COLLECTIONS = ["a4_patients", "a4_referrals", "a4_checkpoints", "a4_site_tasks", "a4_ratelimits"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=os.environ.get("GCP_PROJECT_ID", "csci599-agentic-ai"))
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    a = ap.parse_args()
    db = firestore.Client(project=a.project)
    where = f"emulator {os.environ['FIRESTORE_EMULATOR_HOST']}" if os.environ.get("FIRESTORE_EMULATOR_HOST") \
        else f"project {a.project} (REAL Firestore)"
    if not a.yes and input(f"Delete all app data in {where}? This cannot be undone. Type 'delete': ") != "delete":
        print("cancelled")
        return
    for name in COLLECTIONS:
        n = db.recursive_delete(db.collection(name))  # includes subcollections
        print(f"{name}: deleted {n} documents")


if __name__ == "__main__":
    main()
