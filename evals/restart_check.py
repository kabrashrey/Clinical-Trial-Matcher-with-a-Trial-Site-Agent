"""Check that a pending approval survives a restart (new Cloud Run revision, or --local for docker compose)."""
import argparse
import json
import subprocess
import time
from pathlib import Path

import httpx

NOTE = ("62-year-old man with type 2 diabetes for 12 years, HbA1c 8.9% on metformin and glipizide, BMI 31, "
        "no history of pancreatitis, eGFR 74. Lives in Houston, TX.")


def sse_result(text: str) -> dict:
    msgs = [json.loads(c[5:]) for c in text.split("\n\n") if c.startswith("data:")]
    return msgs[-1] if msgs else {}


def _cloud_revision(project: str, region: str) -> str:
    return subprocess.check_output(["gcloud", "run", "services", "describe", "a4-app", f"--project={project}",
                                    f"--region={region}", "--format=value(status.latestReadyRevisionName)"],
                                   text=True).strip()


def _cloud_restart(project: str, region: str) -> None:
    subprocess.check_call(["gcloud", "run", "services", "update", "a4-app", f"--project={project}",
                           f"--region={region}", f"--update-env-vars=RESTART_MARK={int(time.time())}", "--quiet"])


def _local_container() -> str:
    cid = subprocess.check_output(["docker", "compose", "ps", "-q", "app"], text=True).strip()
    return subprocess.check_output(["docker", "inspect", "-f", "{{.State.StartedAt}}", cid], text=True).strip()


def _local_restart(url: str) -> None:
    subprocess.check_call(["docker", "compose", "restart", "app"])
    for _ in range(60):
        try:
            if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise RuntimeError("app did not come back after restart")


# Run the restart check end to end (Cloud Run revision swap, or local container restart)
def run(url: str, key: str, project: str, region: str, local: bool = False) -> dict:
    h = {"X-Access-Key": key}
    c = httpx.Client(base_url=url, headers=h, timeout=900)
    res = sse_result(c.post("/api/match", json={"patient_id": "P-RESTART", "note": NOTE}).text)
    pick = next(r for r in res["ranked"] if r["verdict"] in ("likely_eligible", "needs_review"))
    ref = c.post("/api/referrals", json={"patient_id": "P-RESTART", "nct_id": pick["nct_id"]}).json()
    # New revision / restarted container: nothing in process memory survives
    before_rev = _local_container() if local else _cloud_revision(project, region)
    _local_restart(url) if local else _cloud_restart(project, region)
    after_rev = _local_container() if local else _cloud_revision(project, region)
    still = c.get(f"/api/referrals/{ref['referral_id']}").json()
    # Reject (no email sent) to show the interrupted graph resumes from the Firestore checkpoint
    done = c.post(f"/api/referrals/{ref['referral_id']}/decision",
                  json={"decision": "reject", "reason": "restart check"}).json()
    out = {"mode": "local docker compose" if local else "cloud run", "date": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "referral_id": ref["referral_id"],
           "nct_id": pick["nct_id"], "status_before_restart": ref["status"], "revision_before": before_rev,
           "revision_after": after_rev, "status_after_restart": still["status"],
           "status_after_resume": done["status"],
           "passed": ref["status"] == "awaiting_approval" and still["status"] == "awaiting_approval"
                     and done["status"] == "rejected" and before_rev != after_rev}
    name = "restart_check_local.json" if local else "restart_check_cloud.json"
    Path(__file__).parent.joinpath("results", name).write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--project", default="csci599-agentic-ai")
    ap.add_argument("--region", default="us-central1")
    ap.add_argument("--local", action="store_true", help="restart the docker compose app container instead")
    a = ap.parse_args()
    print(json.dumps(run(a.url.rstrip("/"), a.key, a.project, a.region, a.local), indent=2))
