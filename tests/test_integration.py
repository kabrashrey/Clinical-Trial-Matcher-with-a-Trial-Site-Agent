"""Integration tests against the Firestore emulator (docker compose up; FIRESTORE_EMULATOR_HOST=localhost:8081).

Proves the HITL approval is durable: a referral interrupted in one app instance is resumed by a brand-new
instance (new process state, new checkpointer object) using only what is stored in Firestore.
"""
import os
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.fakes import FakeLLM, ctgov_transport, study
from tests.test_graph import DRAFT, FACTS

pytestmark = pytest.mark.skipif(not os.getenv("FIRESTORE_EMULATOR_HOST"), reason="Firestore emulator not running")
KEY = {"X-Access-Key": "test-key"}


def fresh_app(settings, sent):
    http = httpx.Client(transport=ctgov_transport({}, by_id={"NCT00000003": study("NCT00000003")}))
    app = create_app(settings, llm=FakeLLM({"draft_referral": DRAFT}), http=http,
                     send_fn=lambda d, s: sent.append(d) or ["coordinator@example.org"])  # real Firestore + saver
    return TestClient(app)


def test_approval_survives_new_app_instance(settings):
    from google.cloud import firestore
    from app import store
    pid = f"P-INT-{uuid.uuid4().hex[:6]}"
    store.save_patient(firestore.Client(project=settings.project_id), pid, "scrubbed", FACTS)
    sent = []
    first = fresh_app(settings, sent)
    ref = first.post("/api/referrals", headers=KEY, json={"patient_id": pid, "nct_id": "NCT00000003"}).json()
    assert ref["status"] == "awaiting_approval"
    del first  # the instance that created the interrupt is gone

    second = fresh_app(settings, sent)
    assert second.get(f"/api/referrals/{ref['referral_id']}", headers=KEY).json()["status"] == "awaiting_approval"
    done = second.post(f"/api/referrals/{ref['referral_id']}/decision", headers=KEY, json={"decision": "approve"}).json()
    assert done["status"] == "sent" and len(sent) == 1
    # memory written by the resumed graph is visible to a third instance
    third = fresh_app(settings, sent)
    assert ref["nct_id"] in third.get(f"/api/patients/{pid}", headers=KEY).json()["referred"]


def test_rate_limit_counter_is_shared_across_instances(settings):
    import dataclasses
    s = dataclasses.replace(settings, rate_per_minute=3, access_key=f"k-{uuid.uuid4().hex}")
    hdr = {"X-Access-Key": s.access_key}
    a, b = fresh_app(s, []), fresh_app(s, [])
    codes = [a.get("/api/patients/x", headers=hdr).status_code, b.get("/api/patients/x", headers=hdr).status_code,
             a.get("/api/patients/x", headers=hdr).status_code, b.get("/api/patients/x", headers=hdr).status_code]
    assert codes == [200, 200, 200, 429]


def test_pending_site_question_survives_coordinator_restart(settings):
    """Real Firestore checkpointer: the site asks a question, the coordinator app is replaced, the answer still lands."""
    import dataclasses
    import json
    from google.cloud import firestore
    from app import store
    from app.a2a_client import SiteClient
    from site_agent.server import RULES_FILE, FirestoreTaskStore, create_site_app, load_json
    from tests.fakes import FakeFirestore
    from tests.test_graph import DRAFT, FACTS

    site_app = create_site_app(load_json(RULES_FILE), lambda s, u: json.dumps(
        {"decision": "accepted", "question": "", "reason": "ok"}), FirestoreTaskStore(FakeFirestore()), "http://site.test", "tok")
    s = dataclasses.replace(settings, site_agent_urls=["http://site.test"], site_agent_token="tok")
    pid = f"P-INT-{uuid.uuid4().hex[:6]}"
    store.save_patient(firestore.Client(project=s.project_id), pid, "scrubbed", {**FACTS, "labs": []})

    def app_instance():
        http = httpx.Client(transport=ctgov_transport({}, by_id={"NCT07891234": study("NCT07891234")}))
        return TestClient(create_app(s, llm=FakeLLM({"draft_referral": DRAFT, "draft_site_answer": {"answer": "Within 2 months."}}),
                                     http=http, send_fn=lambda d, st: ["coordinator@example.org"],
                                     site_client=SiteClient(s, transport=httpx.ASGITransport(app=site_app))))
    first = app_instance()
    ref = first.post("/api/referrals", headers=KEY, json={"patient_id": pid, "nct_id": "NCT07891234"}).json()
    ref = first.post(f"/api/referrals/{ref['referral_id']}/decision", headers=KEY, json={"decision": "approve"}).json()
    assert ref["site"]["status"] == "site_question"
    del first
    second = app_instance()  # new process state, new checkpointer object
    done = second.post(f"/api/referrals/{ref['referral_id']}/site-answer", headers=KEY,
                       json={"decision": "send", "answer": "HbA1c 8.4%, within the last 2 months."}).json()
    assert done["site"]["status"] == "site_accepted"
