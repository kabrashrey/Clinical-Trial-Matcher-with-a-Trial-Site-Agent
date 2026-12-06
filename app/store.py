"""Long-term memory in Firestore (a4_patients with events, a4_referrals). Only de-identified text is stored."""
import time

PATIENTS, REFERRALS = "a4_patients", "a4_referrals"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# Save the de-identified note and extracted facts for a patient
def save_patient(db, patient_id: str, scrubbed_note: str, facts: dict) -> None:
    db.collection(PATIENTS).document(patient_id).set(
        {"scrubbed_note": scrubbed_note, "facts": facts, "updated_at": _now()}, merge=True)


# Append one history event for a patient (search, excluded, referred, rejected)
def record_event(db, patient_id: str, event_type: str, nct_id: str | None = None, reason: str = "",
                 extra: dict | None = None) -> None:
    db.collection(PATIENTS).document(patient_id).collection("events").document().set(
        {"type": event_type, "nct_id": nct_id, "reason": reason, "at": _now(), **(extra or {})})


def _events(db, patient_id: str) -> list[dict]:
    snaps = db.collection(PATIENTS).document(patient_id).collection("events").stream()
    return sorted((s.to_dict() for s in snaps), key=lambda e: e.get("at", ""))


# Load what we remember about a patient: facts, past searches, excluded/referred/rejected trials
def load_memory(db, patient_id: str) -> dict:
    snap = db.collection(PATIENTS).document(patient_id).get()
    patient = snap.to_dict() if snap.exists else {}
    events = _events(db, patient_id)
    by_type = lambda t: {e["nct_id"]: e.get("reason", "") for e in events if e["type"] == t and e.get("nct_id")}  # noqa: E731
    return {
        "facts": patient.get("facts"),
        "searches": [e for e in events if e["type"] == "search"][-5:],
        # every trial shown to the coordinator in an earlier search (for the "seen before" badge)
        "seen": sorted({n for e in events if e["type"] == "search" for n in e.get("shown", [])}),
        "excluded": by_type("excluded"),
        "referred": by_type("referred"),
        "rejected": by_type("rejected"),
        "site_accepted": by_type("site_accepted"),
        "site_declined": by_type("site_declined"),
        # latest events, newest first (memory card)
        "history": [{k: e.get(k) for k in ("type", "nct_id", "reason", "at")}
                    for e in reversed(events) if e["type"] != "search"][:30],
    }


# True if this patient was already referred to this trial
def already_referred(db, patient_id: str, nct_id: str) -> bool:
    return nct_id in load_memory(db, patient_id)["referred"]


# Trials not to show again for this patient
def skip_trials(memory: dict) -> set[str]:
    return (set(memory["excluded"]) | set(memory["referred"]) | set(memory["rejected"])
            | set(memory.get("site_declined", {})))


# Create or update a referral record
def save_referral(db, referral_id: str, data: dict) -> None:
    db.collection(REFERRALS).document(referral_id).set({**data, "updated_at": _now()}, merge=True)


# Read a referral record (None if missing)
def get_referral(db, referral_id: str) -> dict | None:
    snap = db.collection(REFERRALS).document(referral_id).get()
    return snap.to_dict() if snap.exists else None
