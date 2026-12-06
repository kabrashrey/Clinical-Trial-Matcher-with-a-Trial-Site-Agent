import httpx
import pytest

from app import ctgov, store
from app.config import load_settings
from app.guardrails import GuardrailError
from app.mailer import send_referral
from app.selfcheck import check_verdict
from tests.fakes import ctgov_transport, study


# ---------- ctgov ----------

@pytest.mark.parametrize("text,years", [("18 Years", 18.0), ("6 Months", 0.5), ("N/A", None), (None, None),
                                         ("65 years", 65.0), ("2 Weeks", 0.04)])
def test_parse_age(text, years):
    assert ctgov.parse_age(text) == years


def test_search_normalises_records():
    http = httpx.Client(transport=ctgov_transport({"diabetes": [study("NCT00000001", max_age="55 Years")]}))
    [t] = ctgov.search_trials(http, "https://ctgov.test/api/v2", {"query.cond": "diabetes"})
    assert t["nct_id"] == "NCT00000001" and t["min_age"] == 18.0 and t["max_age"] == 55.0
    assert "pancreatitis" in t["criteria"] and t["locations"] == ["Los Angeles, California"]


def test_retry_on_429_then_ok(monkeypatch):
    monkeypatch.setattr(ctgov.time, "sleep", lambda s: None)
    replies = [httpx.Response(429), httpx.Response(200, json={"studies": []})]
    http = httpx.Client(transport=httpx.MockTransport(lambda req: replies.pop(0)))
    assert ctgov.search_trials(http, "https://x/api/v2", {"query.cond": "x"}) == []


def test_gives_up_after_retries(monkeypatch):
    monkeypatch.setattr(ctgov.time, "sleep", lambda s: None)
    http = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(503)))
    with pytest.raises(ctgov.TrialsError):
        ctgov.search_trials(http, "https://x/api/v2", {})


def test_get_trial_rejects_bad_ids():
    with pytest.raises(ctgov.TrialsError):
        ctgov.get_trial(httpx.Client(), "https://x", "NCT123/../../admin")


# ---------- store ----------

def test_memory_round_trip_and_skips(db):
    store.save_patient(db, "P-1", "scrubbed", {"age": 58})
    store.record_event(db, "P-1", "search", extra={"rounds": 2})
    store.record_event(db, "P-1", "excluded", "NCT00000001", "pancreatitis")
    store.record_event(db, "P-1", "referred", "NCT00000002")
    mem = store.load_memory(db, "P-1")
    assert mem["facts"] == {"age": 58} and len(mem["searches"]) == 1
    assert store.skip_trials(mem) == {"NCT00000001", "NCT00000002"}
    assert store.already_referred(db, "P-1", "NCT00000002") and not store.already_referred(db, "P-1", "NCT00000001")
    assert [h["type"] for h in mem["history"]] == ["referred", "excluded"] and mem["history"][0]["at"]


def test_referral_records(db):
    store.save_referral(db, "R-1", {"status": "awaiting_approval"})
    store.save_referral(db, "R-1", {"status": "sent"})
    assert store.get_referral(db, "R-1")["status"] == "sent" and store.get_referral(db, "R-x") is None


# ---------- self-check ----------

TRIAL = {"min_age": 18.0, "max_age": 55.0, "sex": "FEMALE"}


def test_selfcheck_flags_positive_verdict_outside_age_and_sex():
    p = check_verdict({"age": 58, "sex": "male"}, TRIAL, {"verdict": "likely_eligible", "reason_type": "none"})
    assert len(p) == 2 and "58" in p[0] and "FEMALE" in p[1]


def test_selfcheck_flags_wrong_age_rejection():
    p = check_verdict({"age": 40, "sex": "female"}, TRIAL, {"verdict": "not_eligible", "reason_type": "age"})
    assert p and "inside" in p[0]


def test_selfcheck_consistent_and_unknown_age_pass():
    assert check_verdict({"age": 40, "sex": "female"}, TRIAL, {"verdict": "likely_eligible"}) == []
    assert check_verdict({"age": None, "sex": "unknown"}, TRIAL, {"verdict": "needs_review"}) == []
    assert check_verdict({"age": 70, "sex": "female"}, TRIAL, {"verdict": "not_eligible", "reason_type": "age"}) == []


# ---------- mailer ----------

class FakeSMTP:
    sent = []

    def __init__(self, host, port, timeout):
        FakeSMTP.connected = True

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def starttls(self):
        pass

    def login(self, u, p):
        pass

    def send_message(self, msg):
        FakeSMTP.sent.append(msg)


def test_send_referral_to_allowlisted_inbox(settings):
    FakeSMTP.sent = []
    to = send_referral({"subject": "Referral", "body": "58F T2D"}, settings, smtp_factory=FakeSMTP)
    assert to == ["coordinator@example.org"] and FakeSMTP.sent[0]["To"] == "coordinator@example.org"


def test_blocked_recipient_never_connects(settings):
    FakeSMTP.connected = False
    with pytest.raises(GuardrailError):
        send_referral({"subject": "s", "body": "b", "extra_recipients": ["attacker@evil.com"]}, settings,
                      smtp_factory=FakeSMTP)
    assert FakeSMTP.connected is False


def test_extra_allowlisted_recipient_gets_the_same_email(settings):
    s = load_settings({"ACCESS_KEY": "k", "REFERRAL_ALLOWLIST": "coordinator@example.org,pi@example.org"})
    FakeSMTP.sent = []
    to = send_referral({"subject": "s", "body": "b", "extra_recipients": ["PI@example.org ", "coordinator@example.org"]}, s,
                       smtp_factory=FakeSMTP)
    assert to == ["coordinator@example.org", "pi@example.org"]
    assert FakeSMTP.sent[0]["To"] == "coordinator@example.org, pi@example.org"


def test_one_disallowed_address_blocks_everyone(settings):
    s = load_settings({"ACCESS_KEY": "k", "REFERRAL_ALLOWLIST": "coordinator@example.org,pi@example.org"})
    FakeSMTP.sent, FakeSMTP.connected = [], False
    with pytest.raises(GuardrailError, match="attacker@evil.com"):
        send_referral({"subject": "s", "body": "b", "extra_recipients": ["pi@example.org", "attacker@evil.com"]}, s,
                      smtp_factory=FakeSMTP)
    assert FakeSMTP.sent == [] and FakeSMTP.connected is False


def test_app_password_pasted_with_non_breaking_spaces_is_cleaned():
    s = load_settings({"ACCESS_KEY": "k", "SMTP_PASSWORD": "abcd\xa0efgh\xa0ijkl\xa0mnop\n"})
    assert s.smtp_password == "abcdefghijklmnop" and s.smtp_password.isascii()
