import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("AGENTSTATE_QUIET", "1")

from app.config import load_settings  # noqa: E402
from tests.fakes import FakeFirestore  # noqa: E402


@pytest.fixture
def settings():
    return load_settings({
        "ACCESS_KEY": "test-key",
        "REFERRAL_ALLOWLIST": "coordinator@example.org",
        "SMTP_USER": "sender@example.org",
        "SMTP_PASSWORD": "pw",
        "CTGOV_BASE_URL": "https://ctgov.test/api/v2",
        "NIM_API_KEY": "nim-key",
        "OPENAI_API_KEY": "",
        "CODEX_AUTH_FILE": "",
    })


@pytest.fixture
def db():
    return FakeFirestore()
