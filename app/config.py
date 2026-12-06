"""Settings for the trial matcher, read once from environment variables."""
import json
import os
from dataclasses import dataclass, field


def _list(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


@dataclass(frozen=True)
class Settings:
    project_id: str
    region: str
    # ChatGPT Edu (Codex backend, OAuth)
    codex_url: str
    codex_refresh_url: str
    codex_client_id: str
    cloud_model: str
    reasoning_effort: str
    codex_auth_secret: str
    codex_auth_file: str
    # Fallback providers (OpenAI-compatible chat completions)
    fallbacks: list[str]
    nim_base_url: str
    nim_model: str
    nim_extra: dict
    nim_api_key: str
    openai_base_url: str
    openai_model: str
    openai_api_key: str
    # Trials API
    ctgov_base_url: str
    # Access, limits, email
    access_key: str
    rate_per_minute: int
    rate_per_day: int
    smtp_host: str
    smtp_port: int
    smtp_user: str
    smtp_password: str
    referral_allowlist: list[str] = field(default_factory=list)
    # Agent loop
    # Trial-site agent (A2A)
    site_agent_urls: list[str] = field(default_factory=list)
    site_agent_token: str = ""
    site_use_id_token: bool = False
    max_rounds: int = 3
    trials_per_round: int = 6
    max_note_chars: int = 20000
    checkpoints_collection: str = "a4_checkpoints"


# Build Settings from the environment, with the defaults this project deploys with
def load_settings(env: dict | None = None) -> Settings:
    e = os.environ if env is None else env
    return Settings(
        project_id=e.get("GCP_PROJECT_ID", "csci599-agentic-ai"),
        region=e.get("A4_REGION", "us-central1"),
        codex_url=e.get("CODEX_URL", "https://chatgpt.com/backend-api/codex/responses"),
        codex_refresh_url=e.get("CODEX_REFRESH_URL", "https://auth.openai.com/oauth/token"),
        codex_client_id=e.get("CODEX_CLIENT_ID", "app_EMoamEEZ73f0CkXaXp7hrann"),
        cloud_model=e.get("CLOUD_MODEL", "gpt-6-astra"),
        reasoning_effort=e.get("REASONING_EFFORT", "low"),
        codex_auth_secret=e.get("CODEX_AUTH_SECRET", "a4-codex-auth"),
        codex_auth_file=os.path.expanduser(e.get("CODEX_AUTH_FILE", "")),
        fallbacks=_list(e.get("LLM_FALLBACKS", "nim,openai")),
        nim_base_url=e.get("NIM_BASE_URL", "https://integrate.api.nvidia.com/v1"),
        nim_model=e.get("NIM_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
        # "low" reasoning: best speed/quality trade-off for the site agent (evaluation report, F8)
        nim_extra=json.loads(e.get("NIM_EXTRA_BODY", '{"reasoning_effort": "low"}')),
        nim_api_key=e.get("NIM_API_KEY", ""),
        openai_base_url=e.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        openai_model=e.get("OPENAI_MODEL", "gpt-5-mini"),
        openai_api_key=e.get("OPENAI_API_KEY", ""),
        ctgov_base_url=e.get("CTGOV_BASE_URL", "https://clinicaltrials.gov/api/v2").rstrip("/"),
        access_key=e.get("ACCESS_KEY", ""),
        rate_per_minute=int(e.get("RATE_PER_MINUTE", "10")),
        rate_per_day=int(e.get("RATE_PER_DAY", "200")),
        smtp_host=e.get("SMTP_HOST", "smtp.gmail.com"),
        smtp_port=int(e.get("SMTP_PORT", "587")),
        smtp_user=e.get("SMTP_USER", ""),
        # Pasted app passwords can carry non-breaking spaces that smtplib rejects (F19)
        smtp_password="".join(e.get("SMTP_PASSWORD", "").split()),
        referral_allowlist=[a.lower() for a in _list(e.get("REFERRAL_ALLOWLIST", ""))],
        max_rounds=int(e.get("MAX_ROUNDS", "3")),
        site_agent_urls=_list(e.get("SITE_AGENT_URLS", "")),
        site_agent_token=e.get("SITE_AGENT_TOKEN", ""),
        site_use_id_token=e.get("SITE_USE_ID_TOKEN", "false").lower() == "true",
        trials_per_round=int(e.get("TRIALS_PER_ROUND", "6")),
    )
