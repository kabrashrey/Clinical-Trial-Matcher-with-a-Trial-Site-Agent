"""LLM gateway: ChatGPT Edu first, then OpenAI-compatible fallbacks. Every call goes through complete_json()."""
import base64
import json
import os
import re
import threading
import time
import uuid

import httpx
from pydantic import BaseModel, ValidationError

from app.guardrails import assert_clean, wrap_untrusted


class LLMError(Exception):
    pass


# ---------- generic helpers ----------

# Read the latest version of a Secret Manager secret as text
def read_secret(project: str, name: str) -> str:
    from google.cloud import secretmanager
    client = secretmanager.SecretManagerServiceClient()
    path = f"projects/{project}/secrets/{name}/versions/latest"
    return client.access_secret_version(name=path).payload.data.decode("utf-8")


# Add a new version to an existing Secret Manager secret
def add_secret_version(project: str, name: str, data: str) -> None:
    from google.cloud import secretmanager
    client = secretmanager.SecretManagerServiceClient()
    client.add_secret_version(parent=f"projects/{project}/secrets/{name}", payload={"data": data.encode("utf-8")})


# Parse server-sent-event lines into the JSON objects carried in their "data:" fields
def parse_sse_events(lines) -> list[dict]:
    events = []
    for line in lines:
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            events.append(json.loads(payload))
        except ValueError:
            continue
    return events


# One chat-completions call to any OpenAI-compatible endpoint; returns (text, usage dict)
def openai_compatible_chat(http: httpx.Client, base_url: str, api_key: str, model: str,
                           system: str, user: str, extra: dict | None = None, timeout: float = 120) -> tuple[str, dict]:
    r = http.post(f"{base_url.rstrip('/')}/chat/completions", timeout=timeout,
                  headers={"Authorization": f"Bearer {api_key}"},
                  json={"model": model, "messages": [{"role": "system", "content": system},
                                                     {"role": "user", "content": user}], **(extra or {})})
    if r.status_code != 200:
        raise LLMError(f"{base_url} returned {r.status_code}")
    j = r.json()
    u = j.get("usage") or {}
    return j["choices"][0]["message"]["content"] or "", {"input_tokens": u.get("prompt_tokens", 0),
                                                         "output_tokens": u.get("completion_tokens", 0)}


# Turn a pydantic model into a strict JSON schema (all fields required, no extras)
def strict_schema(model: type[BaseModel]) -> dict:
    schema = model.model_json_schema()

    def fix(node):
        if isinstance(node, dict):
            node.pop("title", None)
            node.pop("default", None)
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"].keys())
            for v in node.values():
                fix(v)
        elif isinstance(node, list):
            for v in node:
                fix(v)
    fix(schema)
    return schema


# Pull the first {...} JSON object out of a model reply (models sometimes add prose around it)
def extract_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("no JSON object in reply")
    return json.loads(m.group(0))


def _jwt_exp(token: str) -> float:
    try:
        part = token.split(".")[1]
        part += "=" * (-len(part) % 4)
        return float(json.loads(base64.urlsafe_b64decode(part))["exp"])
    except (IndexError, KeyError, ValueError):
        return 0.0


# ---------- feature: the gateway ----------

class LLMGateway:
    def __init__(self, settings, http: httpx.Client | None = None, secret_io=None):
        self.s = settings
        self.http = http or httpx.Client(timeout=120)
        # secret_io = (read(name) -> str, write(name, data)); tests pass fakes
        self.secret_io = secret_io or (lambda n: read_secret(settings.project_id, n),
                                       lambda n, d: add_secret_version(settings.project_id, n, d))
        self._auth = None
        self._lock = threading.Lock()

    # ----- Codex OAuth tokens -----

    def _load_auth(self) -> dict:
        if self.s.codex_auth_file:
            with open(self.s.codex_auth_file) as f:
                return json.load(f)
        return json.loads(self.secret_io[0](self.s.codex_auth_secret))

    def _save_auth(self, auth: dict) -> None:
        data = json.dumps(auth, indent=2)
        if self.s.codex_auth_file:
            tmp = self.s.codex_auth_file + ".tmp"
            with open(tmp, "w") as f:
                f.write(data)
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.s.codex_auth_file)
        else:
            self.secret_io[1](self.s.codex_auth_secret, data)

    def auth_status(self) -> dict:
        try:
            auth = self._auth or self._load_auth()
            exp = _jwt_exp(auth["tokens"]["access_token"])
            return {"ok": exp > time.time(), "access_token_expires_in_h": round((exp - time.time()) / 3600, 1)}
        except Exception as e:  # noqa: BLE001 - health check must never raise
            return {"ok": False, "error": type(e).__name__}

    # Called by /health (daily via Cloud Scheduler): refresh the login before it expires on an idle app
    def keep_fresh(self, within_s: int = 2 * 86400) -> dict:
        try:
            if self._auth is None:
                self._auth = self._load_auth()
            if _jwt_exp(self._auth["tokens"]["access_token"]) < time.time() + within_s:
                self.refresh_tokens()
        except Exception as e:  # noqa: BLE001 - health check must never raise
            return {"ok": False, "error": type(e).__name__}
        return self.auth_status()

    # Refresh the OAuth tokens and persist them (the refresh token rotates on every refresh)
    def refresh_tokens(self) -> dict:
        with self._lock:
            latest = self._load_auth()
            # Another process may already have refreshed: use its token if it is newer and valid
            if self._auth and latest["tokens"]["access_token"] != self._auth["tokens"]["access_token"] \
                    and _jwt_exp(latest["tokens"]["access_token"]) > time.time() + 300:
                self._auth = latest
                return latest
            r = self.http.post(self.s.codex_refresh_url, timeout=30, json={
                "client_id": self.s.codex_client_id, "grant_type": "refresh_token",
                "refresh_token": latest["tokens"]["refresh_token"], "scope": "openid profile email"})
            if r.status_code != 200:
                raise LLMError(f"token refresh failed with {r.status_code}; re-run the codex login")
            j = r.json()
            for k in ("access_token", "id_token", "refresh_token"):
                if j.get(k):
                    latest["tokens"][k] = j[k]
            latest["last_refresh"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            self._save_auth(latest)
            self._auth = latest
            return latest

    def _tokens(self) -> dict:
        if self._auth is None:
            self._auth = self._load_auth()
        # Refresh a day before expiry so a quiet week never leaves an expired token
        if _jwt_exp(self._auth["tokens"]["access_token"]) < time.time() + 86400:
            self.refresh_tokens()
        return self._auth["tokens"]

    def _codex_call(self, instructions: str, user: str, schema: dict | None) -> tuple[str, dict]:
        body = {
            "model": self.s.cloud_model, "instructions": instructions,
            "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": user}]}],
            "tools": [], "tool_choice": "auto", "parallel_tool_calls": False,
            "reasoning": {"effort": self.s.reasoning_effort}, "store": False, "stream": True, "include": [],
        }
        if schema:
            body["text"] = {"format": {"type": "json_schema", "name": "out", "schema": schema, "strict": True}}
        for attempt in range(2):
            t = self._tokens()
            headers = {"Authorization": f"Bearer {t['access_token']}", "chatgpt-account-id": t["account_id"],
                       "OpenAI-Beta": "responses=experimental", "originator": "codex_cli_rs",
                       "session_id": str(uuid.uuid4()), "accept": "text/event-stream"}
            with self.http.stream("POST", self.s.codex_url, headers=headers, json=body, timeout=180) as r:
                if r.status_code == 401 and attempt == 0:
                    r.read()
                    self.refresh_tokens()
                    continue
                if r.status_code != 200:
                    r.read()
                    raise LLMError(f"codex returned {r.status_code}")
                events = parse_sse_events(r.iter_lines())
            text, usage = "", {}
            for ev in events:
                if ev.get("type") == "response.output_text.delta":
                    text += ev.get("delta", "")
                elif ev.get("type") == "response.completed":
                    u = ev.get("response", {}).get("usage") or {}
                    usage = {"input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0)}
                elif ev.get("type") in ("response.failed", "error"):
                    raise LLMError(f"codex stream error: {str(ev)[:200]}")
            return text, usage
        raise LLMError("codex unauthorized after refresh")

    def _providers(self):
        yield "codex", self.s.cloud_model
        for name in self.s.fallbacks:
            if name == "nim" and self.s.nim_api_key:
                yield "nim", self.s.nim_model
            elif name == "openai" and self.s.openai_api_key:
                yield "openai", self.s.openai_model

    def _call(self, provider: str, instructions: str, user: str, schema: dict) -> tuple[str, dict]:
        if provider == "codex":
            return self._codex_call(instructions, user, schema)
        base, key, model = ((self.s.nim_base_url, self.s.nim_api_key, self.s.nim_model) if provider == "nim"
                            else (self.s.openai_base_url, self.s.openai_api_key, self.s.openai_model))
        system = instructions + "\n\nReply with ONE JSON object only, matching this JSON schema:\n" + json.dumps(schema)
        return openai_compatible_chat(self.http, base, key, model, system, user,
                                      self.s.nim_extra if provider == "nim" else None)

    # One structured LLM step; blocks = [(label, text, patient|untrusted|trusted)]
    def complete_json(self, name: str, instructions: str, blocks: list[tuple[str, str, str]],
                      schema_model: type[BaseModel]):
        parts = []
        for label, text, kind in blocks:
            if kind == "patient":
                assert_clean(text)  # guardrail: identifiers never reach any provider
            parts.append(wrap_untrusted(label, text) if kind in ("patient", "untrusted") else f"## {label}\n{text}")
        user = "\n\n".join(parts)
        schema = strict_schema(schema_model)
        errors = []
        for provider, model in self._providers():
            for attempt in range(2):  # one retry on malformed JSON
                t0 = time.perf_counter()
                try:
                    text, usage = self._call(provider, instructions, user, schema)
                    obj = schema_model.model_validate(extract_json(text))
                except (ValueError, ValidationError) as e:
                    errors.append(f"{provider}: bad JSON ({type(e).__name__})")
                    continue
                except (LLMError, httpx.HTTPError) as e:
                    errors.append(f"{provider}: {e}")
                    break
                meta = {"step": name, "provider": provider, "model": model,
                        "ms": int((time.perf_counter() - t0) * 1000), **usage}
                return obj, meta
        raise LLMError("all LLM providers failed: " + "; ".join(errors))
