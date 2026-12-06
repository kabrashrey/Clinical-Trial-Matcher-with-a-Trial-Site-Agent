"""Coordinator side of the A2A conversation with the trial-site intake agent."""
import asyncio

import httpx
from google.protobuf.json_format import MessageToDict, ParseDict

from a2a.client import ClientConfig, create_client
from a2a.helpers.proto_helpers import new_data_part, new_message, new_text_part
from a2a.types import AgentCard, Role, SendMessageRequest

from app.guardrails import GuardrailError, check_agent_card_endpoints, check_site_url

STATES = {"TASK_STATE_COMPLETED": "completed", "TASK_STATE_INPUT_REQUIRED": "input_required",
          "TASK_STATE_REJECTED": "rejected", "TASK_STATE_FAILED": "failed", "TASK_STATE_CANCELED": "canceled"}


class SiteError(Exception):
    pass


# Send one A2A message; the agent card is checked first (every endpoint must be allowlisted)
async def a2a_send(url: str, parts: list, headers: dict, task_id: str | None = None, context_id: str | None = None,
                   transport=None, timeout: float = 180, allowlist: list[str] | None = None) -> dict:
    # Credentials go only to the allowlisted url; what the card advertises is checked below
    async with httpx.AsyncClient(headers=headers, timeout=30, transport=transport) as cardc:
        r = await cardc.get(url.rstrip("/") + "/.well-known/agent-card.json")
        r.raise_for_status()
        raw = r.json()
    card = ParseDict(raw, AgentCard(), ignore_unknown_fields=True)
    endpoints = [i.url for i in card.supported_interfaces] + ([raw["url"]] if raw.get("url") else [])
    check_agent_card_endpoints(endpoints, allowlist or [url])
    async with httpx.AsyncClient(headers=headers, timeout=timeout, transport=transport) as hc:
        client = await create_client(card, ClientConfig(streaming=False, httpx_client=hc))
        msg = new_message(parts, role=Role.ROLE_USER, task_id=task_id, context_id=context_id)
        responses = [MessageToDict(r) async for r in client.send_message(SendMessageRequest(message=msg))]
    task = (responses[-1] if responses else {}).get("task")
    if not task:
        raise SiteError("the agent did not return a task")
    reply = task.get("status", {}).get("message", {}).get("parts", [])
    data = next((p["data"] for p in reply if isinstance(p.get("data"), dict)), {})
    return {"state": STATES.get(task["status"]["state"], task["status"]["state"]), "task_id": task["id"],
            "context_id": task["contextId"], "text": " ".join(p["text"] for p in reply if "text" in p), **data}


class SiteClient:
    """Talks to the allowlisted trial-site agent; tests pass an httpx transport for an in-process site."""

    def __init__(self, settings, transport=None):
        self.s, self.transport = settings, transport

    @property
    def url(self) -> str:
        if not self.s.site_agent_urls:
            raise SiteError("no trial-site agent is configured")
        url = self.s.site_agent_urls[0]
        check_site_url(url, self.s.site_agent_urls)
        return url

    def _headers(self, url: str) -> dict:
        headers = {"X-Site-Token": self.s.site_agent_token} if self.s.site_agent_token else {}
        if self.s.site_use_id_token:  # Cloud Run IAM identity token
            import google.auth.transport.requests
            from google.oauth2 import id_token
            headers["Authorization"] = "Bearer " + id_token.fetch_id_token(
                google.auth.transport.requests.Request(), url)
        return headers

    def _send(self, parts, task_id=None, context_id=None) -> dict:
        url = self.url
        try:
            return asyncio.run(a2a_send(url, parts, self._headers(url), task_id, context_id, self.transport,
                                        allowlist=self.s.site_agent_urls))
        except (SiteError, GuardrailError):
            raise
        except Exception as e:  # noqa: BLE001
            raise SiteError(f"site agent unreachable or refused the request ({type(e).__name__})") from e

    # Start a new A2A task with the de-identified referral
    def send_referral(self, payload: dict) -> dict:
        return self._send([new_data_part(payload)])

    # Answer the site's question on the same A2A task
    def answer(self, task_id: str, context_id: str, text: str) -> dict:
        return self._send([new_text_part(text)], task_id, context_id)
