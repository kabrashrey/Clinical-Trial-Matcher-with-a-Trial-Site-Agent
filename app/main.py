"""FastAPI entry point: web page, matching (streamed as SSE), referral approval, health."""
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Annotated, Literal

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from app import store
from app.config import load_settings
from app.graph import build_match_graph, build_referral_graph
from app.guardrails import check_access_key, fixed_window_hit
from app.llm import LLMError, LLMGateway
from app.mailer import send_referral

STATIC = Path(__file__).parent / "static"


# Write one structured log line (Cloud Logging reads JSON from stdout)
def log_event(event: str, severity: str = "INFO", **fields) -> None:
    print(json.dumps({"severity": severity, "event": event, **fields}, default=str), file=sys.stdout, flush=True)


class MatchRequest(BaseModel):
    patient_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")
    note: str = Field(min_length=20, max_length=20000)
    city: str | None = Field(default=None, max_length=60)


class ReferralRequest(BaseModel):
    patient_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")
    nct_id: str = Field(pattern=r"^NCT\d{8}$")


class SiteAnswerDecision(BaseModel):
    decision: Literal["send", "withdraw"]
    answer: str = Field(default="", max_length=2000)
    reason: str = Field(default="", max_length=500)


class Decision(BaseModel):
    decision: Literal["approve", "edit", "reject"]
    edited_body: str | None = Field(default=None, max_length=5000)
    reason: str = Field(default="", max_length=500)
    extra_recipients: list[Annotated[str, Field(max_length=254)]] = Field(default_factory=list, max_length=5)


# Build the app; tests inject fakes, production builds real clients
def create_app(settings=None, db=None, llm=None, http=None, checkpointer=None, send_fn=None,
               site_client=None) -> FastAPI:
    settings = settings or load_settings()
    http = http or httpx.Client(timeout=60, headers={"User-Agent": "a4-trial-matcher/1.0"})
    if db is None:
        from google.cloud import firestore
        db = firestore.Client(project=settings.project_id)
    if checkpointer is None:
        os.environ.setdefault("AGENTSTATE_QUIET", "1")
        from langgraph_checkpoint_firestore import FirestoreSaver
        checkpointer = FirestoreSaver(settings.project_id, settings.checkpoints_collection)
    llm = llm or LLMGateway(settings, http=httpx.Client(timeout=180))
    match_graph = build_match_graph(llm, http, db, settings)
    if site_client is None and settings.site_agent_urls:
        from app.a2a_client import SiteClient
        site_client = SiteClient(settings)
    referral_graph = build_referral_graph(llm, http, db, settings, checkpointer, send_fn or send_referral, site_client)
    app = FastAPI(title="Clinical-Trial Matcher")

    # Guardrail: access key + per-key rate limits on every /api route
    def guard(request: Request, x_access_key: str | None = Header(default=None)):
        if not check_access_key(x_access_key, settings.access_key):
            log_event("guardrail", "WARNING", check="access_key", path=request.url.path)
            raise HTTPException(401, "missing or wrong access key")
        key = "k-" + hashlib.sha256(x_access_key.encode()).hexdigest()[:16]
        if not (fixed_window_hit(db, key, settings.rate_per_minute, 60)
                and fixed_window_hit(db, key, settings.rate_per_day, 86400)):
            log_event("guardrail", "WARNING", check="rate_limit", path=request.url.path)
            raise HTTPException(429, "rate limit reached, try again later")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health():
        fallbacks = [f for f in settings.fallbacks
                     if (f == "nim" and settings.nim_api_key) or (f == "openai" and settings.openai_api_key)]
        # keep_fresh refreshes the ChatGPT login near expiry (daily scheduler ping)
        return {"ok": True, "llm_primary": llm.keep_fresh() if hasattr(llm, "keep_fresh") else {"ok": True},
                "llm_fallbacks_configured": fallbacks}

    @app.post("/api/match", dependencies=[Depends(guard)])
    def match(req: MatchRequest):
        def events():
            started, result = time.perf_counter(), {}
            log_event("match_start", patient_id=req.patient_id)
            try:
                for update in match_graph.stream({"patient_id": req.patient_id, "note": req.note, "city": req.city},
                                                 stream_mode="updates"):
                    for node, part in update.items():
                        result.update({k: v for k, v in (part or {}).items() if k in ("facts", "ranked", "plan", "blocked")})
                        for ev in (part or {}).get("trace", []):
                            log_event("trace", patient_id=req.patient_id, **ev)
                            yield f"data: {json.dumps({'type': 'step', 'node': node, 'event': ev}, default=str)}\n\n"
                ms = int((time.perf_counter() - started) * 1000)
                log_event("match_done", patient_id=req.patient_id, ms=ms, results=len(result.get("ranked", [])))
                yield f"data: {json.dumps({'type': 'result', 'ms': ms, **result}, default=str)}\n\n"
            except LLMError as e:
                log_event("match_error", "ERROR", error=str(e))
                yield f"data: {json.dumps({'type': 'error', 'error': 'LLM unavailable: ' + str(e)})}\n\n"
            except Exception as e:  # noqa: BLE001 - report it in the stream
                log_event("match_error", "ERROR", error=repr(e))
                yield f"data: {json.dumps({'type': 'error', 'error': type(e).__name__})}\n\n"
        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/api/patients/{patient_id}", dependencies=[Depends(guard)])
    def patient(patient_id: str):
        return store.load_memory(db, patient_id)

    # Referral as the UI sees it, plus who it can be sent to (the default inbox and the allowlist)
    def view(rid: str, ref: dict) -> dict:
        allowed = settings.referral_allowlist
        return {"referral_id": rid, **ref, "recipients": {"default": allowed[:1], "allowed": allowed}}

    @app.post("/api/referrals", dependencies=[Depends(guard)])
    def create_referral(req: ReferralRequest):
        rid = "R-" + uuid.uuid4().hex[:10]
        try:
            referral_graph.invoke({"referral_id": rid, "patient_id": req.patient_id, "nct_id": req.nct_id},
                                  {"configurable": {"thread_id": rid}})
        except LLMError as e:
            raise HTTPException(502, f"LLM unavailable: {e}") from e
        log_event("referral_created", referral_id=rid, nct_id=req.nct_id)
        return view(rid, store.get_referral(db, rid) or {})

    @app.get("/api/referrals/{rid}", dependencies=[Depends(guard)])
    def get_referral(rid: str):
        ref = store.get_referral(db, rid)
        if not ref:
            raise HTTPException(404, "no such referral")
        return view(rid, ref)

    @app.post("/api/referrals/{rid}/decision", dependencies=[Depends(guard)])
    def decide(rid: str, d: Decision):
        ref = store.get_referral(db, rid)
        if not ref:
            raise HTTPException(404, "no such referral")
        if ref.get("status") != "awaiting_approval":
            raise HTTPException(409, f"referral is {ref.get('status')}, not awaiting approval")
        referral_graph.invoke(Command(resume=d.model_dump()), {"configurable": {"thread_id": rid}})
        ref = store.get_referral(db, rid)
        log_event("referral_decision", referral_id=rid, decision=d.decision, status=ref.get("status"))
        return view(rid, ref)

    @app.post("/api/referrals/{rid}/site-answer", dependencies=[Depends(guard)])
    def site_answer(rid: str, d: SiteAnswerDecision):
        ref = store.get_referral(db, rid)
        if not ref:
            raise HTTPException(404, "no such referral")
        if (ref.get("site") or {}).get("status") != "site_question":
            raise HTTPException(409, "the site is not waiting for an answer on this referral")
        referral_graph.invoke(Command(resume=d.model_dump()), {"configurable": {"thread_id": rid}})
        ref = store.get_referral(db, rid)
        log_event("site_answer", referral_id=rid, decision=d.decision, site_status=(ref.get("site") or {}).get("status"))
        return view(rid, ref)

    @app.post("/api/referrals/{rid}/site-retry", dependencies=[Depends(guard)])
    def site_retry(rid: str):
        ref = store.get_referral(db, rid)
        if not ref:
            raise HTTPException(404, "no such referral")
        if not (ref.get("site") or {}).get("can_retry"):
            raise HTTPException(409, "this referral has no failed site conversation to retry")
        referral_graph.invoke(Command(resume={"decision": "retry"}), {"configurable": {"thread_id": rid}})
        ref = store.get_referral(db, rid)
        log_event("site_retry", referral_id=rid, site_status=(ref.get("site") or {}).get("status"))
        return view(rid, ref)

    return app


# Uvicorn entry point: `uvicorn app.main:app`
def __getattr__(name):
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
