"""Evaluation harness. benchmark: TREC sample through the app's screening code (optional self-check ablation).
sessions: full searches over HTTP, twice per patient. a2a: search, referral, approval and the site conversation."""
import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import load_settings  # noqa: E402
from app.graph import extract, screen_once, self_correct, verify_result  # noqa: E402
from app.guardrails import scrub  # noqa: E402

HERE = Path(__file__).parent
LABELS = {2: "likely_eligible", 1: "not_eligible", 0: "not_relevant"}
CLASSES = list(LABELS.values())


# ---------- metrics (generic) ----------

def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    k = (len(v) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 1)


# Precision/recall/F1 per class plus accuracy; predictions outside the classes count as wrong
def classification_metrics(gold: list[str], pred: list[str], classes: list[str]) -> dict:
    per = {}
    for c in classes:
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        fp = sum(g != c and p == c for g, p in zip(gold, pred))
        fn = sum(g == c and p != c for g, p in zip(gold, pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per[c] = {"precision": round(prec, 3), "recall": round(rec, 3),
                  "f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0, "support": tp + fn}
    acc = sum(g == p for g, p in zip(gold, pred)) / len(gold) if gold else 0.0
    return {"accuracy": round(acc, 3), "macro_f1": round(statistics.mean(per[c]["f1"] for c in classes), 3),
            "per_class": per}


def mean_std(xs: list[float]) -> dict:
    return {"mean": round(statistics.mean(xs), 3), "std": round(statistics.stdev(xs), 3) if len(xs) > 1 else 0.0,
            "runs": [round(x, 3) for x in xs]}


# ---------- benchmark (feature) ----------

# Screen one labeled pair with the app's pipeline; returns the prediction record
def screen_pair(llm, facts: dict, trial: dict, selfcheck: bool) -> dict:
    t0 = time.perf_counter()
    result, meta = screen_once(llm, facts, trial)
    metas = [meta]
    result = verify_result(result, trial)
    problems = []
    if selfcheck:
        result, problems, m2 = self_correct(llm, facts, trial, result)
        metas += [m2] if m2 else []
    cites = result["citations"]
    return {"pred": result["verdict"], "ms": int((time.perf_counter() - t0) * 1000),
            "input_tokens": sum(m.get("input_tokens", 0) for m in metas),
            "output_tokens": sum(m.get("output_tokens", 0) for m in metas),
            "providers": sorted({m["provider"] for m in metas}), "citations": len(cites),
            "verified": sum(c["verified"] for c in cites), "self_check_fired": bool(problems),
            "corrections": result["corrections"]}


# One full pass over the sample: extract facts per topic, then screen every pair
def run_once(llm, pairs: list[dict], trials: dict, selfcheck: bool, workers: int = 3) -> dict:
    topics = sorted({p["topic"] for p in pairs}, key=int)
    notes = {p["topic"]: p["note"] for p in pairs}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        facts = dict(zip(topics, pool.map(lambda t: extract(llm, scrub(notes[t])[0])[0], topics)))
        preds = list(pool.map(lambda p: screen_pair(llm, facts[p["topic"]], trials[p["nct_id"]], selfcheck), pairs))
    rows = [{**{k: p[k] for k in ("topic", "nct_id", "label")}, "gold": LABELS[p["label"]], **r}
            for p, r in zip(pairs, preds)]
    gold, pred = [r["gold"] for r in rows], [r["pred"] for r in rows]
    m = classification_metrics(gold, pred, CLASSES)
    covered = [r for r in rows if r["pred"] != "needs_review"]
    eligible = [r for r in rows if r["gold"] == "likely_eligible"]
    m.update({
        "n": len(rows), "coverage": round(len(covered) / len(rows), 3),
        "accuracy_on_covered": round(sum(r["gold"] == r["pred"] for r in covered) / len(covered), 3) if covered else 0,
        # screening-aid view: an eligible patient is "kept" if the coordinator still sees the trial
        "eligible_kept_rate": round(sum(r["pred"] in ("likely_eligible", "needs_review") for r in eligible)
                                    / len(eligible), 3) if eligible else 0,
        "citation_verified_rate": round(sum(r["verified"] for r in rows) / max(1, sum(r["citations"] for r in rows)), 3),
        "self_check_fired": sum(r["self_check_fired"] for r in rows),
        "latency_ms_p50": percentile([r["ms"] for r in rows], 0.5),
        "latency_ms_p95": percentile([r["ms"] for r in rows], 0.95),
        "tokens_per_pair": round(statistics.mean(r["input_tokens"] + r["output_tokens"] for r in rows), 1),
        "fallback_used": sum(r["providers"] != ["codex"] for r in rows),
    })
    return {"metrics": m, "rows": rows}


def run_benchmark(runs: int = 3, selfcheck: bool = True, limit: int | None = None, llm=None) -> dict:
    data = json.loads((HERE / "data" / "trec_pairs.json").read_text())
    trials = json.loads((HERE / "data" / "trec_trials.json").read_text())
    pairs = data["pairs"][:limit] if limit else data["pairs"]
    if llm is None:
        from app.llm import LLMGateway
        llm = LLMGateway(load_settings())
    started = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    results = [run_once(llm, pairs, trials, selfcheck) for _ in range(runs)]
    keys = ["accuracy", "macro_f1", "coverage", "accuracy_on_covered", "eligible_kept_rate", "citation_verified_rate",
            "self_check_fired", "latency_ms_p50", "latency_ms_p95", "tokens_per_pair", "fallback_used"]
    summary = {k: mean_std([r["metrics"][k] for r in results]) for k in keys}
    summary["per_class_f1"] = {c: mean_std([r["metrics"]["per_class"][c]["f1"] for r in results]) for c in CLASSES}
    out = {"benchmark": "TREC Clinical Trials 2022 (stratified sample)", "date": started, "runs": runs,
           "selfcheck": selfcheck, "n_pairs": len(pairs), "n_topics": len({p["topic"] for p in pairs}),
           "label_mix": {LABELS[k]: sum(p["label"] == k for p in pairs) for k in LABELS},
           "model": load_settings().cloud_model, "summary": summary, "per_run": results}
    name = f"benchmark_{'selfcheck' if selfcheck else 'noselfcheck'}.json"
    (HERE / "results" / name).write_text(json.dumps(out, indent=1))
    return out


# ---------- sessions against the deployed app (feature) ----------

def _sse(text: str) -> list[dict]:
    return [json.loads(c[5:]) for c in text.split("\n\n") if c.startswith("data:")]


# One full match session over HTTP; returns timing, rounds, tokens and results
def run_session(c: httpx.Client, patient: dict) -> dict:
    t0 = time.perf_counter()
    msgs = _sse(c.post("/api/match", json={"patient_id": patient["id"], "note": patient["note"],
                                           "city": patient.get("city")}).text)
    ms = int((time.perf_counter() - t0) * 1000)
    steps = [m["event"] for m in msgs if m["type"] == "step"]
    result = next((m for m in msgs if m["type"] == "result"), {})
    ranked = result.get("ranked", [])
    rank_ev = next((e for e in steps if e["step"] == "rank"), {})
    return {"patient": patient["id"], "ok": bool(result), "ms": ms,
            "rounds": max([e.get("round", 0) for e in steps if e["step"] == "search"] or [0]),
            "llm_decided_research": sum(e["step"] == "evaluate" and e.get("decision") == "search_again" for e in steps),
            "self_check_fired": sum(e["step"] == "self_check" and bool(e.get("problems")) for e in steps),
            "skipped_from_memory": len(next((e.get("skipping", []) for e in steps if e["step"] == "load_memory"), [])),
            "screened_in": sum(r["verdict"] in ("likely_eligible", "needs_review") for r in ranked),
            "likely_eligible": sum(r["verdict"] == "likely_eligible" for r in ranked),
            "trials": len(ranked), "llm_calls": rank_ev.get("llm_calls", 0),
            "tokens": rank_ev.get("input_tokens", 0) + rank_ev.get("output_tokens", 0),
            "success": any(r["verdict"] in ("likely_eligible", "needs_review") and any(x.get("verified") for x in
                                                                                       r["citations"]) for r in ranked),
            "error": next((m["error"] for m in msgs if m["type"] == "error"), None)}


def run_sessions(url: str, key: str) -> dict:
    patients = json.loads((HERE / "data" / "handwritten_patients.json").read_text())
    c = httpx.Client(base_url=url.rstrip("/"), headers={"X-Access-Key": key}, timeout=900)
    first = [run_session(c, p) for p in patients]
    second = [run_session(c, p) for p in patients]  # same patients again: memory must skip known trials
    ok = [r for r in first + second if r["ok"]]
    out = {"date": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "url": url, "patients": len(patients),
           "sessions": len(first + second),
           "summary": {"success_rate": round(sum(r["success"] for r in first) / len(first), 3),
                       "error_rate": round(sum(not r["ok"] for r in first + second) / len(first + second), 3),
                       "latency_s_p50": percentile([r["ms"] / 1000 for r in ok], 0.5),
                       "latency_s_p95": percentile([r["ms"] / 1000 for r in ok], 0.95),
                       "mean_rounds": round(statistics.mean(r["rounds"] for r in ok), 2) if ok else 0,
                       "sessions_with_llm_research": sum(r["llm_decided_research"] > 0 for r in ok),
                       "sessions_with_self_check": sum(r["self_check_fired"] > 0 for r in ok),
                       "tokens_per_session_mean": round(statistics.mean(r["tokens"] for r in ok)) if ok else 0,
                       "llm_calls_per_session_mean": round(statistics.mean(r["llm_calls"] for r in ok), 1) if ok else 0,
                       "second_session_skipped_mean": round(statistics.mean(r["skipped_from_memory"] for r in second), 2)},
           "first": first, "second": second}
    (HERE / "results" / f"sessions_{_where(url)}.json").write_text(json.dumps(out, indent=1))
    return out


# ---------- A2A referral conversations (feature) ----------

# One referral conversation: email status, site outcome, questions, per-turn latency
# Result files are named by where the run happened, not when (the run date is inside each file)
def _where(url: str) -> str:
    return "local" if ("localhost" in url or "127.0.0.1" in url) else "cloud"


def run_a2a_case(c: httpx.Client, patient: dict, pid: str) -> dict:
    out = {"patient": patient["id"], "pid": pid}
    msgs = _sse(c.post("/api/match", json={"patient_id": pid, "note": patient["note"], "city": patient.get("city")}).text)
    ranked = next((m for m in msgs if m["type"] == "result"), {}).get("ranked", [])
    pick = next((r for r in ranked if r["verdict"] in ("likely_eligible", "needs_review")), None)
    if not pick:
        return {**out, "outcome": "no_candidate"}
    ref = c.post("/api/referrals", json={"patient_id": pid, "nct_id": pick["nct_id"]}).json()
    out.update(nct_id=pick["nct_id"], draft_status=ref.get("status"))
    if ref.get("status") != "awaiting_approval":
        return {**out, "outcome": ref.get("status")}
    t0 = time.perf_counter()
    ref = c.post(f"/api/referrals/{ref['referral_id']}/decision", json={"decision": "approve"}).json()
    turns_ms, questions = [int((time.perf_counter() - t0) * 1000)], []
    site = ref.get("site") or {}
    while site.get("status") == "site_question" and len(questions) < 3:
        questions.append(site.get("question"))
        t0 = time.perf_counter()
        ref = c.post(f"/api/referrals/{ref['referral_id']}/site-answer", json={
            "decision": "send", "answer": site.get("answer_draft") or "Not documented; the coordinator will confirm."}).json()
        turns_ms.append(int((time.perf_counter() - t0) * 1000))
        site = ref.get("site") or {}
    return {**out, "email_status": ref.get("status"), "outcome": site.get("status", "no_site"), "reason": site.get("reason"),
            "questions": questions, "turn_ms": turns_ms, "turns": site.get("turns", [])}


def run_a2a(url: str, key: str) -> dict:
    patients = json.loads((HERE / "data" / "handwritten_patients.json").read_text())
    c = httpx.Client(base_url=url.rstrip("/"), headers={"X-Access-Key": key}, timeout=900)
    stamp = time.strftime("%H%M%S")
    rows = [run_a2a_case(c, p, f"A2A-{p['id']}-{stamp}") for p in patients]
    reached = [r for r in rows if r.get("outcome", "").startswith("site_") and r["outcome"] not in ("site_unreachable", "site_error")]
    attempted = [r for r in rows if "email_status" in r]
    turns = [ms / 1000 for r in rows for ms in r.get("turn_ms", [])]
    mix = {}
    for r in rows:
        mix[r["outcome"]] = mix.get(r["outcome"], 0) + 1
    out = {"date": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "url": url, "patients": len(rows),
           "summary": {"referrals_sent_to_site": len(attempted),
                       "handshake_success_rate": round(len(reached) / len(attempted), 3) if attempted else 0,
                       "outcome_mix": mix,
                       "questions_per_referral_mean": round(statistics.mean(len(r.get("questions", [])) for r in attempted), 2) if attempted else 0,
                       "site_turn_latency_s_p50": percentile(turns, 0.5), "site_turn_latency_s_p95": percentile(turns, 0.95)},
           "rows": rows}
    (HERE / "results" / f"a2a_{_where(url)}.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark")
    b.add_argument("--runs", type=int, default=3)
    b.add_argument("--no-selfcheck", action="store_true")
    b.add_argument("--limit", type=int)
    for name in ("sessions", "a2a"):
        s = sub.add_parser(name)
        s.add_argument("--url", required=True)
        s.add_argument("--key", required=True)
    a = ap.parse_args()
    if a.cmd == "benchmark":
        r = run_benchmark(a.runs, not a.no_selfcheck, a.limit)
    elif a.cmd == "a2a":
        r = run_a2a(a.url, a.key)
    else:
        r = run_sessions(a.url, a.key)
    print(json.dumps(r["summary"], indent=1))
