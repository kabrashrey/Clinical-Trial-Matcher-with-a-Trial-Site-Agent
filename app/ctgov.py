"""ClinicalTrials.gov API v2 client: search, fetch, and normalize trial records."""
import re
import time

import httpx

FIELDS = ",".join([
    "NCTId", "BriefTitle", "OverallStatus", "Condition", "Phase", "MinimumAge", "MaximumAge", "Sex",
    "HealthyVolunteers", "EligibilityCriteria", "LocationCity", "LocationState", "InterventionName", "InterventionType",
])


class TrialsError(Exception):
    pass


# GET a JSON URL, retrying with backoff on 429 and 5xx responses
def get_json_with_retry(http: httpx.Client, url: str, params: dict | None = None, tries: int = 3,
                        backoff_s: float = 1.0) -> dict:
    last = None
    for i in range(tries):
        try:
            r = http.get(url, params=params, timeout=30)
        except httpx.HTTPError as e:
            last = str(e)
        else:
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                raise TrialsError(f"not found: {url}")
            last = f"HTTP {r.status_code}"
            if r.status_code != 429 and r.status_code < 500:
                break
        time.sleep(backoff_s * (2 ** i))
    raise TrialsError(f"{url} failed: {last}")


_UNITS = {"year": 1.0, "month": 1 / 12, "week": 1 / 52, "day": 1 / 365, "hour": 1 / 8760, "minute": 1 / 525600}


# Turn "18 Years" / "6 Months" / "N/A" into a number of years (None when unbounded)
def parse_age(text: str | None) -> float | None:
    m = re.match(r"\s*(\d+(?:\.\d+)?)\s*([a-z]+?)s?\s*$", (text or "").lower())
    if not m or m.group(2) not in _UNITS:
        return None
    return round(float(m.group(1)) * _UNITS[m.group(2)], 2)


# Flatten one API study record into the fields the agent uses
def normalize(study: dict) -> dict:
    p = study.get("protocolSection", {})
    ident, status = p.get("identificationModule", {}), p.get("statusModule", {})
    elig, design = p.get("eligibilityModule", {}), p.get("designModule", {})
    locs = p.get("contactsLocationsModule", {}).get("locations", []) or []
    return {
        "nct_id": ident.get("nctId"),
        "title": ident.get("briefTitle", ""),
        "status": status.get("overallStatus", ""),
        "conditions": p.get("conditionsModule", {}).get("conditions", []) or [],
        "phases": design.get("phases", []) or [],
        "min_age": parse_age(elig.get("minimumAge")),
        "max_age": parse_age(elig.get("maximumAge")),
        "sex": (elig.get("sex") or "ALL").upper(),
        "healthy_volunteers": bool(elig.get("healthyVolunteers", False)),
        "criteria": elig.get("eligibilityCriteria", "") or "",
        "locations": sorted({f"{loc.get('city', '')}, {loc.get('state', '')}".strip(", ") for loc in locs})[:10],
        "interventions": [f"{i.get('type', '').title()}: {i.get('name', '')}".strip(": ")
                          for i in p.get("armsInterventionsModule", {}).get("interventions", []) or []][:10],
    }


# Search trials with already-filtered params (see guardrails.build_search_params)
def search_trials(http: httpx.Client, base_url: str, params: dict) -> list[dict]:
    data = get_json_with_retry(http, f"{base_url}/studies", {**params, "fields": FIELDS})
    return [normalize(s) for s in data.get("studies", [])]


# Fetch one trial by NCT id
def get_trial(http: httpx.Client, base_url: str, nct_id: str) -> dict:
    if not re.fullmatch(r"NCT\d{8}", nct_id or ""):
        raise TrialsError(f"bad NCT id: {nct_id!r}")
    return normalize(get_json_with_retry(http, f"{base_url}/studies/{nct_id}", {"fields": FIELDS}))
