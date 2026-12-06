"""Self-check: compare an LLM screening verdict with the trial's structured fields."""

POSITIVE = {"likely_eligible", "needs_review"}


# Return contradictions between a verdict and the trial's age/sex fields (empty list = consistent)
def check_verdict(facts: dict, trial: dict, verdict: dict) -> list[str]:
    problems = []
    age, sex = facts.get("age"), (facts.get("sex") or "unknown").lower()
    lo, hi, tsex = trial.get("min_age"), trial.get("max_age"), (trial.get("sex") or "ALL").upper()
    age_out = age is not None and ((lo is not None and age < lo) or (hi is not None and age > hi))
    sex_out = sex in ("female", "male") and tsex in ("FEMALE", "MALE") and sex.upper() != tsex
    v, reason = verdict.get("verdict"), verdict.get("reason_type")

    if v in POSITIVE and age_out:
        problems.append(f"verdict is {v} but patient age {age} is outside the trial's structured range "
                        f"{lo if lo is not None else 'any'}-{hi if hi is not None else 'any'} years")
    if v in POSITIVE and sex_out:
        problems.append(f"verdict is {v} but the trial enrolls only {tsex} participants and the patient is {sex}")
    # Opposite direction: rejected for age/sex when the structured fields say the patient fits
    if v == "not_eligible" and reason == "age" and age is not None and not age_out:
        problems.append(f"verdict says not eligible because of age, but age {age} is inside the structured range "
                        f"{lo if lo is not None else 'any'}-{hi if hi is not None else 'any'} years")
    if v == "not_eligible" and reason == "sex" and sex in ("female", "male") and not sex_out:
        problems.append(f"verdict says not eligible because of sex, but the trial accepts {tsex}")
    return problems
