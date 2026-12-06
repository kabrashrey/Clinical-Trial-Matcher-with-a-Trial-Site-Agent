"""Build the fixed TREC Clinical Trials 2022 sample (https://trec.nist.gov/data/trials2022.html).
qrels: 0 = not relevant, 1 = excluded, 2 = eligible. Trial records are fetched once, so every run screens the same text."""
import argparse
import json
import random
import re
import sys
from html import unescape
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import ctgov  # noqa: E402

DATA = Path(__file__).parent / "data"
BASE = "https://trec.nist.gov/data/trials/"


# Download a file once into evals/data/trec/
def download(name: str) -> str:
    path = DATA / "trec" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        r = httpx.get(BASE + name, timeout=60, headers={"User-Agent": "a4-trial-matcher-eval/1.0"})
        r.raise_for_status()
        path.write_bytes(r.content)
    return path.read_text()


# Parse topics XML into {topic_number: note text}
def parse_topics(xml: str) -> dict[str, str]:
    return {m.group(1): unescape(m.group(2)).strip()
            for m in re.finditer(r'<topic number="(\d+)">(.*?)</topic>', xml, re.S)}


# Parse qrels into {topic: {label: [nct ids]}}
def parse_qrels(text: str) -> dict[str, dict[int, list[str]]]:
    out: dict[str, dict[int, list[str]]] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 4:
            out.setdefault(parts[0], {}).setdefault(int(parts[3]), []).append(parts[2])
    return out


# Pick topics and, per topic, a fixed number of trials per label (seeded, reproducible)
def sample_pairs(topics: dict, qrels: dict, n_topics: int, per_label: dict[int, int], seed: int) -> list[dict]:
    rng = random.Random(seed)
    usable = sorted(t for t in topics if all(len(qrels.get(t, {}).get(lbl, [])) >= k for lbl, k in per_label.items()))
    pairs = []
    for t in sorted(rng.sample(usable, min(n_topics, len(usable))), key=int):
        for lbl, k in per_label.items():
            for nct in rng.sample(sorted(qrels[t][lbl]), k):
                pairs.append({"topic": t, "note": topics[t], "nct_id": nct, "label": lbl})
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topics", type=int, default=30)
    ap.add_argument("--per-label", default="2,2,1", help="eligible,excluded,not_relevant per topic")
    ap.add_argument("--seed", type=int, default=599)
    a = ap.parse_args()
    e, x, n = (int(v) for v in a.per_label.split(","))
    pairs = sample_pairs(parse_topics(download("topics2022.xml")), parse_qrels(download("qrels2022.txt")),
                         a.topics, {2: e, 1: x, 0: n}, a.seed)
    http = httpx.Client(timeout=60, headers={"User-Agent": "a4-trial-matcher-eval/1.0"})
    trials, missing = {}, []
    for nct in sorted({p["nct_id"] for p in pairs}):
        try:
            trials[nct] = ctgov.get_trial(http, "https://clinicaltrials.gov/api/v2", nct)
        except ctgov.TrialsError:
            missing.append(nct)
    pairs = [p for p in pairs if p["nct_id"] in trials]
    (DATA / "trec_pairs.json").write_text(json.dumps({"source": BASE, "seed": a.seed, "per_label": a.per_label,
                                                      "missing_trials": missing, "pairs": pairs}, indent=1))
    (DATA / "trec_trials.json").write_text(json.dumps(trials, indent=1))
    by = {lbl: sum(p["label"] == lbl for p in pairs) for lbl in (2, 1, 0)}
    print(f"{len(pairs)} pairs over {len({p['topic'] for p in pairs})} topics; by label {by}; missing {missing}")


if __name__ == "__main__":
    main()
