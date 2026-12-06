import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from evals.fetch_trec import parse_qrels, parse_topics, sample_pairs  # noqa: E402
from evals.harness import classification_metrics, percentile, run_once  # noqa: E402
from tests.fakes import FakeLLM, study  # noqa: E402
from app.ctgov import normalize  # noqa: E402


def test_classification_metrics():
    gold = ["likely_eligible", "not_eligible", "not_relevant", "likely_eligible"]
    pred = ["likely_eligible", "likely_eligible", "not_relevant", "needs_review"]
    m = classification_metrics(gold, pred, ["likely_eligible", "not_eligible", "not_relevant"])
    assert m["accuracy"] == 0.5
    assert m["per_class"]["likely_eligible"] == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 2}
    assert m["per_class"]["not_relevant"]["f1"] == 1.0 and m["per_class"]["not_eligible"]["f1"] == 0.0


def test_percentile():
    assert percentile([1, 2, 3, 4], 0.5) == 2.5 and percentile([5], 0.95) == 5 and percentile([], 0.5) == 0.0


def test_trec_parsing_and_seeded_sampling():
    topics = parse_topics('<topics><topic number="1">\nA 19-year-old &quot;x&quot;\n</topic>'
                          '<topic number="2">B</topic></topics>')
    assert topics == {"1": 'A 19-year-old "x"', "2": "B"}
    qrels = parse_qrels("1 0 NCT00000001 2\n1 0 NCT00000002 1\n1 0 NCT00000003 0\n2 0 NCT00000004 2\n")
    assert qrels["1"] == {2: ["NCT00000001"], 1: ["NCT00000002"], 0: ["NCT00000003"]}
    pairs = sample_pairs(topics, qrels, 5, {2: 1, 1: 1, 0: 1}, seed=1)
    assert [p["nct_id"] for p in pairs] == ["NCT00000001", "NCT00000002", "NCT00000003"]  # topic 2 lacks labels
    assert pairs == sample_pairs(topics, qrels, 5, {2: 1, 1: 1, 0: 1}, seed=1)


def test_run_once_uses_app_pipeline():
    facts = {"age": 58, "sex": "female", "conditions": ["t2d"], "labs": [], "medications": [], "history": [],
             "city": None}
    llm = FakeLLM({"extract_facts": facts, "screen": {
        "verdict": "likely_eligible", "reason_type": "none", "unknowns": [], "summary": "s",
        "citations": [{"quote": "HbA1c >= 7.5%", "kind": "inclusion", "patient_fact": "8.4"}]}})
    trials = {"NCT00000001": normalize(study("NCT00000001")), "NCT00000002": normalize(study("NCT00000002"))}
    pairs = [{"topic": "1", "note": "58F T2D", "nct_id": "NCT00000001", "label": 2},
             {"topic": "1", "note": "58F T2D", "nct_id": "NCT00000002", "label": 1}]
    out = run_once(llm, pairs, trials, selfcheck=True, workers=1)
    m = out["metrics"]
    assert m["n"] == 2 and m["accuracy"] == 0.5 and m["citation_verified_rate"] == 1.0 and m["coverage"] == 1.0
    assert m["eligible_kept_rate"] == 1.0
