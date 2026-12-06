"""Small in-memory stand-ins used by the tests (Firestore, LLM)."""
import copy
import json

from google.cloud.firestore_v1.transforms import Increment


class FakeSnapshot:
    def __init__(self, doc_id, data):
        self.id = doc_id
        self._data = data

    @property
    def exists(self):
        return self._data is not None

    def to_dict(self):
        return copy.deepcopy(self._data)


class FakeDoc:
    def __init__(self, store, path):
        self._store, self._path = store, path
        self.id = path.split("/")[-1]

    def get(self):
        return FakeSnapshot(self.id, self._store.docs.get(self._path))

    def set(self, data, merge=False):
        cur = copy.deepcopy(self._store.docs.get(self._path) or {}) if merge else {}
        for k, v in data.items():
            if isinstance(v, Increment):
                cur[k] = cur.get(k, 0) + v.value
            else:
                cur[k] = copy.deepcopy(v)
        self._store.docs[self._path] = cur

    def update(self, data):
        self.set(data, merge=True)

    def delete(self):
        self._store.docs.pop(self._path, None)

    def collection(self, name):
        return FakeCollection(self._store, f"{self._path}/{name}")


class FakeCollection:
    def __init__(self, store, path):
        self._store, self._path = store, path

    def document(self, doc_id=None):
        if doc_id is None:
            self._store.counter += 1
            doc_id = f"auto{self._store.counter:05d}"
        return FakeDoc(self._store, f"{self._path}/{doc_id}")

    def stream(self):
        prefix = self._path + "/"
        for path in sorted(self._store.docs):
            rest = path[len(prefix):]
            if path.startswith(prefix) and "/" not in rest:
                yield FakeSnapshot(rest, self._store.docs[path])


class FakeFirestore:
    """Supports the subset of the Firestore client that app/store.py and guardrails use."""

    def __init__(self):
        self.docs, self.counter = {}, 0

    def collection(self, name):
        return FakeCollection(self, name)


class FakeLLM:
    """Returns queued replies per call name; records every call for assertions."""

    def __init__(self, replies: dict):
        self.replies = {k: list(v) if isinstance(v, list) else v for k, v in replies.items()}
        self.calls = []

    def complete_json(self, name, instructions, blocks, schema_model):
        self.calls.append({"name": name, "instructions": instructions, "blocks": blocks})
        r = self.replies[name]
        reply = r.pop(0) if isinstance(r, list) else r
        if callable(reply):
            reply = reply(blocks)
        obj = schema_model.model_validate(reply)
        return obj, {"provider": "fake", "model": "fake", "input_tokens": 10, "output_tokens": 5, "ms": 1}


def dumps(o):
    return json.dumps(o, sort_keys=True)


def study(nct, title="A trial", status="RECRUITING", min_age="18 Years", max_age=None, sex="ALL",
          criteria="Inclusion Criteria:\n* Type 2 diabetes\n* HbA1c >= 7.5%\nExclusion Criteria:\n* History of pancreatitis"):
    """One ClinicalTrials.gov v2 study record in the API's JSON shape."""
    elig = {"minimumAge": min_age, "sex": sex, "healthyVolunteers": False, "eligibilityCriteria": criteria}
    if max_age:
        elig["maximumAge"] = max_age
    return {"protocolSection": {
        "identificationModule": {"nctId": nct, "briefTitle": title},
        "statusModule": {"overallStatus": status},
        "conditionsModule": {"conditions": ["Type 2 Diabetes"]},
        "designModule": {"phases": ["PHASE3"]},
        "eligibilityModule": elig,
        "contactsLocationsModule": {"locations": [{"city": "Los Angeles", "state": "California"}]},
    }}


def ctgov_transport(by_condition: dict, by_id: dict | None = None, calls: list | None = None):
    """httpx MockTransport serving /studies searches (keyed by query.cond) and /studies/{id}."""
    import httpx

    def handler(request):
        if calls is not None:
            calls.append(request)
        path = request.url.path
        if path.endswith("/studies"):
            cond = request.url.params.get("query.cond", "")
            return httpx.Response(200, json={"studies": by_condition.get(cond, [])})
        nct = path.rsplit("/", 1)[-1]
        if by_id and nct in by_id:
            return httpx.Response(200, json=by_id[nct])
        return httpx.Response(404, json={})
    return httpx.MockTransport(handler)
