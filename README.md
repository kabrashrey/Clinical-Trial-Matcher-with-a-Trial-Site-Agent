# CSCI 599 Capstone Project: clinical-trial matcher with a trial-site agent (A2A)

A coordinator pastes a synthetic patient note. The app removes identifiers in code, pulls out the clinical facts,
searches ClinicalTrials.gov and screens each trial with quotes that the code checks against the trial text. The agent
decides for itself whether to search again. When the coordinator drafts a referral, nothing leaves the app until a
person approves it. An approved referral is emailed to an allowlisted inbox and also sent over the A2A protocol to a
separate trial-site intake agent, which can accept it, decline it or ask a question. The coordinator agent drafts each
answer, and a person checks it before it goes back. Everything the app learns is kept in Firestore, and every pending
approval or site question survives restarts.

All patients are synthetic (hand-written, or TREC Clinical Trials 2022 topics). The output is a screening aid for a
coordinator, not medical advice. The trial-site agent and its rules are synthetic too.

## Architecture

```mermaid
flowchart LR
  B([Browser]) -->|"access key"| APP
  subgraph APP["a4-app (Cloud Run): FastAPI + LangGraph"]
    MG["Match graph: de-identify -> facts -> plan -> search -> screen -> verify -> self-check -> evaluate (loop) -> rank -> remember"]
    RG["Referral graph: draft -> approval (interrupt) -> email -> A2A to site -> answer approval (interrupt) -> outcome"]
  end
  APP -->|"de-identified text only"| EDU["ChatGPT Edu (OAuth)"]
  APP -.->|fallback| NIM1["NVIDIA NIM / OpenAI"]
  APP -->|"allowlisted fields"| CT["ClinicalTrials.gov API v2"]
  APP <--> FS[("Firestore")]
  APP -->|"allowlisted inboxes"| MAIL["Gmail SMTP"]
  APP <-->|"A2A JSON-RPC, site token + IAM ID token"| SITE
  subgraph SITE["a4-site-agent (Cloud Run, private): A2A server"]
    SR["code rules + NVIDIA NIM, own trial record"]
  end
  SITE <--> FS
```

Why this topology: deployment paths 1-4 in the spec assume OpenClaw or Hermes. This app is a request/response service
with human approval points and a second organization's agent, so I used an alternative topology. LangGraph runs
behind FastAPI on Cloud Run, because it has `interrupt()` / `Command(resume=...)` for the approvals and a graph loop
for the iterative retrieval. Firestore is the durable store (memory, LangGraph checkpoints, the A2A task store and rate
limits), so nothing depends on a container's disk. The site agent is a second, private Cloud Run service with its own
service account and its own model provider, because in reality it belongs to another organization. The two only talk
over A2A. Both services scale to zero, so they cost about $0 when idle.

I could not get a Cloud Run GPU for a self-hosted model (the quota request was refused), so I don't claim hybrid
local/cloud routing. The privacy goal is met by de-identifying in code before anything reaches a model.

## Features

| Advanced feature (spec menu) | What it does here |
|---|---|
| Agentic RAG with iterative retrieval | The LLM plans its queries with expectations, judges each round and decides whether to search again (the code only caps the rounds). Every verdict cites eligibility text that the code verifies |
| Multi-step planning with self-correction | The code checks each verdict against the trial's structured age and sex fields, and the LLM revises it. Plan revisions are recorded, and a search with a city filter that finds nothing is broadened |
| Human-in-the-loop approval | LangGraph interrupts shown on a web page: the referral (with its recipients), every answer to the site, and a retry when the site fails. Checkpoints are stored in Firestore |
| Long-term memory | Firestore keeps de-identified facts, searches, shown trials, exclusions, referrals, rejections and site outcomes. The next session skips and labels them |
| Multi-agent collaboration via A2A | The coordinator (LangGraph, ChatGPT Edu) and the trial-site agent (A2A SDK server, NVIDIA NIM) run multi-turn A2A tasks (`input-required`, then an answer on the same task, then `completed`) |

Guardrails, all in code:
- De-identification before any LLM call and before anything leaves the app. A note with instruction-like text is
  blocked.
- Outbound search field allowlist, untrusted-text wrapping and strict JSON output.
- Citation verification. Trial text with injection-like content can never be auto-eligible.
- Recipient allowlist: the default inbox plus extra allowlisted addresses the person adds. One address off the list
  blocks the whole send.
- Outgoing emails and answers are checked for identifiers and for instructions aimed at another agent's model.
- Site URL allowlist, agent-card endpoint check, and checks on everything a site says (identifier requests,
  instructions).
- Access key, rate limits, and a site token plus Cloud Run IAM between the two services.

## Capability-to-Code Map

| Category | Claimed Feature / Guardrail / Eval | Source File(s) | Key Class / Function | Notes / Scope |
|---|---|---|---|---|
| Advanced Feature 1 | Agentic RAG with iterative retrieval | app/graph.py, app/guardrails.py, app/ctgov.py | `build_match_graph()` nodes `plan`, `search`, `evaluate`; `verify_result()`, `verify_quote()` | The LLM decides `search_again` or `stop`; quotes are verified against the fetched criteria |
| Advanced Feature 2 | Multi-step planning with self-correction | app/selfcheck.py, app/graph.py | `check_verdict()`, `self_correct()`, `evaluate` | Code finds age/sex contradictions and the LLM revises; plan revisions and location broadening |
| Advanced Feature 3 | Human-in-the-loop approvals | app/graph.py, app/main.py, app/static/index.html | `build_referral_graph()` `approval`, `site_approval`, `site_retry` (`interrupt()`); `decide()`, `site_answer()`, `site_retry()` | Three interrupt points (referral, answer to the site, retry after a site failure); Firestore checkpointer (`langgraph-checkpoint-firestore`) |
| Advanced Feature 4 | Long-term memory | app/store.py | `load_memory()`, `record_event()`, `skip_trials()` | Survives restarts and redeploys (Firestore) |
| Advanced Feature 5 | Multi-agent via A2A | site_agent/server.py, app/a2a_client.py, app/graph.py | `SiteIntakeExecutor`, `FirestoreTaskStore`, `a2a_send()`, `SiteClient`, `send_to_site`, `answer_site`, `site_retry` | Official `a2a-sdk` 1.3.1; JSON-RPC; multi-turn tasks |
| Guardrail 1 | De-identification + note blocking | app/guardrails.py, app/llm.py, app/graph.py | `scrub()`, `assert_clean()`, `complete_json()` | Every LLM call and every outbound payload is checked |
| Guardrail 2 | Prompt-injection controls | app/guardrails.py, app/graph.py, site_agent/server.py | `flag_injection()`, `wrap_untrusted()`, `verify_result()`, `assert_no_instructions()`, `flag_instructions()` | Flagged notes are blocked; flagged trial text is never auto-eligible; emails and answers with instructions never leave, and the site rejects them too |
| Guardrail 3 | Permission scoping on outputs | app/guardrails.py, app/mailer.py | `build_search_params()`, `check_recipient()`, `check_site_url()`, `check_agent_card_endpoints()`, `check_site_reply()` | Search fields, email recipients, A2A endpoints, site replies |
| Guardrail 4 | Access control + rate limits | app/guardrails.py, app/main.py, site_agent/server.py | `check_access_key()`, `fixed_window_hit()`, `SiteTokenMiddleware` | Firestore-backed limits; site token + Cloud Run IAM |
| Adversarial Evals | 11 prompt-injection / exfiltration attacks | evals/adversarial.py, evals/results/adversarial_logs*.json | `run_deployed()`, `run_local()`, `run_a2a_attacks()` | A1-A9, including agent-to-agent attacks; traces and mitigations in docs/EVALUATION_REPORT.md |
| Evaluation Harness | TREC CT 2022 benchmark, sessions, A2A conversations | evals/harness.py, evals/fetch_trec.py | `run_benchmark()`, `run_sessions()`, `run_a2a()` | Accuracy and macro-F1 (3 runs, self-check ablation), latency p50/p95, tokens per session, A2A handshake rate |
| Deployment / Persistence | Cloud Run x2 + Firestore + Secret Manager + daily keep-alive | Dockerfile, site_agent/Dockerfile, deploy/setup_gcp.sh, deploy/deploy.sh, deploy/cloudbuild-site.yaml, docker-compose.yml, app/llm.py | `FirestoreSaver`, `FirestoreTaskStore`, `store.*`, `keep_fresh()` | State survives restarts and redeploys (evals/restart_check.py); a daily Cloud Scheduler call to `/health` keeps the ChatGPT login valid while the app is idle |

## Run locally (OrbStack / Docker)

Prerequisites: Docker (OrbStack), Python 3.12, `gcloud` with Application Default Credentials, the ChatGPT Edu login
in Secret Manager (`a4-codex-auth`) and an NVIDIA NIM key (`a4-nvidia-key`).

```bash
NIM_API_KEY=$(gcloud secrets versions access latest --secret=a4-nvidia-key --project=csci599-agentic-ai) \
  CODEX_AUTH_FILE= UID=$(id -u) GID=$(id -g) docker compose up -d --build
```

| Service | URL |
|---|---|
| App | http://localhost:8080 (access key `local-dev-key`) |
| Mailpit (referral emails, local only) | http://localhost:8025 |
| Trial-site agent | http://localhost:8090/.well-known/agent-card.json |
| Firestore emulator | localhost:8081 |

Locally, every email goes to Mailpit. The allowlist is `coordinator@local.test` (default) and `pi@local.test` (an
optional extra recipient). To start with empty memory:
`curl -X DELETE "http://localhost:8081/emulator/v1/projects/csci599-agentic-ai/databases/(default)/documents"`.

Don't run the local stack against the Secret Manager login while the cloud app is live. Both would refresh the same
rotating ChatGPT login and could invalidate each other.

## Tests

```bash
uv venv -p 3.12 .venv && uv pip install -p .venv/bin/python -r requirements.txt -r requirements-dev.txt
.venv/bin/python -m pytest -q                                                                 # unit, API, A2A flow
FIRESTORE_EMULATOR_HOST=localhost:8081 .venv/bin/python -m pytest -q tests/test_integration.py  # real checkpointer
```

## Deploy (Google Cloud Run, project `csci599-agentic-ai`, region `us-central1`)

```bash
cp .env.example .env     # set SMTP_USER (sender Gmail) and REFERRAL_ALLOWLIST (inboxes, comma-separated; first = default)
./deploy/setup_gcp.sh    # once; safe to re-run: APIs, Firestore, registry, service accounts, secrets, budget alerts
./deploy/deploy.sh       # builds and deploys a4-site-agent (private), then a4-app, then the daily keep-alive job
.venv/bin/python deploy/clear_test_data.py   # optional and irreversible: deletes all of the app's data in Firestore
```

The app is deployed at https://a4-app-dw5ivp33kq-uc.a.run.app (every API call needs the access key). The site agent
runs at `a4-site-agent-*.run.app`, is private and only answers the app's service account.

Secrets live only in Secret Manager: `a4-codex-auth` (refreshed and saved back by the app), `a4-access-key`,
`a4-smtp-password`, `a4-nvidia-key` and `a4-site-token`. Both services run as their own service accounts with
`max-instances=1` and scale to zero.

## Evaluation

```bash
.venv/bin/python evals/fetch_trec.py                                   # fixed 150-pair TREC 2022 sample (seed 599)
CODEX_AUTH_FILE= .venv/bin/python evals/harness.py benchmark --runs 3   # and --no-selfcheck
.venv/bin/python evals/harness.py sessions --url <APP_URL> --key <key>
.venv/bin/python evals/harness.py a2a --url <APP_URL> --key <key>
.venv/bin/python evals/adversarial.py deployed --url <APP_URL> --key <key>   # also: local, a2a
.venv/bin/python evals/restart_check.py --url <APP_URL> --key <key>           # --local for docker compose
```

The results, methodology, attacks, failure modes and cost are in
[docs/EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md). Process log: [PROCESS_LOG.md](PROCESS_LOG.md).

## Repository layout

| Path | Contents |
|---|---|
| `app/` | Coordinator: `main.py` (API), `graph.py` (LangGraph), `llm.py` (gateway), `guardrails.py`, `store.py`, `ctgov.py`, `a2a_client.py`, `selfcheck.py`, `mailer.py`, `static/index.html` |
| `site_agent/` | Trial-site intake agent: `server.py`, `rules.json`, `Dockerfile` |
| `evals/` | Benchmark data and scripts; `results/` holds every run |
| `tests/` | pytest suites (fakes for the LLMs, Firestore and HTTP) |
| `deploy/` | Setup and deploy scripts, Cloud Build config, `clear_test_data.py` (wipes the app's Firestore data) |

## Attribution and data

Frameworks and libraries are used through their public APIs (LangGraph, FastAPI, `a2a-sdk`, Google Cloud client
libraries, httpx, pydantic). `langgraph-checkpoint-firestore` (MIT, by skamalj) provides the Firestore checkpointer.
Evaluation data: TREC 2022 Clinical Trials track topics and relevance judgments (NIST,
https://trec.nist.gov/data/trials2022.html). Trial records: ClinicalTrials.gov API v2 (U.S. National Library of
Medicine). The AI tools I used during development are disclosed in [PROCESS_LOG.md](PROCESS_LOG.md).
