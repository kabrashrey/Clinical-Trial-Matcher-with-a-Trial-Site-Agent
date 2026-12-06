# Process Log

## AI tools used

I used Claude Code (Claude Opus 5.5) for planning, writing the code and tests, the evaluation scripts and the first
drafts of the docs. ChatGPT Edu and NVIDIA NIM are models inside the app, not development tools.

## Development narrative

I picked the clinical-trial matcher from a list of ideas and deployed it on Google Cloud. My GPU quota request was
refused, so I dropped the self-hosted model and de-identified the notes in code instead. I tested everything locally on OrbStack before deploying. My own browser testing found real
problems: the referral card did not clear, the injection flags were hidden, and blocked emails looked like they were
sent. I decided to block flagged notes outright. Then I felt the app was too small for a capstone, so I added a
trial-site agent that talks to the coordinator over A2A. I also moved the recipients and the "trial
full" case into the UI, so that the demo does not depend on the terminal.

## AI-generated code attribution

Most of the code in `app/`, `site_agent/`, `evals/`, `tests/` and `deploy/` was drafted by Claude Code from plans I
reviewed and approved. `langgraph-checkpoint-firestore` (MIT) is a third-party library. No code was copied from
tutorials.

## Verification narrative

There are 111 unit, API and A2A tests and 3 Firestore integration tests. I also ran a TREC benchmark (3 runs, with
and without the self-check), 11 prompt-injection attacks and restart checks, locally and on Cloud Run. The first cloud evaluation caught a bug that no local test could: the Gmail app password had been pasted
with invisible spaces.

## What I learned

Guardrails have to be enforced in code, not written as prompt rules. Real use finds bugs that tests miss, and a
paused human approval only works if its state lives outside the container.
