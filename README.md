# Agentic Study Material & Quiz Generator

Upload course material → multi-agent **CrewAI** crews write cited notes + quizzes → deterministic checks, an **Accuracy Reviewer** and an
independent **A2A specialist process** verify them against the source → conflicts/unsupported content are revised or escalated →
a **teacher must approve** → **n8n** stores the approved output and e-mails it → the backend **independently verifies receipt** in the mailbox.

```
Streamlit ──(webhook)──► n8n #1 ──► FastAPI /run ──► LangGraph ────────────────────────────────────────────────┐
                                                     ingest_retrieve → analyze → generate_quiz → specialist ─A2A─► Specialist (own process, :9100)
                                                          ▲                                        │
                                              revise ◄────┤◄──── review (programmatic + Accuracy Reviewer + 3-agent conflict resolution)
                                                          │            │ verified            │ unresolved / limit reached
                                                          │            ▼                     ▼
                                                          │      human_approval       human_escalation      (LangGraph interrupt, durable in SQLite)
                                                          │            └──── teacher: approve / reject / modify ────┘
                                                      modify ◄── modifications        reject_end ◄── rejected        finalize ◄── approved
                                                                                                                         │
FastAPI ──(webhook)──► n8n #2: fetch approved output → build mail → write file → record storage → SMTP send → report status
Backend poller ──► Mailpit REST API (or IMAP): finds the token in the subject + approved content hash in the body ⇒ `verified`
```

## Requirement map

| Requirement | Where |
|---|---|
| CrewAI, ≥3 distinct agents | `app/agents/content_analyst.py`, `quiz_creator.py`, `accuracy_reviewer.py` (+ external specialist). Real multi-agent crews: quiz crew = Analyst→Creator with task context; conflict crew = Creator→Analyst→Reviewer debate |
| LangGraph routing + shared state | `app/workflow/{state,nodes,graph,runner}.py` – conditional edges, bounded loops, `interrupt()` human gates, SQLite checkpointer |
| A2A to a separate process | `specialist/server.py` (Agent Card + JSON-RPC `message/send`, `tasks/get`), client `app/a2a_client.py`; PID of the remote process is stored per call |
| n8n trigger / store / email | `n8n/workflows/01_trigger_generation.json`, `02_store_and_email.json` |
| Verified email receipt | `app/delivery.py` – queries the mailbox API (Mailpit) / IMAP for the unique token **and** the approved content hash; n8n's status is stored only as `n8n_status` |
| RAG + citations | `app/rag/*` – pypdf/docx/pptx/md extraction keeping **page + section**, FAISS, cosine relevance, `[S12] doc, p.3, § Deadlocks` citations |
| Grounding enforcement | `app/verify/checks.py` – citation ids must exist, evidence quote must be found in cited text, MCQ answer ∈ options, retrieval similarity ≥ `MIN_RELEVANCE`; otherwise flagged `unsupported` |
| Escalate missing evidence / conflicts | `review` node → `human_escalation`; reasons shown in the UI |
| Programmatic approval | (1) graph can only reach `finalize` via a teacher decision, (2) `finalize` re-checks approval + content hash, (3) **SQLite trigger** `trg_final_requires_approval` refuses any `final_outputs` row without the latest approval of identical content, (4) `/approved-output` returns 403 otherwise, (5) n8n Code node refuses unapproved payloads |
| Approval status + timestamp | table `approvals` (`status`, `reviewer`, `decided_at`, `content_hash`) |
| Local LLM or API | `LLM_MODEL` via litellm: Ollama, OpenAI, Anthropic, Gemini … |
| GUI | Streamlit `frontend/app.py` |

## 1. Install

Prerequisites: Python 3.10–3.12, Docker (for n8n + Mailpit), and either [Ollama](https://ollama.com) (`ollama pull llama3.1:8b`) or an LLM API key.

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then edit: API_KEY, A2A_TOKEN, LLM_MODEL (+ provider key)
python scripts/make_sample_pdf.py                         # (sample PDF is already included)
```

Local-LLM tip: 8B models are workable but slower/less reliable at strict JSON; use a bigger model or an API model for the best demo
(`LLM_MODEL=openai/gpt-4o-mini` or `anthropic/claude-sonnet-4-5`, `LLM_BASE_URL=` empty). Use a *different* `SPECIALIST_MODEL` for real independence.
Low-resource machine? `EMBEDDING_PROVIDER=hash` needs no model download (lower retrieval quality; lower `MIN_RELEVANCE`≈0.12).

## 2. Run

```bash
mkdir -p data/n8n_files/approved && chmod -R 777 data/n8n_files
docker compose up -d                      # n8n :5678 (http://localhost:5678)  +  Mailpit :8025 (test inbox UI/API)
./scripts/start_all.sh                    # specialist :9100, backend :8000, Streamlit :8501
```
(or three terminals: `uvicorn specialist.server:app --port 9100`, `uvicorn app.main:app --port 8000`, `streamlit run frontend/app.py`)

### n8n one-time setup
Compose imports the SMTP credential (`SMTP Mailpit` → host `mailpit:1025`) and both workflows and tries to activate them. Open http://localhost:5678, create the owner account, then check:
1. **Workflows** → both `StudyGen …` workflows exist and the **Active** toggle is on (switch it on if not – production webhooks only work when active).
2. Workflow 2 → *Send Email (SMTP)* node → credential `SMTP Mailpit` selected.
3. If you prefer manual import: *Import from file* with the JSON files in `n8n/workflows/` and create an SMTP credential (host `mailpit`, port `1025`, SSL off, no auth).
4. Workflows read `BACKEND_URL` / `BACKEND_API_KEY` from n8n's env (set by compose, from your `.env` `API_KEY`). If n8n runs outside Docker, set them yourself.

Check: `curl -X POST localhost:5678/webhook/study-generate -H 'content-type: application/json' -d '{"job_id":"nonexistent"}'` should return a 404 from the backend (proves n8n → backend).

### Use the app
Streamlit → *Upload & generate* (the button posts to the **n8n webhook**, which calls the backend) → *Teacher review* (notes, quiz, citations, reviewer/specialist findings, flags, conflicts, A2A calls; Approve / Request modifications / Reject) → *Jobs, delivery & logs* (shows `n8n reported: sent` **and** `Independent mailbox verification: VERIFIED`, link to Mailpit).
You can independently confirm in Mailpit (http://localhost:8025) or run `python scripts/verify_email.py <job_id>`.

Real Gmail instead of Mailpit: create an SMTP credential in n8n (app password), set `MAILBOX_PROVIDER=imap`, `IMAP_*`, `TEST_INBOX=<that gmail>`.

## 3. Tests

```bash
pytest -q          # 15 offline tests, ~10 s
```
These run the real FastAPI app, LangGraph graph (interrupts, checkpoints), CrewAI object graphs, FAISS retrieval, SQLite trigger and a **real separate A2A server process**.
Only the LLM text generation is replaced by a deterministic stub, and n8n+Mailpit by a tiny HTTP test double – so they prove the plumbing, not LLM quality.

### The five demonstration scenarios (real LLM + real n8n + Mailpit)
```bash
python scripts/run_scenarios.py          # writes reports/scenarios.md  (add --direct to bypass the n8n generate webhook)
python scripts/run_scenarios.py 3        # a single scenario
```
| # | What happens | How to see it |
|---|---|---|
| 1 | Upload PDF+MD → notes/quiz with citations → teacher approves → n8n stores JSON in `data/n8n_files/approved/` and sends mail → receipt verified in Mailpit | job status `delivered`, `deliveries.verified=1` |
| 2 | `inject_faults: ["unsupported","wrong_answer"]` plants an off-material question + a wrong answer into the generated quiz (test harness, `app/verify/faults.py`). Detected by checks/reviewer/specialist → *2a* revision loop fixes/replaces; *2b* with `max_revisions=0` → escalation to teacher | UI flags 🚩, `revisions` table |
| 3 | `os_handout_conflicting.txt` contradicts the lecture notes (3 vs 4 deadlock conditions); `contested_fact` plants a question on it → reviewer/specialist disagree or sources conflict → 3-agent resolution attempt → unresolved → escalation | `conflicts` table, ⚔️ panel |
| 4 | Teacher rejects → no `final_outputs` row, no delivery, `/approved-output` → 403, nothing in Mailpit | script asserts all |
| 5 | Agent Card fetched, raw JSON-RPC `message/send` with a wrong answer, specialist PID ≠ caller PID | `specialist/logs/specialist.log`, `a2a_calls` |

The UI has the same fault-injection selector (“Test harness”) for live demos. Planted items go through exactly the same pipeline as genuine ones.

## 4. Design notes & limits (read before the viva)

* **Grounding is layered**: LLM writes only with passage IDs → IDs/quotes are validated deterministically → retrieval-similarity gate → Accuracy Reviewer (LLM) → independent specialist (LLM, other process/model). Citation strings are rendered from the DB (`doc, p.N, § section`), never typed by an LLM.
* **Disagreement** = reviewer verdict vs specialist verdict (confidence ≥ 0.6) or reviewer-detected contradictions between passages. Resolution = Quiz Creator defends → Content Analyst re-checks wider evidence → Reviewer adjudicates; only a *clear* resolution clears it, otherwise the teacher decides.
* **Bounded loops**: `MAX_REVISIONS` (per cycle), `MAX_RESOLUTION_ATTEMPTS`, `MAX_TEACHER_REVISIONS`, LLM/A2A/HTTP retries with backoff (`tenacity`), JSON re-ask limit.
* **Specialist down** ⇒ (default `SPECIALIST_REQUIRED=true`) escalated to the teacher rather than silently skipped.
* **A2A**: implemented directly on the wire protocol (Agent Card at `/.well-known/agent-card.json`, JSON-RPC 2.0 `message/send` / `tasks/get`, task + artifact objects, bearer token) to avoid SDK version drift; swap in `a2a-sdk` if your course requires the SDK.
* The “store” step is real: n8n writes the approved JSON to `data/n8n_files/approved/<job>.json` and reports the path back (`final_outputs.stored_path`); the approved rows also live in SQLite.
* Approval is bound to a content hash; “Approve but remove flagged items” creates a new version first, so what the teacher approved is exactly what is mailed (hash appears in the e-mail and is checked by the verifier).
* PDFs must have a text layer (no OCR). Scanned PDFs are rejected with a clear error.
* Honest status of this repo: the unit/integration suite passes (15/15). The full stack with a live LLM, n8n and Mailpit must be exercised on your machine with `run_scenarios.py` – LLM-dependent behaviour (e.g. whether a given conflict is *resolved* vs *escalated*) varies by model.
* SQLite schema: `app/schema.sql` (jobs, documents, chunks, content_versions, review_findings, conflicts, a2a_calls, revisions, approvals, final_outputs + trigger, deliveries, job_events).

## 5. Repository layout
```
app/            FastAPI backend, DB, RAG, agents, LangGraph workflow, delivery/verification
specialist/     independent A2A service (own process, own LLM config)
frontend/       Streamlit teacher UI
n8n/            importable workflows + SMTP credential seed;  docker-compose.yml runs n8n + Mailpit
sample_materials/  OS lecture PDF (3 pages), supplement (md), conflicting handout (txt)
scripts/        start_all.sh, run_scenarios.py, verify_email.py, make_sample_pdf.py
tests/          15 offline tests (real graph/API/A2A process; stubbed LLM)
```
