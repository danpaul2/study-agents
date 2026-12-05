"""End-to-end through the real FastAPI app + LangGraph + CrewAI object graph + real A2A subprocess.
Only the LLM text generation (crew kickoff) is stubbed; everything else is real."""
import os
import sqlite3
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.stubs import stub_kickoff

SAMPLES = Path(__file__).resolve().parent.parent / "sample_materials"
H = {"X-API-Key": "test-key"}


@pytest.fixture()
def client(monkeypatch, specialist_proc, fake_n8n_mailpit):
    monkeypatch.setattr("app.agents.crew_utils.kickoff_text", stub_kickoff)
    from app.main import app
    with TestClient(app) as c:
        yield c


def _upload(c, files, options=None):
    fs = [("files", (f, (SAMPLES / f).read_bytes())) for f in files]
    r = c.post("/api/jobs", files=fs, data={"title": "OS", "options": __import__("json").dumps(options or {})}, headers=H)
    assert r.status_code == 200, r.text
    return r.json()["job_id"]


def _wait(c, jid, statuses, timeout=90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = c.get(f"/api/jobs/{jid}", headers=H).json()
        if s["status"] in statuses:
            return s
        time.sleep(0.5)
    raise AssertionError(f"timeout; last status {s['status']} err={s.get('error')}")


def test_requires_api_key(client):
    assert client.get("/api/jobs").status_code == 401


def test_success_path_approve_store_email_verified(client):
    jid = _upload(client, ["os_lecture_notes.pdf", "os_supplement.md"])
    assert client.post(f"/api/jobs/{jid}/run", headers=H).status_code == 200
    _wait(client, jid, {"awaiting_teacher"})
    rv = client.get(f"/api/jobs/{jid}/review", headers=H).json()
    assert rv["notes"]["sections"] and rv["quiz"]["questions"] and rv["citations"]
    assert all(q["citations"] for q in rv["quiz"]["questions"])
    assert rv["a2a_calls"] and rv["a2a_calls"][0]["status"] == "completed"
    assert rv["a2a_calls"][0]["specialist_pid"] != os.getpid()          # separate process
    assert client.get(f"/api/jobs/{jid}/approved-output", headers=H).status_code == 403   # not approved yet
    d = client.post(f"/api/jobs/{jid}/decision", json={"decision": "approved", "reviewer": "Ms. Rao"}, headers=H)
    assert d.status_code == 200
    s = _wait(client, jid, {"delivered", "delivery_unverified", "delivery_failed"})
    assert s["status"] == "delivered", s
    assert s["delivery"]["verified"] == 1 and s["delivery"]["mailbox_message_id"]
    out = client.get(f"/api/jobs/{jid}/approved-output", headers=H).json()
    assert out["approved"] and out["approval"]["reviewer"] == "Ms. Rao"
    assert any("os_lecture_notes.pdf, p." in src for sec in out["notes"]["sections"] for p in sec["key_points"] for src in p["sources"])


def test_rejection_is_not_finalized_or_emailed(client, fake_n8n_mailpit):
    jid = _upload(client, ["os_lecture_notes.pdf"])
    before = len(fake_n8n_mailpit.state.mailbox)
    client.post(f"/api/jobs/{jid}/run", headers=H)
    _wait(client, jid, {"awaiting_teacher"})
    client.post(f"/api/jobs/{jid}/decision", json={"decision": "rejected", "comments": "no"}, headers=H)
    s = _wait(client, jid, {"rejected"})
    assert s["final_output"] is False and s["delivery"] is None
    assert len(fake_n8n_mailpit.state.mailbox) == before
    assert client.get(f"/api/jobs/{jid}/approved-output", headers=H).status_code == 403


def test_unsupported_question_is_revised_then_approved(client):
    jid = _upload(client, ["os_lecture_notes.pdf", "os_supplement.md"], {"inject_faults": ["unsupported", "wrong_answer"]})
    client.post(f"/api/jobs/{jid}/run", headers=H)
    _wait(client, jid, {"awaiting_teacher"})
    rv = client.get(f"/api/jobs/{jid}/review", headers=H).json()
    assert rv["revisions"], "revision loop should have run"
    assert not any(q.get("injected_fault") and q["question"].startswith("In which year") for q in rv["quiz"]["questions"])
    assert rv["pending"]["kind"] == "approval"


def test_unsupported_escalates_when_revision_budget_is_zero(client):
    jid = _upload(client, ["os_lecture_notes.pdf"], {"inject_faults": ["unsupported"], "max_revisions": 0})
    client.post(f"/api/jobs/{jid}/run", headers=H)
    _wait(client, jid, {"awaiting_teacher"})
    rv = client.get(f"/api/jobs/{jid}/review", headers=H).json()
    assert rv["pending"]["kind"] == "escalation" and rv["flagged"]
    # teacher can approve while removing flagged items -> new version, approval bound to it
    client.post(f"/api/jobs/{jid}/decision", json={"decision": "approved", "remove_flagged": True}, headers=H)
    s = _wait(client, jid, {"delivered", "delivery_unverified", "delivery_failed"})
    assert s["status"] == "delivered"
    out = client.get(f"/api/jobs/{jid}/approved-output", headers=H).json()
    assert not any("Linux" in q["question"] for q in out["quiz"]["questions"])


def test_source_conflict_is_resolved_or_escalated_to_teacher(client):
    jid = _upload(client, ["os_lecture_notes.pdf", "os_handout_conflicting.txt"], {"inject_faults": ["contested_fact"]})
    client.post(f"/api/jobs/{jid}/run", headers=H)
    _wait(client, jid, {"awaiting_teacher"})
    rv = client.get(f"/api/jobs/{jid}/review", headers=H).json()
    assert rv["pending"]["kind"] == "escalation"
    assert any(c["status"] == "unresolved" for c in rv["conflicts"])


def test_modification_request_loops_back_then_limit(client):
    jid = _upload(client, ["os_lecture_notes.pdf"])
    client.post(f"/api/jobs/{jid}/run", headers=H)
    _wait(client, jid, {"awaiting_teacher"})
    r = client.post(f"/api/jobs/{jid}/decision", json={"decision": "modifications_requested", "comments": ""}, headers=H)
    assert r.status_code == 400        # comments required
    client.post(f"/api/jobs/{jid}/decision", json={"decision": "modifications_requested", "comments": "more on deadlocks"}, headers=H)
    time.sleep(1)
    _wait(client, jid, {"awaiting_teacher"})
    rv = client.get(f"/api/jobs/{jid}/review", headers=H).json()
    assert any(v["created_by"] == "teacher_modification" for v in rv["versions"])


def test_db_trigger_blocks_unapproved_finalization(client):
    from app import db
    jid = db.create_job("x", {})
    with pytest.raises(sqlite3.IntegrityError):
        db.insert_final_output(jid, 1, "deadbeef", {}, {})
    db.add_approval(jid, "rejected", "t", "", 1, "deadbeef", False)
    with pytest.raises(sqlite3.IntegrityError):
        db.insert_final_output(jid, 1, "deadbeef", {}, {})
    db.add_approval(jid, "approved", "t", "", 1, "deadbeef", False)
    with pytest.raises(sqlite3.IntegrityError):          # approved a different hash
        db.insert_final_output(jid, 1, "other", {}, {})
    db.insert_final_output(jid, 1, "deadbeef", {}, {})   # ok
