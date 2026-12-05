"""Normalisation of LLM output into strict schemas + deterministic id assignment + rendering."""
from __future__ import annotations

from app.rag.store import citation

DIFFS = {"easy", "medium", "hard"}
TYPES = {"mcq", "true_false", "short_answer"}


def _cites(x) -> list[str]:
    if isinstance(x, str):
        x = [x]
    return [str(c).strip().strip("[]") for c in (x or []) if str(c).strip()]


def normalize_notes(raw: dict) -> dict:
    sections = []
    for i, s in enumerate(raw.get("sections", []) or [], start=1):
        pts = [{"id": f"n{i}.{j}", "text": str(p.get("text", "")).strip(), "citations": _cites(p.get("citations"))}
               for j, p in enumerate(s.get("key_points", []) or [], start=1) if isinstance(p, dict) and p.get("text")]
        defs = [{"id": f"n{i}.d{j}", "term": str(d.get("term", "")).strip(),
                 "definition": str(d.get("definition", "")).strip(), "citations": _cites(d.get("citations"))}
                for j, d in enumerate(s.get("definitions", []) or [], start=1) if isinstance(d, dict) and d.get("term")]
        if pts or defs:
            sections.append({"id": f"n{i}", "heading": str(s.get("heading", f"Section {i}")).strip(),
                             "summary": str(s.get("summary", "")).strip(), "key_points": pts, "definitions": defs})
    return {"title": str(raw.get("title", "Study Notes")).strip() or "Study Notes",
            "sections": sections, "unsupported_topics": [str(u) for u in raw.get("unsupported_topics", []) or []]}


def normalize_quiz(raw: dict) -> dict:
    qs = raw.get("questions", raw if isinstance(raw, list) else []) or []
    out = []
    for i, q in enumerate(qs, start=1):
        if not isinstance(q, dict) or not q.get("question"):
            continue
        t = str(q.get("type", "short_answer")).lower().replace("/", "_").replace("-", "_")
        t = {"multiple_choice": "mcq", "truefalse": "true_false", "tf": "true_false", "short": "short_answer"}.get(t, t)
        if t not in TYPES:
            t = "short_answer"
        opts = [str(o).strip() for o in (q.get("options") or [])]
        ans = str(q.get("answer", "")).strip()
        if t == "true_false":
            opts = ["True", "False"]
            ans = "True" if ans.lower().startswith("t") else "False"
        if t != "mcq" and t != "true_false":
            opts = []
        diff = str(q.get("difficulty", "medium")).lower()
        out.append({
            "id": f"q{i}", "type": t, "difficulty": diff if diff in DIFFS else "medium",
            "question": str(q["question"]).strip(), "options": opts, "answer": ans,
            "explanation": str(q.get("explanation", "")).strip(), "citations": _cites(q.get("citations")),
            "evidence_quote": str(q.get("evidence_quote", "")).strip(),
            **({"injected_fault": q["injected_fault"]} if q.get("injected_fault") else {}),
        })
    return {"questions": out}


def reindex_quiz(quiz: dict) -> dict:
    for i, q in enumerate(quiz["questions"], start=1):
        q["id"] = f"q{i}"
    return quiz


def drop_items(notes: dict, quiz: dict, item_ids: set[str]) -> tuple[dict, dict]:
    import copy
    notes, quiz = copy.deepcopy(notes), copy.deepcopy(quiz)
    for s in notes["sections"]:
        s["key_points"] = [p for p in s["key_points"] if p["id"] not in item_ids]
        s["definitions"] = [d for d in s["definitions"] if d["id"] not in item_ids]
    notes["sections"] = [s for s in notes["sections"] if s["key_points"] or s["definitions"]]
    quiz["questions"] = [q for q in quiz["questions"] if q["id"] not in item_ids]
    return notes, quiz


def render_citations(ids: list[str], chunks: dict[str, dict]) -> list[str]:
    return [f"[{sid}] {citation(chunks[sid])}" for sid in ids if sid in chunks]


def render_final(notes: dict, quiz: dict, chunks: dict[str, dict]) -> dict:
    """Self-contained payload for e-mail / storage: citations resolved to doc + page/section."""
    import copy
    n, qz = copy.deepcopy(notes), copy.deepcopy(quiz)
    for s in n["sections"]:
        for item in s["key_points"] + s["definitions"]:
            item["sources"] = render_citations(item["citations"], chunks)
    for q in qz["questions"]:
        q["sources"] = render_citations(q["citations"], chunks)
        q.pop("injected_fault", None)
    return {"notes": n, "quiz": qz}


def apply_note_fixes(notes: dict, result: dict) -> dict:
    import copy
    notes = copy.deepcopy(notes)
    remove = set(result.get("remove", []) or [])
    fixes = {f.get("id"): f for f in result.get("fixes", []) or [] if isinstance(f, dict)}
    for s in notes["sections"]:
        for p in s["key_points"]:
            f = fixes.get(p["id"])
            if f and f.get("text"):
                p["text"], p["citations"] = str(f["text"]).strip(), _cites(f.get("citations"))
        for d in s["definitions"]:
            f = fixes.get(d["id"])
            if f and (f.get("definition") or f.get("text")):
                d["definition"] = str(f.get("definition") or f.get("text")).strip()
                d["citations"] = _cites(f.get("citations"))
    notes, _ = drop_items(notes, {"questions": []}, remove)
    return notes
