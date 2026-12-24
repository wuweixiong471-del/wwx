"""SQLite database layer for IELTS Study Agent."""

from __future__ import annotations

import sqlite3
import json
import os
import time
from typing import Optional
from datetime import date, datetime, timedelta
from pathlib import Path

DB_PATH = Path.home() / ".ielts" / "ielts.db"
_WAL_CHECKPOINT_COUNTER = 0


def get_db() -> sqlite3.Connection:
    """Get database connection with row factory and timeout for concurrent access."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=10)  # 10s timeout for locked DB
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")  # 5s busy timeout
    return conn


def _commit_with_retry(conn: sqlite3.Connection, max_retries: int = 3):
    """Commit with retry on database-locked errors. Safe for auto-committed connections."""
    for attempt in range(max_retries):
        try:
            conn.commit()
            # Periodic WAL checkpoint every ~50 commits to prevent unbounded growth
            global _WAL_CHECKPOINT_COUNTER
            _WAL_CHECKPOINT_COUNTER += 1
            if _WAL_CHECKPOINT_COUNTER % 50 == 0:
                try:
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                except Exception:
                    pass
            return
        except sqlite3.OperationalError as e:
            err = str(e).lower()
            if "locked" in err and attempt < max_retries - 1:
                time.sleep(0.1 * (attempt + 1))
                continue
            # "cannot commit - no transaction is active" = already committed, harmless
            if "no transaction" in err:
                return
            raise


def init_db():
    """Create all tables if not exist."""
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS user_config (
            id INTEGER PRIMARY KEY DEFAULT 1,
            target_score REAL DEFAULT 0,
            exam_date TEXT DEFAULT '',
            listening REAL DEFAULT 0,
            reading REAL DEFAULT 0,
            writing REAL DEFAULT 0,
            speaking REAL DEFAULT 0,
            daily_hours REAL DEFAULT 3,
            updated_at TEXT DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS study_plan (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            skill TEXT NOT NULL,
            task TEXT NOT NULL,
            estimated_min INTEGER DEFAULT 30,
            completed INTEGER DEFAULT 0,
            created_at TEXT DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS practice_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            skill TEXT NOT NULL,
            task_type TEXT DEFAULT '',
            score REAL DEFAULT 0,
            detail_json TEXT DEFAULT '{}',
            created_at TEXT DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS writing_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            task_type TEXT DEFAULT 'Task 2',
            topic TEXT DEFAULT '',
            essay_text TEXT DEFAULT '',
            tr REAL DEFAULT 0,
            cc REAL DEFAULT 0,
            lr REAL DEFAULT 0,
            gra REAL DEFAULT 0,
            total REAL DEFAULT 0,
            feedback TEXT DEFAULT '',
            created_at TEXT DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS vocab (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            word TEXT NOT NULL UNIQUE,
            definition TEXT DEFAULT '',
            example TEXT DEFAULT '',
            memory_anchor TEXT DEFAULT '',
            ease_factor REAL DEFAULT 2.5,
            interval INTEGER DEFAULT 0,
            repetitions INTEGER DEFAULT 0,
            next_review TEXT DEFAULT '',
            last_reviewed TEXT DEFAULT '',
            created_at TEXT DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT DEFAULT 'note',
            skill TEXT DEFAULT 'general',
            content TEXT NOT NULL,
            priority TEXT DEFAULT 'medium',
            created_at TEXT DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS error_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            skill TEXT NOT NULL,
            tag TEXT NOT NULL,
            count INTEGER DEFAULT 1,
            last_seen TEXT DEFAULT '',
            created_at TEXT DEFAULT ''
        );

        -- Default config row
        INSERT OR IGNORE INTO user_config (id) VALUES (1);
    """)
    _commit_with_retry(conn)

    # Migration: add memory_anchor if missing (v2 upgrade)
    try:
        conn.execute("ALTER TABLE vocab ADD COLUMN memory_anchor TEXT DEFAULT ''")
        _commit_with_retry(conn)
    except sqlite3.OperationalError:
        pass  # column already exists

    # Migration: add model to user_config (v3 upgrade)
    try:
        conn.execute("ALTER TABLE user_config ADD COLUMN model TEXT DEFAULT ''")
        _commit_with_retry(conn)
    except sqlite3.OperationalError:
        pass  # column already exists

    conn.close()


# ═══════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════

def get_config() -> dict:
    conn = get_db()
    row = conn.execute("SELECT * FROM user_config WHERE id=1").fetchone()
    conn.close()
    if not row:
        return {}
    cfg = dict(row)
    # Compute days remaining
    if cfg.get("exam_date"):
        try:
            d = datetime.strptime(cfg["exam_date"], "%Y-%m-%d").date()
            cfg["days_left"] = (d - date.today()).days
        except ValueError:
            cfg["days_left"] = 0
    else:
        cfg["days_left"] = 0

    scores = [cfg.get(s, 0) for s in ("listening", "reading", "writing", "speaking") if cfg.get(s, 0) > 0]
    cfg["overall_band"] = _round_ielts(sum(scores) / len(scores)) if scores else 0
    return cfg


def update_config(**kwargs) -> dict:
    conn = get_db()
    allowed = {"target_score", "exam_date", "listening", "reading", "writing", "speaking", "daily_hours"}
    sets = {k: v for k, v in kwargs.items() if k in allowed and v is not None}
    if sets:
        sets["updated_at"] = date.today().isoformat()
        cols = ", ".join(f"{k}=?" for k in sets)
        vals = list(sets.values())
        conn.execute(f"UPDATE user_config SET {cols} WHERE id=1", vals)
        _commit_with_retry(conn)
    conn.close()
    return get_config()


# ═══════════════════════════════════════════════════════════
# Study Plan
# ═══════════════════════════════════════════════════════════

def get_plan(date_str: str = "") -> list[dict]:
    today = date_str or date.today().isoformat()
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM study_plan WHERE date=? ORDER BY id", (today,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def add_plan_item(skill: str, task: str, date_str: str = "", estimated_min: int = 30) -> dict:
    today = date_str or date.today().isoformat()
    conn = get_db()
    conn.execute(
        "INSERT INTO study_plan (date, skill, task, estimated_min, created_at) VALUES (?,?,?,?,?)",
        (today, skill, task, estimated_min, datetime.now().isoformat()),
    )
    _commit_with_retry(conn)
    row_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.close()
    return {"id": row_id, "date": today, "skill": skill, "task": task, "estimated_min": estimated_min, "completed": 0}


def toggle_plan_item(item_id: int, completed: bool) -> dict:
    conn = get_db()
    conn.execute("UPDATE study_plan SET completed=? WHERE id=?", (1 if completed else 0, item_id))
    _commit_with_retry(conn)
    row = conn.execute("SELECT * FROM study_plan WHERE id=?", (item_id,)).fetchone()
    conn.close()
    return dict(row) if row else {}


def delete_plan_item(item_id: int):
    conn = get_db()
    conn.execute("DELETE FROM study_plan WHERE id=?", (item_id,))
    _commit_with_retry(conn)
    conn.close()


def get_plan_week() -> list[dict]:
    """Get plan for next 7 days."""
    conn = get_db()
    today = date.today()
    days = [(today + timedelta(days=i)).isoformat() for i in range(7)]
    placeholders = ",".join("?" for _ in days)
    rows = conn.execute(
        f"SELECT * FROM study_plan WHERE date IN ({placeholders}) ORDER BY date, id",
        days,
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ═══════════════════════════════════════════════════════════
# Practice Log
# ═══════════════════════════════════════════════════════════

def add_practice_log(skill: str, task_type: str, score: float, detail: Optional[dict] = None) -> dict:
    today = date.today().isoformat()
    now = datetime.now().isoformat()
    conn = get_db()
    conn.execute(
        "INSERT INTO practice_log (date, skill, task_type, score, detail_json, created_at) VALUES (?,?,?,?,?,?)",
        (today, skill, task_type, score, json.dumps(detail or {}, ensure_ascii=False), now),
    )
    _commit_with_retry(conn)
    conn.close()
    return {"date": today, "skill": skill, "task_type": task_type, "score": score}


def get_practice_history(skill: str = "", limit: int = 20, offset: int = 0) -> list[dict]:
    conn = get_db()
    if skill:
        rows = conn.execute(
            "SELECT * FROM practice_log WHERE skill=? ORDER BY date DESC, id DESC LIMIT ? OFFSET ?",
            (skill, limit, offset),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM practice_log ORDER BY date DESC, id DESC LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
    conn.close()
    results = []
    for r in rows:
        d = dict(r)
        d["detail"] = json.loads(d.pop("detail_json", "{}"))
        results.append(d)
    return results


def get_practice_by_id(record_id: int) -> Optional[dict]:
    """Get a single practice record by ID."""
    conn = get_db()
    row = conn.execute("SELECT * FROM practice_log WHERE id=?", (record_id,)).fetchone()
    conn.close()
    if not row:
        return None
    d = dict(row)
    d["detail"] = json.loads(d.pop("detail_json", "{}"))
    return d


def get_writing_by_date(writing_date: str) -> list[dict]:
    """Get writing_log entries for a given date (may be multiple essays)."""
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM writing_log WHERE date=? ORDER BY id DESC", (writing_date,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_writing_by_id(writing_id: int) -> Optional[dict]:
    """Get a single writing_log entry by ID."""
    conn = get_db()
    row = conn.execute("SELECT * FROM writing_log WHERE id=?", (writing_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def update_plan_item(item_id: int, data: dict):
    """Update fields of a plan item."""
    allowed_cols = {"task", "estimated_min", "date", "skill", "completed"}
    conn = get_db()
    sets = []
    params = []
    for k, v in data.items():
        if k not in allowed_cols:
            continue
        sets.append(f"{k}=?")
        params.append(v)
    if not sets:
        conn.close()
        return
    params.append(item_id)
    conn.execute(f"UPDATE study_plan SET {', '.join(sets)} WHERE id=?", params)
    _commit_with_retry(conn)
    conn.close()


def get_daily_streak() -> int:
    """Count consecutive days with practice records."""
    conn = get_db()
    rows = conn.execute(
        "SELECT DISTINCT date FROM practice_log ORDER BY date DESC LIMIT 60"
    ).fetchall()
    conn.close()

    if not rows:
        return 0

    streak = 0
    today = date.today()
    for i, row in enumerate(rows):
        d = datetime.strptime(row[0], "%Y-%m-%d").date()
        expected = today - timedelta(days=i)
        if d == expected:
            streak += 1
        else:
            break
    return streak


# ═══════════════════════════════════════════════════════════
# Writing
# ═══════════════════════════════════════════════════════════

def add_writing(task_type: str, topic: str, essay: str,
                tr: float, cc: float, lr: float, gra: float,
                feedback: str = "") -> dict:
    total = _round_ielts((tr + cc + lr + gra) / 4)
    dt = datetime.now()
    today = dt.strftime("%Y-%m-%d")
    now = dt.isoformat()
    conn = get_db()
    conn.execute(
        """INSERT INTO writing_log (date, task_type, topic, essay_text, tr, cc, lr, gra, total, feedback, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (today, task_type, topic, essay, tr, cc, lr, gra, total, feedback, now),
    )
    _commit_with_retry(conn)
    wid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.close()
    # Also add to practice log, link to writing_log via detail
    add_practice_log("writing", task_type, total, {"tr": tr, "cc": cc, "lr": lr, "gra": gra, "writing_log_id": wid})
    return {"date": today, "task_type": task_type, "tr": tr, "cc": cc, "lr": lr, "gra": gra, "total": total, "id": wid}


def get_writing_history(limit: int = 20) -> list[dict]:
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM writing_log ORDER BY date DESC, id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ═══════════════════════════════════════════════════════════
# Vocabulary (SM-2)
# ═══════════════════════════════════════════════════════════

def add_vocab(word: str, definition: str = "", example: str = "", memory_anchor: str = "") -> dict:
    today = date.today().isoformat()
    now = datetime.now().isoformat()
    conn = get_db()
    try:
        conn.execute(
            """INSERT INTO vocab (word, definition, example, memory_anchor, next_review, created_at)
               VALUES (?,?,?,?,?,?)""",
            (word.strip().lower(), definition, example, memory_anchor, today, now),
        )
        _commit_with_retry(conn)
    except sqlite3.IntegrityError:
        conn.close()
        return {"error": f"'{word}' 已存在"}
    conn.close()
    return {"word": word, "definition": definition, "memory_anchor": memory_anchor, "next_review": today}


def update_vocab_entry(word: str, definition: str = "", example: str = "", memory_anchor: str = "", next_review: str = "") -> dict:
    """Update definition, example, memory anchor, and next review date for an existing word."""
    conn = get_db()
    if next_review:
        conn.execute(
            "UPDATE vocab SET definition=?, example=?, memory_anchor=?, next_review=? WHERE word=?",
            (definition, example, memory_anchor, next_review, word.strip().lower()),
        )
    else:
        conn.execute(
            "UPDATE vocab SET definition=?, example=?, memory_anchor=? WHERE word=?",
            (definition, example, memory_anchor, word.strip().lower()),
        )
    _commit_with_retry(conn)
    conn.close()
    return {"word": word, "definition": definition, "example": example, "memory_anchor": memory_anchor}


def get_due_vocab() -> list[dict]:
    conn = get_db()
    today = date.today().isoformat()
    rows = conn.execute(
        "SELECT * FROM vocab WHERE next_review <= ? ORDER BY next_review LIMIT 20",
        (today,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_vocab(word: str) -> dict:
    conn = get_db()
    conn.execute("DELETE FROM vocab WHERE word=?", (word.strip().lower(),))
    _commit_with_retry(conn)
    conn.close()
    return {"word": word, "deleted": True}


def get_all_vocab() -> list[dict]:
    conn = get_db()
    rows = conn.execute("SELECT * FROM vocab ORDER BY created_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def update_vocab(word: str, quality: int):
    """Progressive interval review schedule:
    Review 1 → 1 day, Review 2 → 3 days, Review 3 → 5 days,
    Review 4 → 7 days, Review 5+ → random 8-30 days.
    Quality < 3 resets to 1 day regardless of progress.
    """
    import random
    conn = get_db()
    row = conn.execute("SELECT * FROM vocab WHERE word=?", (word.strip().lower(),)).fetchone()
    if not row:
        conn.close()
        return {"error": f"'{word}' 未找到"}

    v = dict(row)
    q = max(0, min(5, quality))

    if q >= 3:
        reps = v["repetitions"] + 1
        # Fixed progressive schedule
        if reps == 1:
            interval = 1    # 1 day
        elif reps == 2:
            interval = 3    # 3 days
        elif reps == 3:
            interval = 5    # 5 days
        elif reps == 4:
            interval = 7    # 1 week
        else:
            interval = random.randint(8, 30)  # random longer interval
    else:
        reps = 0
        interval = 1  # reset to 1 day

    next_review = (date.today() + timedelta(days=interval)).isoformat()
    today = date.today().isoformat()

    conn.execute(
        """UPDATE vocab SET ease_factor=?, interval=?, repetitions=?,
           next_review=?, last_reviewed=? WHERE word=?""",
        (0, interval, reps, next_review, today, word.strip().lower()),
    )
    _commit_with_retry(conn)
    conn.close()
    return {"word": word, "interval": interval, "next_review": next_review, "repetitions": reps}


# ═══════════════════════════════════════════════════════════
# Memory
# ═══════════════════════════════════════════════════════════

def add_memory(content: str, category: str = "note", skill: str = "general", priority: str = "medium") -> dict:
    now = datetime.now().isoformat()
    conn = get_db()
    conn.execute(
        "INSERT INTO memory (category, skill, content, priority, created_at) VALUES (?,?,?,?,?)",
        (category, skill, content, priority, now),
    )
    _commit_with_retry(conn)
    conn.close()
    return {"category": category, "skill": skill, "content": content}


def get_memories(category: str = "", limit: int = 30) -> list[dict]:
    conn = get_db()
    if category:
        rows = conn.execute(
            "SELECT * FROM memory WHERE category=? ORDER BY created_at DESC LIMIT ?",
            (category, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM memory ORDER BY created_at DESC LIMIT ?", (limit,),
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def clear_memories(category: str = ""):
    """Delete memories by category, or all if empty."""
    conn = get_db()
    if category:
        conn.execute("DELETE FROM memory WHERE category=?", (category,))
    else:
        conn.execute("DELETE FROM memory")
    _commit_with_retry(conn)
    conn.close()


# ═══════════════════════════════════════════════════════════
# Error Log
# ═══════════════════════════════════════════════════════════

def add_error(skill: str, tag: str):
    today = date.today().isoformat()
    conn = get_db()
    existing = conn.execute(
        "SELECT * FROM error_log WHERE skill=? AND tag=?", (skill, tag)
    ).fetchone()
    if existing:
        conn.execute(
            "UPDATE error_log SET count=count+1, last_seen=? WHERE skill=? AND tag=?",
            (today, skill, tag),
        )
    else:
        conn.execute(
            "INSERT INTO error_log (skill, tag, last_seen, created_at) VALUES (?,?,?,?)",
            (skill, tag, today, datetime.now().isoformat()),
        )
    _commit_with_retry(conn)
    conn.close()


def get_errors(skill: str = "") -> list[dict]:
    conn = get_db()
    if skill:
        rows = conn.execute(
            "SELECT * FROM error_log WHERE skill=? ORDER BY count DESC", (skill,)
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM error_log ORDER BY count DESC"
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ═══════════════════════════════════════════════════════════
# Dashboard Stats
# ═══════════════════════════════════════════════════════════

def get_dashboard_stats() -> dict:
    cfg = get_config()
    streak = get_daily_streak()
    vocab_due = len(get_due_vocab())
    vocab_total = len(get_all_vocab())
    writing_history = get_writing_history(10)
    practice_all = get_practice_history(limit=100)

    # Score trends by skill
    trends = {"writing": [], "reading": [], "listening": [], "speaking": []}
    for p in reversed(practice_all):
        trends[p["skill"]].append({"date": p["date"], "score": p["score"]})

    # Today's plan
    today_plan = get_plan()
    plan_done = sum(1 for p in today_plan if p["completed"])
    plan_total = len(today_plan)

    # Error summary
    errors = get_errors()
    top_errors = errors[:5]

    # Recent coaching observations (weaknesses + strategies from last 14 days)
    recent_memories = get_memories(limit=20)
    weaknesses = [m for m in recent_memories if m["category"] == "weakness"][:3]
    strategies = [m for m in recent_memories if m["category"] == "strategy"][:3]

    return {
        **cfg,
        "streak": streak,
        "vocab_due": vocab_due,
        "vocab_total": vocab_total,
        "writing_history": writing_history,
        "trends": trends,
        "today_plan": today_plan,
        "plan_done": plan_done,
        "plan_total": plan_total,
        "top_errors": top_errors,
        "weaknesses": weaknesses,
        "strategies": strategies,
    }


# ═══════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════

def _round_ielts(score: float) -> float:
    """IELTS rounding: 0.25→0.5, 0.75→1.0."""
    whole = int(score)
    frac = score - whole
    if frac < 0.25:
        return float(whole)
    elif frac < 0.75:
        return whole + 0.5
    else:
        return float(whole + 1)
