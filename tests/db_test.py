"""Tests for EventHistoryStore schema initialization, migration, and writes."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from app.db import EventHistoryStore


def _create_legacy_db(db_path: Path, include_legacy_user_table: bool = False) -> None:
    """Create a database matching the legacy schema where SESSION references USER(UserID)."""
    conn = sqlite3.connect(db_path)
    try:
        if include_legacy_user_table:
            conn.execute(
                """
                CREATE TABLE USER
                (
                    UserID TEXT PRIMARY KEY
                )
                """
            )
            conn.execute("INSERT INTO USER (UserID) VALUES ('operator_01'), ('operator_02')")

        conn.executescript(
            """
            CREATE TABLE USERS
            (
                id      TEXT PRIMARY KEY,
                email   TEXT UNIQUE,
                name    TEXT,
                picture TEXT,
                otp     TEXT
            );

            CREATE TABLE SESSION
            (
                SessionID TEXT PRIMARY KEY,
                UserID    TEXT NOT NULL,
                Date      TEXT NOT NULL,
                FOREIGN KEY (UserID) REFERENCES USER (UserID)
            );

            CREATE TABLE RISK_ESTIMATE
            (
                SessionID  TEXT NOT NULL,
                Timestamp  TEXT NOT NULL,
                Score      REAL NOT NULL,
                Covariance REAL NOT NULL,
                PRIMARY KEY (SessionID, Timestamp),
                FOREIGN KEY (SessionID) REFERENCES SESSION (SessionID)
            );

            CREATE INDEX idx_users_email ON USERS (email);
            CREATE INDEX idx_session_date ON SESSION (Date);
            CREATE INDEX idx_session_user ON SESSION (UserID);
            CREATE INDEX idx_estimate_score ON RISK_ESTIMATE (Score);
            """
        )
        conn.execute(
            "INSERT INTO USERS (id, email, name) VALUES ('u_google_1', 'a@example.com', 'Alice')"
        )
        conn.execute(
            "INSERT INTO SESSION (SessionID, UserID, Date) VALUES ('ses_legacy_1', 'operator_01', '2026-11-13')"
        )
        conn.execute(
            "INSERT INTO RISK_ESTIMATE (SessionID, Timestamp, Score, Covariance) "
            "VALUES ('ses_legacy_1', '2026-11-13T20:44:42.338', 0.42, 0.5)"
        )
        conn.commit()
    finally:
        conn.close()


def test_legacy_session_fk_migration_without_user_table(tmp_path: Path, capsys) -> None:
    """Opening a DB with legacy SESSION FK to missing USER table migrates cleanly."""
    db_path = tmp_path / "legacy_risk.db"
    _create_legacy_db(db_path, include_legacy_user_table=False)

    store = EventHistoryStore(db_path)
    try:
        session_id = store.open_session("u_google_1")
        store.record_estimate(session_id, 0.75, 0.12)
    finally:
        store.close()

    captured = capsys.readouterr()
    assert "Write error" not in captured.out

    # Verify new session and estimate were persisted
    store2 = EventHistoryStore(db_path)
    try:
        sessions = {s.session_id: s for s in store2.query_sessions()}
        assert "ses_legacy_1" in sessions
        assert session_id in sessions
        assert sessions[session_id].sample_count == 1

        legacy_estimates = store2.get_session_estimates("ses_legacy_1")
        assert len(legacy_estimates) == 1
        assert legacy_estimates[0].score == 0.42

        new_estimates = store2.get_session_estimates(session_id)
        assert len(new_estimates) == 1
        assert new_estimates[0].score == 0.75

        user_ids = {u.id for u in store2.list_users()}
        assert {"u_google_1", "operator_01"}.issubset(user_ids)
    finally:
        store2.close()

    # Verify foreign keys are valid and point to USERS(id) and SESSION(SessionID)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        fk_session = conn.execute("PRAGMA foreign_key_list(SESSION)").fetchall()
        assert len(fk_session) == 1
        assert fk_session[0][2] == "USERS"
        assert fk_session[0][3] == "UserID"
        assert fk_session[0][4] == "id"

        fk_estimate = conn.execute("PRAGMA foreign_key_list(RISK_ESTIMATE)").fetchall()
        assert len(fk_estimate) == 1
        assert fk_estimate[0][2] == "SESSION"
        assert fk_estimate[0][3] == "SessionID"
        assert fk_estimate[0][4] == "SessionID"

        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        conn.close()


def test_legacy_session_fk_migration_with_user_table(tmp_path: Path, capsys) -> None:
    """When legacy USER table still exists, its UserIDs are backfilled into USERS."""
    db_path = tmp_path / "legacy_with_user.db"
    _create_legacy_db(db_path, include_legacy_user_table=True)

    store = EventHistoryStore(db_path)
    try:
        session_id = store.open_session("operator_02")
        store.record_estimate(session_id, 0.33, 0.25)
    finally:
        store.close()

    captured = capsys.readouterr()
    assert "Write error" not in captured.out

    conn = sqlite3.connect(db_path)
    try:
        user_ids = {r[0] for r in conn.execute("SELECT id FROM USERS").fetchall()}
        assert {"u_google_1", "operator_01", "operator_02"}.issubset(user_ids)
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        conn.close()


def test_fresh_db_open_session_and_record_estimate(tmp_path: Path, capsys) -> None:
    """Fresh database works without errors and enforces valid foreign keys."""
    db_path = tmp_path / "fresh.db"
    store = EventHistoryStore(db_path)
    try:
        session_id = store.open_session("user_123")
        store.record_estimate(session_id, 0.55, 0.1)
    finally:
        store.close()

    captured = capsys.readouterr()
    assert "Write error" not in captured.out

    store2 = EventHistoryStore(db_path)
    try:
        estimates = store2.get_session_estimates(session_id)
        assert len(estimates) == 1
        assert estimates[0].score == 0.55
    finally:
        store2.close()
