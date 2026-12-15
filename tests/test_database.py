"""Database configuration, ORM, and CRUD tests (SQLite-backed; live PostgreSQL optional)."""

import os

import pytest
from sqlalchemy.orm import sessionmaker

from src.database import (
    PredictionHistory,
    create_db_engine,
    get_database_url,
    init_db,
)


def test_get_database_url_builds_postgresql_url_from_env(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("POSTGRES_HOST", "localhost")
    monkeypatch.setenv("POSTGRES_PORT", "5432")
    monkeypatch.setenv("POSTGRES_DB", "wellscope")
    monkeypatch.setenv("POSTGRES_USER", "postgres")
    monkeypatch.setenv("POSTGRES_PASSWORD", "test@pw:123#")

    url = get_database_url()
    assert url.drivername == "postgresql+psycopg2"
    assert url.host == "localhost"
    assert url.port == 5432
    assert url.database == "wellscope"
    assert url.username == "postgres"
    assert url.password == "test@pw:123#"


def test_get_database_url_parses_database_url_with_at_in_password(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg2://postgres:my@pass@word@localhost:5432/wellscope")

    url = get_database_url()
    assert url.drivername == "postgresql+psycopg2"
    assert url.username == "postgres"
    assert url.password == "my@pass@word"
    assert url.host == "localhost"
    assert url.port == 5432
    assert url.database == "wellscope"


def test_get_database_url_rejects_missing_or_invalid_config(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("POSTGRES_DB", raising=False)
    monkeypatch.delenv("POSTGRES_USER", raising=False)
    monkeypatch.delenv("POSTGRES_PASSWORD", raising=False)

    with pytest.raises(ValueError, match="Database configuration missing"):
        get_database_url()

    monkeypatch.setenv("POSTGRES_DB", "wellscope")
    monkeypatch.setenv("POSTGRES_USER", "postgres")
    monkeypatch.setenv("POSTGRES_PASSWORD", "test_pw")
    monkeypatch.setenv("POSTGRES_PORT", "not_an_int")
    with pytest.raises(ValueError, match="Invalid POSTGRES_PORT"):
        get_database_url()

    monkeypatch.setenv("POSTGRES_PORT", "99999")
    with pytest.raises(ValueError, match="between 1 and 65535"):
        get_database_url()

    monkeypatch.setenv("DATABASE_URL", "not_a_valid_url")
    with pytest.raises(ValueError, match="Invalid DATABASE_URL"):
        get_database_url()

    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg2://postgres:pw@/wellscope")
    with pytest.raises(ValueError, match="missing host"):
        get_database_url()


def test_init_db_fails_cleanly_on_unreachable_postgres():
    bad_url = "postgresql+psycopg2://postgres:badpw@127.0.0.1:59999/wellscope?connect_timeout=1"
    engine = create_db_engine(bad_url)
    try:
        with pytest.raises(Exception):
            init_db(engine)
    finally:
        engine.dispose()


def test_prediction_history_crud_on_lightweight_sqlite(tmp_path):
    db_file = tmp_path / "test_wellscope.db"
    engine = create_db_engine(f"sqlite:///{db_file}")
    try:
        init_db(engine)
        SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

        with SessionLocal() as session:
            rec1 = PredictionHistory(
                gender="Female",
                age=21.0,
                city="Pune",
                academic_pressure=4.0,
                cgpa=7.8,
                study_satisfaction=2.0,
                sleep_duration="Less than 5 hours",
                dietary_habits="Unhealthy",
                degree="B.Tech",
                work_study_hours=10.0,
                financial_stress=4.0,
                family_history_of_mental_illness="No",
                predicted_label=1,
                predicted_probability=0.97,
                model_name="LogisticRegression",
            )
            rec2 = PredictionHistory(
                gender="Male",
                age=32.0,
                city="Lucknow",
                academic_pressure=1.0,
                cgpa=8.5,
                study_satisfaction=5.0,
                sleep_duration="7-8 hours",
                dietary_habits="Healthy",
                degree="MSc",
                work_study_hours=4.0,
                financial_stress=1.0,
                family_history_of_mental_illness="No",
                predicted_label=0,
                predicted_probability=0.05,
                model_name="LogisticRegression",
            )
            session.add_all([rec1, rec2])
            session.commit()
            session.refresh(rec1)
            session.refresh(rec2)

            assert rec1.id is not None
            assert rec2.id > rec1.id
            assert rec1.created_at is not None

            latest = (
                session.query(PredictionHistory)
                .order_by(PredictionHistory.created_at.desc(), PredictionHistory.id.desc())
                .limit(1)
                .all()
            )
            assert len(latest) == 1
            assert latest[0].id == rec2.id
            assert latest[0].city == "Lucknow"
    finally:
        engine.dispose()


@pytest.mark.skipif(
    os.getenv("WELLSCOPE_RUN_LIVE_PG_TESTS") != "1",
    reason="Requires a live PostgreSQL server (set WELLSCOPE_RUN_LIVE_PG_TESTS=1 to run).",
)
def test_live_postgresql_connection():
    engine = create_db_engine()
    try:
        init_db(engine)
    finally:
        engine.dispose()
