"""SQLAlchemy database configuration, ORM model, and session helpers for WellScope."""

from datetime import datetime, timezone
import os
from typing import Generator
from urllib.parse import parse_qsl, unquote

from dotenv import load_dotenv
from fastapi import HTTPException, Request, status
from sqlalchemy import DateTime, Float, Integer, String, create_engine, text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from src.config import PROJECT_ROOT

# Load project-root .env once on import so app runs pick up .env while tests can monkeypatch os.environ cleanly.
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)


class Base(DeclarativeBase):
    """Base class for WellScope SQLAlchemy ORM models."""


class PredictionHistory(Base):
    """Stores inputs, prediction results, and timestamps for POST /predict calls."""

    __tablename__ = "prediction_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    gender: Mapped[str] = mapped_column(String(20), nullable=False)
    age: Mapped[float] = mapped_column(Float, nullable=False)
    city: Mapped[str] = mapped_column(String(100), nullable=False)
    academic_pressure: Mapped[float] = mapped_column(Float, nullable=False)
    cgpa: Mapped[float] = mapped_column(Float, nullable=False)
    study_satisfaction: Mapped[float] = mapped_column(Float, nullable=False)
    sleep_duration: Mapped[str] = mapped_column(String(50), nullable=False)
    dietary_habits: Mapped[str] = mapped_column(String(50), nullable=False)
    degree: Mapped[str] = mapped_column(String(100), nullable=False)
    work_study_hours: Mapped[float] = mapped_column(Float, nullable=False)
    financial_stress: Mapped[float] = mapped_column(Float, nullable=False)
    family_history_of_mental_illness: Mapped[str] = mapped_column(String(10), nullable=False)
    predicted_label: Mapped[int] = mapped_column(Integer, nullable=False)
    predicted_probability: Mapped[float] = mapped_column(Float, nullable=False)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


def _parse_database_url(raw_url: str) -> URL:
    """Parse a DATABASE_URL string safely into a SQLAlchemy URL, handling '@' in passwords."""
    if "://" not in raw_url:
        raise ValueError("Invalid DATABASE_URL format: missing '://' scheme separator.")

    scheme, rest = raw_url.split("://", 1)
    scheme = scheme.strip()
    if not scheme or any(ch.isspace() for ch in scheme):
        raise ValueError("Invalid DATABASE_URL format: invalid scheme/driver.")

    # Managed PostgreSQL providers (Render, Neon) often issue postgres:// or postgresql:// URIs.
    if scheme in {"postgres", "postgresql"}:
        scheme = "postgresql+psycopg2"

    if scheme.startswith("sqlite"):
        try:
            return make_url(raw_url)
        except Exception as exc:
            raise ValueError(f"Invalid DATABASE_URL format: {exc}") from exc

    if "/" not in rest:
        raise ValueError("Invalid DATABASE_URL format: missing database name.")

    authority, path_and_query = rest.split("/", 1)
    if "?" in path_and_query:
        database_raw, query_str = path_and_query.split("?", 1)
        query = dict(parse_qsl(query_str))
    else:
        database_raw, query = path_and_query, None

    database = unquote(database_raw).strip()
    if not database:
        raise ValueError("Invalid DATABASE_URL format: missing database name.")

    if "@" in authority:
        userinfo, host_port = authority.rsplit("@", 1)
        if ":" in userinfo:
            raw_user, raw_pass = userinfo.split(":", 1)
            username = unquote(raw_user) if raw_user else None
            password = unquote(raw_pass)
        else:
            username = unquote(userinfo) if userinfo else None
            password = None
    else:
        username, password, host_port = None, None, authority

    if host_port.startswith("["):
        if "]" not in host_port:
            raise ValueError("Invalid DATABASE_URL format: malformed IPv6 host.")
        host_part, remainder = host_port[1:].split("]", 1)
        host = host_part.strip()
        port_str = remainder[1:] if remainder.startswith(":") else ""
    elif ":" in host_port:
        host_part, port_str = host_port.rsplit(":", 1)
        host = host_part.strip()
    else:
        host, port_str = host_port.strip(), ""

    if not host:
        raise ValueError("Invalid DATABASE_URL format: missing host.")

    port = None
    if port_str:
        try:
            port = int(port_str)
        except ValueError as exc:
            raise ValueError(f"Invalid DATABASE_URL format: invalid port '{port_str}'.") from exc
        if not (1 <= port <= 65535):
            raise ValueError(f"Invalid DATABASE_URL format: port {port} must be between 1 and 65535.")

    return URL.create(
        drivername=scheme,
        username=username,
        password=password,
        host=host,
        port=port,
        database=database,
        query=query or None,
    )


def get_database_url(reload_env: bool = False) -> URL:
    """Resolve a SQLAlchemy URL from environment variables without hardcoded credentials."""
    if reload_env:
        load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

    explicit_url = os.getenv("DATABASE_URL", "").strip()
    if explicit_url:
        return _parse_database_url(explicit_url)

    host = os.getenv("POSTGRES_HOST", "localhost").strip() or "localhost"
    port_raw = os.getenv("POSTGRES_PORT", "5432").strip() or "5432"
    database = os.getenv("POSTGRES_DB", "").strip()
    username = os.getenv("POSTGRES_USER", "").strip()
    password = os.getenv("POSTGRES_PASSWORD", "").strip()

    missing = [
        name
        for name, val in (
            ("POSTGRES_DB", database),
            ("POSTGRES_USER", username),
            ("POSTGRES_PASSWORD", password),
        )
        if not val
    ]
    if missing:
        raise ValueError(
            f"Database configuration missing: set DATABASE_URL or {', '.join(missing)} in environment/.env."
        )

    try:
        port = int(port_raw)
    except ValueError as exc:
        raise ValueError(f"Invalid POSTGRES_PORT '{port_raw}': must be an integer.") from exc
    if not (1 <= port <= 65535):
        raise ValueError(f"Invalid POSTGRES_PORT {port}: must be between 1 and 65535.")

    sslmode = os.getenv("POSTGRES_SSLMODE", "").strip()
    query = {"sslmode": sslmode} if sslmode else None

    return URL.create(
        drivername="postgresql+psycopg2",
        username=username,
        password=password,
        host=host,
        port=port,
        database=database,
        query=query,
    )


def create_db_engine(database_url: str | URL | None = None):
    """Create a SQLAlchemy engine from an explicit URL or environment configuration."""
    resolved = database_url if database_url is not None else get_database_url()
    make_url(resolved)
    return create_engine(resolved, pool_pre_ping=True)


def init_db(engine) -> None:
    """Verify database connectivity and create prediction_history table if absent."""
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    Base.metadata.create_all(bind=engine)


def get_db(request: Request) -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    session_factory = getattr(request.app.state, "session_factory", None)
    if session_factory is None:
        detail = getattr(request.app.state, "db_error", None) or "Database connection is not configured or unavailable."
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=detail)

    db = session_factory()
    try:
        yield db
    finally:
        db.close()
