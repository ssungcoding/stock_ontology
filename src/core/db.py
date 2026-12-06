from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from src.core.config import load_settings


@contextmanager
def get_conn(dsn: str | None = None) -> Iterator[object]:
    """Yield a psycopg connection with automatic commit/rollback."""
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError(
            "psycopg가 설치되지 않았습니다. `pip install 'psycopg[binary]'` 후 실행하세요."
        ) from exc

    conn_str = dsn or load_settings().postgres_dsn
    with psycopg.connect(conn_str) as conn:
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
