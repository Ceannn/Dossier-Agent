from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import psycopg

from dossier_agent.config import Settings


def connect(settings: Settings) -> psycopg.Connection:
    return psycopg.connect(settings.database_url)


@contextmanager
def get_connection(settings: Settings) -> Iterator[psycopg.Connection]:
    conn = connect(settings)
    try:
        yield conn
    finally:
        conn.close()


def load_schema_sql() -> str:
    root = Path(__file__).resolve().parent.parent
    return (root / "sql" / "schema.sql").read_text(encoding="utf-8")
