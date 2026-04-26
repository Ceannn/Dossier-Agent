from __future__ import annotations

from dossier_agent.config import get_settings
from dossier_agent.db import get_connection, load_schema_sql


def main() -> None:
    settings = get_settings()
    schema_sql = load_schema_sql()
    with get_connection(settings) as conn, conn.cursor() as cur:
        cur.execute(schema_sql)
        conn.commit()
    print("Database schema initialized.")


if __name__ == "__main__":
    main()
