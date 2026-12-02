from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


def list_sqlite_databases(root_dir: str | Path) -> list[Path]:
    """Рекурсивно находит все файлы баз данных (.sqlite, .db, .sqlite3) в папке датасета."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Директория не найдена: {root}")
    extensions = {".sqlite", ".db", ".sqlite3"}
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in extensions)


def _truncate(value: Any, max_len: int = 60) -> Any:
    if isinstance(value, str) and len(value) > max_len:
        return value[:max_len] + "..."
    if isinstance(value, bytes):
        return f"<BLOB {len(value)} bytes>"
    return value


def profile_database(
    db_path: str | Path,
    sample_values_n: int = 3,
    include_tables: list[str] | None = None,
) -> dict[str, Any]:
    """
    Этап 1: извлекает таблицы из SQLite и собирает компактные метаданные.
    Работает с любой SQLite БД без привязки к конкретной схеме.
    """
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл БД не найден: {path}")

    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    cur = conn.cursor()

    try:
        cur.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name;"
        )
        all_tables = [row[0] for row in cur.fetchall()]
        tables = [t for t in all_tables if include_tables is None or t in include_tables]

        profile: dict[str, Any] = {
            "db_name": path.stem,
            "db_path": str(path),
            "table_count": len(tables),
            "tables": {},
        }

        for tbl in tables:
            quoted_tbl = f'"{tbl}"'

            # Общее число строк
            cur.execute(f"SELECT COUNT(*) FROM {quoted_tbl};")
            row_count = cur.fetchone()[0]

            # Внешние ключи (FK)
            cur.execute(f"PRAGMA foreign_key_list({quoted_tbl});")
            foreign_keys = [
                {
                    "from_col": fk[3],
                    "to_table": fk[2],
                    "to_col": fk[4],
                }
                for fk in cur.fetchall()
            ]
            fk_map = {fk["from_col"]: f"{fk['to_table']}.{fk['to_col']}" for fk in foreign_keys}

            # Информация о столбцах
            cur.execute(f"PRAGMA table_info({quoted_tbl});")
            cols_meta = cur.fetchall()

            columns_info = []
            for col in cols_meta:
                col_name = col[1]
                col_type = col[2] or "UNKNOWN"
                is_pk = bool(col[5])
                quoted_col = f'"{col_name}"'

                if row_count > 0:
                    cur.execute(
                        f"SELECT COUNT(DISTINCT {quoted_col}), "
                        f"SUM(CASE WHEN {quoted_col} IS NULL THEN 1 ELSE 0 END) "
                        f"FROM {quoted_tbl};"
                    )
                    n_unique, n_null = cur.fetchone()
                    null_ratio = round((n_null or 0) / row_count, 3)

                    cur.execute(
                        f"SELECT DISTINCT {quoted_col} FROM {quoted_tbl} "
                        f"WHERE {quoted_col} IS NOT NULL LIMIT ?;",
                        (sample_values_n,),
                    )
                    samples = [_truncate(r[0]) for r in cur.fetchall()]
                else:
                    n_unique, null_ratio, samples = 0, 0.0, []

                columns_info.append(
                    {
                        "name": col_name,
                        "type": col_type,
                        "is_pk": is_pk,
                        "fk_ref": fk_map.get(col_name),
                        "n_unique": n_unique,
                        "null_ratio": null_ratio,
                        "samples": samples,
                    }
                )

            profile["tables"][tbl] = {
                "row_count": row_count,
                "columns": columns_info,
                "foreign_keys": foreign_keys,
            }

        return profile
    finally:
        conn.close()


def format_profile_for_llm(profile: dict[str, Any]) -> str:
    """Превращает JSON-профиль в максимально компактный текст для контекста LLM."""
    lines = [f"DATABASE: {profile['db_name']} (tables: {profile['table_count']})"]

    for tbl_name, tbl in profile["tables"].items():
        lines.append(f"\nTABLE {tbl_name} (rows={tbl['row_count']}):")
        for c in tbl["columns"]:
            flags = []
            if c["is_pk"]:
                flags.append("PK")
            if c["fk_ref"]:
                flags.append(f"FK->{c['fk_ref']}")
            flag_str = f" [{', '.join(flags)}]" if flags else ""
            samples_str = ", ".join(repr(s) for s in c["samples"])
            lines.append(
                f"  - {c['name']} ({c['type']}){flag_str} | "
                f"uniq={c['n_unique']}, null={c['null_ratio']:.0%} | "
                f"samples=[{samples_str}]"
            )

    return "\n".join(lines)


def save_profile(profile: dict[str, Any], out_path: str | Path) -> None:
    """Сохраняет профиль в JSON-файл."""
    Path(out_path).write_text(
        json.dumps(profile, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )