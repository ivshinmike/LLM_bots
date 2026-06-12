"""
SQLite 3: для каждого пользователя — отдельная таблица `user_<id>` (id как в Telegram).
В таблице по одной строке на тезис (текст).

Имя таблицы в SQL заключается в кавычки, чтобы корректно работать с отрицательными
chat_id (супергруппы и т.п.).

Все операции с диском выполняются в asyncio.to_thread, чтобы не блокировать event loop.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from pathlib import Path

log = logging.getLogger(__name__)

_db_path: Path | None = None


def init_db(path: Path | None = None) -> None:
    """Путь к файлу БД. По умолчанию — nemo.sqlite3 рядом с этим модулем."""
    global _db_path
    _db_path = path if path is not None else Path(__file__).resolve().parent / "nemo.sqlite3"
    _db_path.parent.mkdir(parents=True, exist_ok=True)
    log.info("SQLite: файл базы %s", _db_path)


def _path() -> Path:
    if _db_path is None:
        init_db()
    assert _db_path is not None
    return _db_path


def _table_ident(user_id: int) -> str:
    """Идентификатор таблицы для SQL: \"user_<id>\"."""
    return f'"user_{user_id}"'


def _ensure_table_sync(user_id: int) -> None:
    """CREATE TABLE IF NOT EXISTS для данного пользователя."""
    ident = _table_ident(user_id)
    sql = f"""
    CREATE TABLE IF NOT EXISTS {ident} (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        thesis TEXT NOT NULL
    )
    """
    with sqlite3.connect(_path()) as conn:
        conn.execute(sql)
        conn.commit()


def _fetch_theses_sync(user_id: int) -> list[str]:
    """Создаёт таблицу при первом обращении и возвращает все тезисы по порядку id."""
    _ensure_table_sync(user_id)
    ident = _table_ident(user_id)
    with sqlite3.connect(_path()) as conn:
        cur = conn.execute(f"SELECT thesis FROM {ident} ORDER BY id ASC")
        return [row[0] for row in cur.fetchall()]


def _append_theses_sync(user_id: int, lines: list[str]) -> None:
    """Добавляет строки-тезисы (пустые отбрасываются)."""
    rows = [(ln.strip(),) for ln in lines if ln.strip()]
    if not rows:
        return
    _ensure_table_sync(user_id)
    ident = _table_ident(user_id)
    with sqlite3.connect(_path()) as conn:
        conn.executemany(f"INSERT INTO {ident} (thesis) VALUES (?)", rows)
        conn.commit()
    log.debug("SQLite user_%s: добавлено тезисов: %s", user_id, len(rows))


async def fetch_theses(user_id: int) -> list[str]:
    """Асинхронно: тезисы пользователя для подстановки в системный промпт."""
    return await asyncio.to_thread(_fetch_theses_sync, user_id)


async def append_theses(user_id: int, lines: list[str]) -> None:
    """Асинхронно: дописать тезисы после ответа бота."""
    await asyncio.to_thread(_append_theses_sync, user_id, lines)


def _drop_user_table_sync(user_id: int) -> None:
    ident = _table_ident(user_id)
    with sqlite3.connect(_path()) as conn:
        conn.execute(f"DROP TABLE IF EXISTS {ident}")
        conn.commit()
    log.info("SQLite: DROP TABLE user_%s", user_id)


async def drop_user_table(user_id: int) -> None:
    """Удалить таблицу пользователя (команда сброса долговременных тезисов)."""
    await asyncio.to_thread(_drop_user_table_sync, user_id)
