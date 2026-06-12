"""
Telegram-бот на aiogram 3 + OpenAI Chat Completions. Для каждого user_id в RAM хранится
до N последних реплик диалога (user/assistant); в запрос к модели уходят
system (с тезисами из SQLite), эта история и текущее сообщение пользователя.

Установка:
    pip install -r requirements.txt

Файл .env — в той же папке, что и main.py (путь не зависит от cwd).

Обязательные переменные окружения:
    BOT_TOKEN, OPENAI_API_KEY

Опциональные:
    OPENAI_API_BASE      — URL прокси (часто с суффиксом /v1)
    OPENAI_MODEL         — модель (по умолчанию gpt-3.5-turbo)
    SYSTEM_PROMPT        — системное сообщение для Chat Completions
    HISTORY_MAX_MESSAGES — глубина буфера реплик в RAM на пользователя (по умолчанию 10)
    SQLITE_PATH          — файл SQLite (по умолчанию nemo.sqlite3 рядом с main.py)
    LOG_LEVEL            — DEBUG, INFO, WARNING, ERROR

Долговременные тезисы: модуль bd.py (SQLite), таблица user_<id>, после каждого ответа
модель выделяет тезисы и пишет их в БД; при следующем запросе они подмешиваются в system.

Команды сброса: /reset — весь контекст (RAM + SQLite); /clear — только RAM; /forgetdb — только БД.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import bd

from aiogram import Bot, Dispatcher
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandStart
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    OpenAIError,
    RateLimitError,
)
from openai.types.chat import ChatCompletionMessageParam

if TYPE_CHECKING:
    from aiogram.types import Message

# ---------------------------------------------------------------------------
# .env и логирование
# ---------------------------------------------------------------------------
_ENV_FILE = Path(__file__).resolve().parent / ".env"
load_dotenv(_ENV_FILE)


def _setup_logging() -> None:
    level_name = os.environ.get("LOG_LEVEL", "INFO").strip().upper()
    level = getattr(logging, level_name, None)
    if not isinstance(level, int):
        level = logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    for name in ("aiogram", "aiohttp", "httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)


_setup_logging()
log = logging.getLogger(__name__)

_sqlite_raw = os.environ.get("SQLITE_PATH", "").strip()
bd.init_db(Path(_sqlite_raw) if _sqlite_raw else None)


def _user_label(message: Message) -> str:
    u = message.from_user
    if not u:
        return "user=?"
    uname = f"@{u.username}" if u.username else ""
    return f"user_id={u.id}{uname}"


def _preview_text(text: str, max_len: int = 120) -> str:
    t = text.replace("\n", " ").strip()
    if len(t) <= max_len:
        return t
    return t[: max_len - 1] + "…"


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        log.error("Не задана переменная окружения %s", name)
        sys.exit(1)
    return value


BOT_TOKEN = _require_env("BOT_TOKEN")
OPENAI_API_KEY = _require_env("OPENAI_API_KEY")
OPENAI_API_BASE = os.environ.get("OPENAI_API_BASE", "").strip() or None
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-3.5-turbo").strip()

_DEFAULT_SYSTEM = "Ты дружелюбный и лаконичный помощник, отвечаешь по делу"
SYSTEM_PROMPT = (os.environ.get("SYSTEM_PROMPT", _DEFAULT_SYSTEM) or "").strip() or _DEFAULT_SYSTEM

# Сколько последних реплик (user + assistant) держим в буфере в RAM на пользователя
def _history_max() -> int:
    raw = os.environ.get("HISTORY_MAX_MESSAGES", "10").strip()
    try:
        n = int(raw)
    except ValueError:
        return 10
    return max(1, min(n, 100))  # разумные границы


HISTORY_MAX_MESSAGES = _history_max()

openai_client = AsyncOpenAI(
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_API_BASE,
)

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()

# user_id -> список словарей {"role": "user"|"assistant", "content": "..."}
# Буфер реплик в RAM; после перезапуска бота обнуляется.
_memory: dict[int, list[ChatCompletionMessageParam]] = {}
_memory_lock = asyncio.Lock()


def _trim_history(messages: list[ChatCompletionMessageParam]) -> None:
    """Оставляем не больше HISTORY_MAX_MESSAGES последних реплик."""
    overflow = len(messages) - HISTORY_MAX_MESSAGES
    if overflow > 0:
        del messages[0:overflow]


def _system_with_db_theses(base_system: str, theses: list[str]) -> str:
    """Добавляет к системному промпту блок с тезисами из SQLite."""
    if not theses:
        return base_system
    lines = "\n".join(f"• {t}" for t in theses)
    return (
        f"{base_system}\n\n"
        f"---\n"
        f"Тезисы из базы данных (SQLite), сохранённые в прошлых диалогах с этим пользователем:\n"
        f"{lines}"
    )


_THESIS_EXTRACT_SYSTEM = (
    "Ты выделяешь лаконичные тезисы для сохранения в базе данных чат-бота. "
    "Только факты, предпочтения пользователя и договорённости из последнего обмена. "
    "Без выдумок. Ответ — только список строк, каждая с новой строки, без нумерации."
)


def _parse_thesis_lines(raw: str, max_items: int = 8) -> list[str]:
    out: list[str] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        s = re.sub(r"^\d+[.)]\s*", "", s)
        s = re.sub(r"^[-*•]\s*", "", s)
        if len(s) > 400:
            s = s[:399] + "…"
        out.append(s)
        if len(out) >= max_items:
            break
    return out


async def _extract_theses_from_turn(user_text: str, assistant_text: str) -> list[str]:
    """Второй вызов модели: извлечь тезисы из пары реплик (не блокирует пользователя при сбое)."""
    user_block = (
        f"Сообщение пользователя:\n{user_text}\n\n"
        f"Ответ ассистента:\n{assistant_text}\n\n"
        "Выпиши от 1 до 5 лаконичных тезисов, которые стоит запомнить. "
        "Если запоминать нечего — одна строка: (нет)."
    )
    try:
        resp = await openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": _THESIS_EXTRACT_SYSTEM},
                {"role": "user", "content": user_block},
            ],
            max_tokens=400,
            temperature=0.2,
        )
    except Exception:
        log.exception("Не удалось сгенерировать тезисы для БД")
        return []
    ch = resp.choices[0] if resp.choices else None
    raw = (
        ch.message.content.strip()
        if ch and ch.message and ch.message.content
        else ""
    )
    if not raw or raw.lower().startswith("(нет)"):
        return []
    return _parse_thesis_lines(raw)


@dp.message(CommandStart())
async def cmd_start(message: Message) -> None:
    """Приветствие и сброс буфера реплик в RAM."""
    uid = message.from_user.id if message.from_user else message.chat.id
    async with _memory_lock:
        _memory.pop(uid, None)
    log.info("/start от %s, chat_id=%s — буфер в RAM очищен", _user_label(message), message.chat.id)
    await message.answer(
        f"Привет! Я учитываю последние {HISTORY_MAX_MESSAGES} сообщений нашего диалога "
        "(твои и мои) и тезисы из базы. Пиши в чат — продолжим тему.\n"
        "<b>/reset</b> — полный сброс контекста (буфер в RAM и тезисы в SQLite).\n"
        "/clear — только буфер последних реплик в RAM.\n"
        "/forgetdb — только тезисы в базе.",
        parse_mode=ParseMode.HTML,
    )


@dp.message(Command("help"))
async def cmd_help(message: Message) -> None:
    log.info("/help от %s", _user_label(message))
    await message.answer(
        f"Отправляй текст — отвечу с учётом последних {HISTORY_MAX_MESSAGES} сообщений.\n"
        f"Модель: <code>{OPENAI_MODEL}</code>\n\n"
        "<b>/reset</b> — принудительно очистить весь контекст: буфер в RAM и тезисы в БД.\n"
        "/clear — очистить только буфер последних реплик в RAM.\n"
        "/forgetdb — удалить только тезисы в SQLite.",
        parse_mode=ParseMode.HTML,
    )


@dp.message(Command("reset"))
async def cmd_reset(message: Message) -> None:
    """Полный сброс контекста: буфер в RAM + таблица тезисов в SQLite."""
    uid = message.from_user.id if message.from_user else message.chat.id
    async with _memory_lock:
        _memory.pop(uid, None)
    try:
        await bd.drop_user_table(uid)
    except Exception:
        log.exception("/reset: ошибка SQLite (%s)", _user_label(message))
        await message.answer(
            "Буфер в RAM очищен, но не удалось сбросить таблицу в БД. Смотри лог."
        )
        return
    log.info("/reset от %s — полный сброс контекста (RAM + SQLite)", _user_label(message))
    await message.answer(
        "Контекст полностью сброшен: буфер в RAM и сохранённые тезисы в базе удалены."
    )


@dp.message(Command("forgetdb"))
async def cmd_forgetdb(message: Message) -> None:
    """Удалить таблицу тезисов пользователя (SQLite)."""
    uid = message.from_user.id if message.from_user else message.chat.id
    try:
        await bd.drop_user_table(uid)
    except Exception:
        log.exception("forgetdb (%s)", _user_label(message))
        await message.answer("Не удалось очистить таблицу в БД. Смотри лог.")
        return
    log.info("/forgetdb от %s", _user_label(message))
    await message.answer("Таблица с тезисами в базе данных удалена.")


@dp.message(Command("clear"))
async def cmd_clear(message: Message) -> None:
    """Очистить буфер истории для пользователя."""
    uid = message.from_user.id if message.from_user else message.chat.id
    async with _memory_lock:
        _memory.pop(uid, None)
    log.info("/clear от %s", _user_label(message))
    await message.answer("Буфер последних реплик в RAM очищен.")


@dp.message()
async def on_text_message(message: Message) -> None:
    """
    Добавляем текущее сообщение пользователя к запросу: system + буфер истории + это сообщение.
    После ответа модели сохраняем в буфер пару (user, assistant) и обрезаем хвост.
    """
    if not message.text:
        await message.answer("Нужно текстовое сообщение.")
        return

    uid = message.from_user.id if message.from_user else message.chat.id
    user_text = message.text

    log.info(
        "Сообщение от %s, len=%s, preview=%r",
        _user_label(message),
        len(user_text),
        _preview_text(user_text),
    )

    # Снимаем копию истории и собираем запрос (без изменения буфера до успешного ответа)
    async with _memory_lock:
        prior = list(_memory.get(uid, []))

    # Тезисы из SQLite (таблица user_<id> создаётся при первом обращении)
    db_theses = await bd.fetch_theses(uid)
    system_content = _system_with_db_theses(SYSTEM_PROMPT, db_theses)

    current_user_msg: ChatCompletionMessageParam = {
        "role": "user",
        "content": user_text,
    }
    api_messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": system_content},
        *prior,
        current_user_msg,
    ]

    t0 = time.monotonic()
    try:
        response = await openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=api_messages,
        )
    except AuthenticationError:
        log.exception("401 (%s)", _user_label(message))
        await message.answer(
            "API-ключ не принят (401). Проверь OPENAI_API_KEY и при прокси — OPENAI_API_BASE."
        )
        return
    except RateLimitError:
        log.exception("429 (%s)", _user_label(message))
        await message.answer("Лимит запросов (429). Попробуй позже.")
        return
    except BadRequestError:
        log.exception("400 (%s)", _user_label(message))
        await message.answer("Запрос отклонён (400). Проверь OPENAI_MODEL в .env.")
        return
    except APITimeoutError:
        log.exception("Таймаут (%s)", _user_label(message))
        await message.answer("Таймаут API. Попробуй ещё раз.")
        return
    except APIConnectionError:
        log.exception("Нет соединения (%s)", _user_label(message))
        await message.answer("Нет связи с API. Проверь сеть и OPENAI_API_BASE.")
        return
    except APIStatusError as err:
        log.exception("HTTP %s (%s)", err.status_code, _user_label(message))
        await message.answer(f"Ошибка API (код {err.status_code}). Смотри лог бота.")
        return
    except OpenAIError:
        log.exception("OpenAIError (%s)", _user_label(message))
        await message.answer("Ошибка API. Подробности в логе.")
        return
    except Exception:
        log.exception("Неожиданная ошибка (%s)", _user_label(message))
        await message.answer("Внутренняя ошибка бота.")
        return

    elapsed_ms = (time.monotonic() - t0) * 1000.0
    choice = response.choices[0] if response.choices else None
    reply_text = (
        choice.message.content.strip()
        if choice and choice.message and choice.message.content
        else ""
    )

    if not reply_text:
        log.warning("Пустой ответ модели (%s, %.0f ms)", _user_label(message), elapsed_ms)
        await message.answer("Модель вернула пустой ответ.")
        return

    # Успех: дописываем в RAM текущее сообщение пользователя и ответ ассистента
    async with _memory_lock:
        buf = _memory.setdefault(uid, [])
        buf.append({"role": "user", "content": user_text})
        buf.append({"role": "assistant", "content": reply_text})
        _trim_history(buf)
        buf_len = len(buf)

    log.info(
        "Ответ (%s): reply_len=%s, %.0f ms, в буфере сообщений: %s",
        _user_label(message),
        len(reply_text),
        elapsed_ms,
        buf_len,
    )

    max_len = 4096
    for i in range(0, len(reply_text), max_len):
        await message.answer(reply_text[i : i + max_len])

    new_theses = await _extract_theses_from_turn(user_text, reply_text)
    if new_theses:
        await bd.append_theses(uid, new_theses)
        log.info("В БД добавлено тезисов для %s: %s", _user_label(message), len(new_theses))


async def main() -> None:
    log.info(
        "Старт Nemo: модель=%s, history_max=%s, log_level=%s",
        OPENAI_MODEL,
        HISTORY_MAX_MESSAGES,
        logging.getLevelName(log.getEffectiveLevel()),
    )
    if OPENAI_API_BASE:
        log.info("Прокси API: %s", OPENAI_API_BASE)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
