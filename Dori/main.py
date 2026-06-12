"""
Telegram-бот без памяти: на каждое сообщение пользователя — один запрос к Chat Completions.
История диалога не хранится; в модель уходит только текущее сообщение.

Установка зависимостей:
    pip install -r requirements.txt

Локально положите переменные в файл .env в папке с main.py (ищется по пути скрипта, не по cwd).

Переменные окружения (обязательные):
    BOT_TOKEN       — токен бота от @BotFather
    OPENAI_API_KEY  — ключ для OpenAI-совместимого API

Переменные окружения (опциональные):
    OPENAI_API_BASE — базовый URL прокси (OpenAI-совместимый эндпоинт).
                      Пример: https://your-proxy.example/v1
                      Если не задан — используется официальный api.openai.com.
    OPENAI_MODEL    — имя модели, например gpt-4 или gpt-3.5-turbo (по умолчанию gpt-3.5-turbo).
    SYSTEM_PROMPT   — системное сообщение для модели (в API: role=system).
    LOG_LEVEL       — уровень логов: DEBUG, INFO, WARNING, ERROR (по умолчанию INFO).
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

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

if TYPE_CHECKING:
    from aiogram.types import Message

# .env рядом с main.py (запуск из любой cwd, например из корня LLM_bots)
_ENV_FILE = Path(__file__).resolve().parent / ".env"
load_dotenv(_ENV_FILE)


# ---------------------------------------------------------------------------
# Логирование
# ---------------------------------------------------------------------------
def _setup_logging() -> None:
    level_name = os.environ.get("LOG_LEVEL", "INFO").strip().upper()
    level = getattr(logging, level_name, None)
    if not isinstance(level, int):
        level = logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    # Меньше шума от HTTP-клиентов и aiogram в консоли
    for name in ("aiogram", "aiohttp", "httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)


_setup_logging()
log = logging.getLogger(__name__)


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


# ---------------------------------------------------------------------------
# Конфигурация из окружения
# ---------------------------------------------------------------------------
def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        log.error("Не задана переменная окружения %s", name)
        sys.exit(1)
    return value


BOT_TOKEN = _require_env("BOT_TOKEN")
OPENAI_API_KEY = _require_env("OPENAI_API_KEY")

# URL прокси: многие сервисы ожидают путь с суффиксом /v1 (как у OpenAI).
OPENAI_API_BASE = os.environ.get("OPENAI_API_BASE", "").strip() or None
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-3.5-turbo").strip()

# Системный промпт: задаёт тон ответов модели (можно переопределить в .env)
_DEFAULT_SYSTEM = "Ты дружелюбный и лаконичный помощник, отвечаешь по делу"
SYSTEM_PROMPT = (os.environ.get("SYSTEM_PROMPT", _DEFAULT_SYSTEM) or "").strip() or _DEFAULT_SYSTEM

# Асинхронный клиент OpenAI (base_url задаёт прокси при необходимости)
openai_client = AsyncOpenAI(
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_API_BASE,
)

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()


@dp.message(CommandStart())
async def cmd_start(message: Message) -> None:
    """Приветствие при /start."""
    log.info("/start от %s, chat_id=%s", _user_label(message), message.chat.id)
    await message.answer(
        "Привет! Напиши текстовое сообщение — отвечу через нейросеть.\n"
        "Контекст прошлых сообщений не помню: каждый раз смотрю только на текущее."
    )


@dp.message(Command("help"))
async def cmd_help(message: Message) -> None:
    """Краткая справка."""
    log.info("/help от %s, chat_id=%s", _user_label(message), message.chat.id)
    await message.answer(
        "Отправь любое текстовое сообщение — получишь ответ от модели.\n"
        f"Сейчас используется модель: <code>{OPENAI_MODEL}</code>",
        parse_mode=ParseMode.HTML,
    )


@dp.message()
async def on_any_message(message: Message) -> None:
    """
    Любое сообщение: берём только текст текущего сообщения и запрашиваем completion.
    Без истории диалога: system + текущее user-сообщение.
    """
    # Игнорируем не-текст (стикеры, фото и т.д.)
    if not message.text:
        log.info(
            "Не-текст от %s, chat_id=%s, content_type=%s",
            _user_label(message),
            message.chat.id,
            message.content_type,
        )
        await message.answer("Пожалуйста, отправь текстовое сообщение.")
        return

    user_text = message.text
    log.info(
        "Сообщение от %s, chat_id=%s, len=%s, preview=%r",
        _user_label(message),
        message.chat.id,
        len(user_text),
        _preview_text(user_text),
    )
    log.debug("Полный текст пользователя: %s", user_text)

    t0 = time.monotonic()
    try:
        # Chat Completions API (совместим с OpenAI и большинством прокси)
        response = await openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ],
        )
    except AuthenticationError:
        log.exception(
            "401: неверный или чужой API-ключ (%s, chat_id=%s)",
            _user_label(message),
            message.chat.id,
        )
        await message.answer(
            "API-ключ не принят (401). Проверь в .env переменную OPENAI_API_KEY: "
            "для OpenAI возьми ключ на platform.openai.com; если используешь прокси — "
            "ключ выдаёт прокси, и часто нужен OPENAI_API_BASE (URL с /v1)."
        )
        return
    except RateLimitError:
        log.exception(
            "429: лимит запросов (%s, chat_id=%s)",
            _user_label(message),
            message.chat.id,
        )
        await message.answer(
            "Превышен лимит запросов к API (429). Подожди немного или смени тариф/ключ."
        )
        return
    except BadRequestError:
        log.exception(
            "400: неверный запрос (%s, chat_id=%s)",
            _user_label(message),
            message.chat.id,
        )
        await message.answer(
            "Запрос отклонён (400). Часто это неверное имя модели — проверь OPENAI_MODEL "
            "в .env под твой провайдер."
        )
        return
    except APITimeoutError:
        log.exception(
            "Таймаут API (%s, chat_id=%s)",
            _user_label(message),
            message.chat.id,
        )
        await message.answer("Сервер API не ответил вовремя. Попробуй ещё раз позже.")
        return
    except APIConnectionError:
        log.exception(
            "Нет соединения с API (%s, chat_id=%s)",
            _user_label(message),
            message.chat.id,
        )
        await message.answer(
            "Не удаётся подключиться к API. Проверь интернет и OPENAI_API_BASE (если прокси)."
        )
        return
    except APIStatusError as err:
        log.exception(
            "HTTP %s от API (%s, chat_id=%s)",
            err.status_code,
            _user_label(message),
            message.chat.id,
        )
        await message.answer(
            f"Сервис модели вернул ошибку (код {err.status_code}). "
            "Смотри лог бота; при прокси проверь URL и ключ."
        )
        return
    except OpenAIError:
        log.exception(
            "Ошибка клиента OpenAI (%s, chat_id=%s)",
            _user_label(message),
            message.chat.id,
        )
        await message.answer("Ошибка при обращении к API. Подробности в логе сервера бота.")
        return
    except Exception:
        log.exception(
            "Неожиданная ошибка (%s, chat_id=%s)",
            _user_label(message),
            message.chat.id,
        )
        await message.answer("Внутренняя ошибка бота. Администратор может посмотреть лог.")
        return

    elapsed_ms = (time.monotonic() - t0) * 1000.0

    # Извлекаем текст ответа
    choice = response.choices[0] if response.choices else None
    reply_text = (
        choice.message.content.strip()
        if choice and choice.message and choice.message.content
        else ""
    )

    if not reply_text:
        log.warning(
            "Пустой ответ модели (%s, chat_id=%s, %.0f ms)",
            _user_label(message),
            message.chat.id,
            elapsed_ms,
        )
        await message.answer("Модель вернула пустой ответ.")
        return

    log.info(
        "Ответ модели (%s, chat_id=%s): len=%s, %.0f ms, preview=%r",
        _user_label(message),
        message.chat.id,
        len(reply_text),
        elapsed_ms,
        _preview_text(reply_text),
    )
    log.debug("Полный ответ модели: %s", reply_text)

    # Telegram ограничивает длину сообщения; при необходимости режем на части
    max_len = 4096
    for i in range(0, len(reply_text), max_len):
        chunk = reply_text[i : i + max_len]
        await message.answer(chunk)


async def main() -> None:
    """Точка входа: запуск long polling."""
    log.info(
        "Старт polling: модель=%s, log_level=%s",
        OPENAI_MODEL,
        logging.getLevelName(log.getEffectiveLevel()),
    )
    if OPENAI_API_BASE:
        log.info("Прокси API: %s", OPENAI_API_BASE)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
