import os
import asyncio
import logging
from typing import Any, Dict

import httpx
from dotenv import load_dotenv
from telegram import (
    Update,
    ReplyKeyboardMarkup,
    BotCommand
)
from telegram.constants import ParseMode, ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
)

load_dotenv()

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
PROXY_URL = os.getenv("PROXY_URL", "").strip()
BACKEND_URL = "http://127.0.0.1:8000/process"

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", level=logging.INFO
)
logger = logging.getLogger(__name__)

# Клавиатура
KEYBOARD = [
    ["Что такое LQR?", "Сформулируй теорему Харитонова"],
    ["Объясни фильтр Калмана", "Что такое LMI?"],
]
REPLY_MARKUP = ReplyKeyboardMarkup(KEYBOARD, resize_keyboard=True)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    await update.message.reply_html(
        f"Привет, <b>{user.first_name}</b>! 👋\n\n"
        f"Я — интеллектуальный ассистент по курсу <b>Теории автоматического управления </b>.\n"
        f"Задай мне вопрос по лекциям, и я найду ответ с формулами и пояснениями.\n\n"
        f"<i>Например: «Сформулируй теорему Харитонова» или «В чем суть МНК?»</i>",
        reply_markup=REPLY_MARKUP,
    )
    await context.bot.set_my_commands([
        BotCommand("start", "Запустить бота"),
        BotCommand("help", "Помощь")
    ])


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_html(
        "<b>Помощь по боту</b>\n\n"
        "Просто напиши свой вопрос текстом. Я понимаю сложные математические термины и аббревиатуры (LQR, МНК, LMI).\n\n"
        "Я использую базу лекций университета, поэтому ответ всегда будет подкреплен источником."
    )


def split_message(text: str, limit: int = 4000) -> list[str]:
    """Безопасное разбиение длинных сообщений для Telegram."""
    if len(text) <= limit:
        return [text]
    
    parts = []
    while text:
        if len(text) <= limit:
            parts.append(text)
            break
            
        split_at = text.rfind('\n', 0, limit)
        if split_at == -1:
            split_at = text.rfind(' ', 0, limit)
        if split_at == -1:
            split_at = limit
            
        parts.append(text[:split_at])
        text = text[split_at:].lstrip()
        
    return parts


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_text = update.message.text
    user_id = update.effective_user.id
    
    # Индикатор набора текста
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.TYPING)
    
    payload = {"request": user_text, "user_id": user_id}
    
    # Увеличенный таймаут для LLM
    timeout = httpx.Timeout(300.0, connect=10.0)
    
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(BACKEND_URL, json=payload)
            response.raise_for_status()
            data = response.json()
            bot_response = data.get("response", "Произошла ошибка на сервере.")
            
    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP Error: {e.response.status_code} - {e.response.text}")
        bot_response = "⚠️ Сервер перегружен. Попробуйте позже или переформулируйте вопрос."
    except httpx.RequestError as e:
        logger.error(f"Request Error: {e}")
        bot_response = "⚠️ Превышено время ожидания ответа от нейросети. Попробуйте задать более конкретный вопрос."
    except Exception as e:
        logger.error(f"Unexpected Error: {e}")
        bot_response = "⚠️ Произошла непредвиденная ошибка. Администратор уже уведомлен."
        
    # Разбиваем и отправляем
    messages = split_message(bot_response)
    
    for msg in messages:
        try:
            await update.message.reply_text(msg, parse_mode=ParseMode.MARKDOWN, reply_markup=REPLY_MARKUP)
        except Exception:
            # Фолбэк на обычный текст, если Markdown сломан
            await update.message.reply_text(msg, reply_markup=REPLY_MARKUP)
        await asyncio.sleep(0.1) # Анти-флуд лимит Telegram


def main() -> None:
    if not TELEGRAM_TOKEN:
        raise ValueError("TELEGRAM_TOKEN не найден в .env файле!")
        
    builder = Application.builder().token(TELEGRAM_TOKEN)
    
    if PROXY_URL:
        import socks
        builder = builder.proxy(PROXY_URL).get_updates_proxy(PROXY_URL)
        logger.info(f"Используется прокси: {PROXY_URL}")
        
    application = builder.build()

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("Бот запущен...")
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()