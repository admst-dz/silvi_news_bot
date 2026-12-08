import asyncio
import logging
import os
import sys
from zoneinfo import ZoneInfo

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandStart
from aiogram.types import LinkPreviewOptions, Message
from apscheduler.schedulers.asyncio import AsyncIOScheduler

log = logging.getLogger(__name__)
HELP = ("Задайте вопрос о публикациях из каналов и новостных сайтов. "
        "Например, «Что пишут об ИИ в белорусском маркетинге?» "
        "В ответе будут выдержки и ссылки на публикации.")


async def worker(action, text=None, timeout=None):
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "silvi", action, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE)
    try:
        out, _ = await asyncio.wait_for(process.communicate(text.encode() if text else b""), timeout)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    if process.returncode not in (0, 75):
        raise RuntimeError(f"Процесс {action} завершился с кодом {process.returncode}")
    return out.decode().strip()


def dispatcher():
    dp = Dispatcher()
    busy = asyncio.Lock()

    @dp.message(CommandStart())
    @dp.message(Command("help"))
    async def help_user(message: Message):
        await message.answer(HELP)

    @dp.message(F.text)
    async def respond(message: Message):
        question = message.text.strip()
        if not question or len(question) > 1500:
            await message.answer("Введите вопрос длиной до 1500 символов.")
            return
        if busy.locked():
            await message.answer("Бот обрабатывает другой вопрос. Попробуйте чуть позже.")
            return
        async with busy:
            try:
                reply = await worker("ask", question, timeout=180)
            except Exception:
                log.exception("Ошибка поиска")
                reply = "Поиск временно недоступен. Попробуйте позже."
        # One paragraph or source line per block keeps long Telegram messages readable.
        chunk = ""
        for line in reply.splitlines():
            if len((chunk + line).encode("utf-16-le")) > 7900:
                await message.answer(chunk.rstrip(), link_preview_options=LinkPreviewOptions(is_disabled=True))
                chunk = ""
            chunk += line + "\n"
        if chunk.strip():
            await message.answer(chunk.rstrip(), link_preview_options=LinkPreviewOptions(is_disabled=True))

    @dp.message()
    async def need_text(message: Message):
        await message.answer("Пришлите вопрос текстом.")

    return dp


async def serve():
    if not os.getenv("BOT_TOKEN"):
        raise ValueError("Укажите BOT_TOKEN в .env")
    bot = Bot(os.environ["BOT_TOKEN"])
    dp = dispatcher()

    async def refresh():
        await worker("ingest")

    scheduler = AsyncIOScheduler(timezone=ZoneInfo("Europe/Minsk"))
    scheduler.add_job(refresh, "cron", hour=int(os.getenv("INGEST_HOUR", "2")), minute=0,
                      max_instances=1, coalesce=True, misfire_grace_time=3600)
    scheduler.start()
    try:
        await dp.start_polling(bot, allowed_updates=["message"], tasks_concurrency_limit=20)
    finally:
        scheduler.shutdown(wait=False)
        await bot.session.close()
