import asyncio
import logging
import os
from contextlib import AsyncExitStack, closing

import httpx
from telethon import TelegramClient, errors, types

from .store import DATA, Post, open_db, prune, save
from .web import web_posts

log = logging.getLogger(__name__)


def telegram_client():
    api_id, api_hash = os.getenv("TG_API_ID"), os.getenv("TG_API_HASH")
    if not api_id or not api_hash:
        raise ValueError("Для Telegram-каналов задайте TG_API_ID и TG_API_HASH")
    return TelegramClient(str(DATA / "reader"), int(api_id), api_hash,
                          connection_retries=1, request_retries=1, flood_sleep_threshold=0)


async def login():
    client = telegram_client()
    try:
        await client.start()
        if (await client.get_me()).bot:
            await client.log_out()
            raise ValueError("Для чтения каналов нужен пользовательский аккаунт")
    finally:
        await client.disconnect()


async def collect_channel(client, db, url, limit):
    handle = url.rsplit("/", 1)[-1]
    channel = await client.get_entity(handle)
    if not isinstance(channel, types.Channel) or not channel.broadcast:
        raise ValueError("Адрес не принадлежит вещательному Telegram-каналу")
    row = db.execute("SELECT last_id FROM cursors WHERE source=?", (url,)).fetchone()
    last = row["last_id"] if row else 0
    initial = not last
    added = 0
    batch = []
    # Bootstrap from the latest messages. On later runs drain the backlog oldest first.
    # Commit each page with its cursor so that a timeout can resume safely.
    async for msg in client.iter_messages(channel, limit=limit if initial else None,
                                          min_id=last, reverse=not initial):
        batch.append(msg)
        if len(batch) == 50 and not initial:
            added += store_messages(db, url, batch)
            batch.clear()
    if batch:
        added += store_messages(db, url, batch)
    return added


def store_messages(db, url, messages):
    count = 0
    with db:
        for msg in messages:
            text = (msg.raw_text or "").strip()
            if text:
                count += save(db, url, Post(f"{url}/{msg.id}", text.splitlines()[0], text, msg.date))
        db.execute("INSERT OR REPLACE INTO cursors VALUES(?,?)", (url, max(m.id for m in messages)))
    return count


async def collect(sources, limit=10, pause=1.0):
    count = 0
    errors_count = 0
    async with AsyncExitStack() as stack:
        db = stack.enter_context(closing(open_db()))
        prune(db)
        web = await stack.enter_async_context(httpx.AsyncClient(
            headers={"User-Agent": "SilviNewsBot/1.0 (text news reader)", "Accept-Language": "ru,en;q=0.5"},
            timeout=httpx.Timeout(12, connect=6), trust_env=False))
        tg = None
        if any(url.startswith("https://t.me/") for url in sources):
            try:
                if not (DATA / "reader.session").exists():
                    raise ValueError("Сессия отсутствует. Выполните login для чтения каналов")
                tg = telegram_client()
                stack.push_async_callback(tg.disconnect)
                await asyncio.wait_for(tg.connect(), 30)
                if not await tg.is_user_authorized():
                    raise ValueError("Сессия истекла. Выполните login")
            except Exception as exc:
                log.warning("Telegram недоступен: %s", exc)
                tg = None
        for url in sources:
            try:
                if url.startswith("https://t.me/"):
                    if tg is None:
                        log.warning("Канал %s пропущен: Telegram недоступен", url)
                        errors_count += 1
                        continue
                    added = await asyncio.wait_for(collect_channel(tg, db, url, limit), 120)
                else:
                    posts = await asyncio.wait_for(web_posts(web, url, limit, pause), 180)
                    with db:
                        added = sum(save(db, url, post) for post in posts)
                count += added
                log.info("%s: добавлено %d", url, added)
            except errors.FloodWaitError as exc:
                log.warning("%s: Telegram просит паузу %s с. Каналы отложены", url, exc.seconds)
                tg = None
                errors_count += 1
            except Exception as exc:
                errors_count += 1
                log.warning("Ошибка источника %s: %s %s", url, type(exc).__name__, exc)
            await asyncio.sleep(pause)
        prune(db)
    log.info("Обход завершён. Добавлено: %d. Ошибок/пропусков источников: %d", count, errors_count)
    return count

