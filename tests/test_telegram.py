import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from aiogram import Bot
from aiogram.types import Chat, Message, Update, User
from telethon.tl.types import Channel

from silvi.bot import dispatcher
from silvi.ingest import collect_channel
from silvi.store import now, open_db


class TelegramTest(unittest.IsolatedAsyncioTestCase):
    async def test_channel_cursor_includes_media_only_message(self):
        options = []
        channel = Channel(id=1, title="Канал", photo=None, date=now(), broadcast=True)
        async def messages(entity, **kwargs):
            options.append(kwargs)
            batch = [(21, ""), (20, "Новость дня")] if not kwargs["min_id"] else [(22, "Вторая новость")]
            for mid, body in batch:
                yield SimpleNamespace(id=mid, raw_text=body, date=now())
        client = SimpleNamespace(get_entity=AsyncMock(return_value=channel), iter_messages=messages)
        url = "https://t.me/channel"
        with tempfile.TemporaryDirectory() as tmp:
            db = open_db(Path(tmp))
            try:
                self.assertEqual(await collect_channel(client, db, url, 10), 1)
                self.assertEqual(db.execute("SELECT last_id FROM cursors").fetchone()[0], 21)
                self.assertEqual(await collect_channel(client, db, url, 10), 1)
                self.assertEqual(db.execute("SELECT last_id FROM cursors").fetchone()[0], 22)
                self.assertEqual([r[0] for r in db.execute("SELECT url FROM posts ORDER BY id")],
                                 [url + "/20", url + "/22"])
            finally:
                db.close()
        self.assertEqual(options, [{"limit": 10, "min_id": 0, "reverse": False},
                                   {"limit": None, "min_id": 21, "reverse": True}])

    async def test_command_question_and_attachment_through_dispatcher(self):
        dp = dispatcher()
        bot = Bot("1000:local_test_token")
        self.addAsyncCleanup(bot.session.close)
        message = Message(message_id=1, chat=Chat(id=8, type="private"), date=now(),
                          from_user=User(id=7, first_name="Test", is_bot=False))
        captured = []
        async def request(session, bot, method, timeout=None):
            captured.append(method.text)
            return message
        with patch.object(type(bot.session), "make_request", request), \
                patch("silvi.bot.worker", AsyncMock(return_value="Результат [1]\n[1] https://example.org/n")) as worker:
            for i, content in enumerate([{"text":"/start"}, {"text":"/help"}, {"text":"Что нового?"}, {}]):
                update = Update(update_id=i, message=message.model_copy(update=content))
                await dp.feed_update(bot, update)
        self.assertEqual(captured[0], captured[1])
        self.assertIn("Задайте вопрос", captured[0])
        self.assertIn("https://example.org/n", captured[2])
        self.assertIn("текстом", captured[3])
        worker.assert_awaited_once_with("ask", "Что нового?", timeout=180)
