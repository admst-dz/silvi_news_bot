import fcntl
import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np

from silvi import ingest, search
from silvi.sources import EXTRA, canonical, catalog, key
from silvi.store import Post, now, open_db, prune, save
from silvi.web import web_posts


class CatalogTest(unittest.TestCase):
    def test_real_documents_and_extras(self):
        base = catalog(Path("docs"), False)
        self.assertIn("https://t.me/madcats", base)  # Word-only, marked dead.
        self.assertIn("https://t.me/madcats_ru", base)  # Different Excel address.
        self.assertIn("https://qmedia.by/blog", base)
        self.assertIn("https://qmedia.by", base)
        self.assertEqual(len(base), len({key(url) for url in base}))
        self.assertIsNone(canonical("https://www.facebook.com/group"))
        self.assertIsNone(canonical("https://youtube.com/watch?v=test"))
        self.assertEqual(canonical("https://t.me/s/OfficeLife_media/23"), "https://t.me/officelife_media")
        self.assertTrue(set(map(key, EXTRA)) <= set(map(key, catalog(Path("docs")))))


class WebTest(unittest.IsolatedAsyncioTestCase):
    async def test_discovery_and_media_filter(self):
        visited = []
        def fetch(request):
            path = request.url.path
            visited.append(path)
            pages = {
                "/": '<link type="application/rss+xml" href="/rss">',
                "/rss": """<rss version="2.0"><channel><item><title>Материал</title>
                    <link>https://test.example/item</link><description>Анонс</description>
                    <pubDate>Tue, 08 Dec 2026 10:00:00 GMT</pubDate>
                    <enclosure url="https://test.example/video.mp4" type="video/mp4" length="20"/>
                    </item></channel></rss>""",
                "/item": '<article><h1>Материал</h1><p>' + 'Подробный текст новости. ' * 7 + '</p></article>',
            }
            return httpx.Response(200, text=pages[path], headers={"Content-Type": "text/html; charset=utf-8"})
        async with httpx.AsyncClient(transport=httpx.MockTransport(fetch)) as client:
            posts = await web_posts(client, "https://test.example", 2, 0)
        self.assertEqual(visited, ["/", "/rss", "/item"])
        self.assertEqual(posts[0].published.day, 8)
        self.assertIn("Подробный текст", posts[0].body)

    async def test_feed_retains_trailing_slash_and_bbc_article_host(self):
        from silvi.web import entries, fetch
        rss = b'<rss version="2.0"><channel><item><title>Story</title><link>https://www.bbc.co.uk/russian/live/example/</link></item></channel></rss>'
        posts = entries(rss, "https://feeds.bbci.co.uk/russian/rss.xml", "bbc.com", 1)
        self.assertEqual(posts[0].url, "https://www.bbc.co.uk/russian/live/example/")
        def handler(request):
            if request.url.path == "/article":
                return httpx.Response(301, headers={"location": "/article/"})
            return httpx.Response(200, text="text", headers={"content-type":"text/html"})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            url, _ = await fetch(client, "https://test.example/article", "test.example")
        self.assertEqual(url, "https://test.example/article/")

    async def test_html_listing_and_redirect(self):
        def fetch(request):
            if request.url.path == "/":
                page = '<a href="/article">Подробности события в городе</a><a href="/movie.mp4">Видео</a>'
            elif request.url.path == "/article":
                page = '<h1>Событие</h1><article><p>' + 'Новость о мероприятии в городе. ' * 5 + '</p></article>'
            else:
                self.fail("Переход по посторонней ссылке")
            return httpx.Response(200, text=page, headers={"Content-Type": "text/html"})
        async with httpx.AsyncClient(transport=httpx.MockTransport(fetch)) as client:
            posts = await web_posts(client, "https://test.example", 3, 0)
        self.assertEqual([p.url for p in posts], ["https://test.example/article"])

    async def test_article_with_div_paragraphs_can_be_imported_directly(self):
        url = "https://test.example/news/1"
        html = """<h1>Новости бизнеса</h1><div itemprop="articleBody">
            <div class="article__text">В Минске открылась новая выставка продукции местных предприятий.</div>
            <div class="article__text">В выставке участвовали десятки компаний из разных городов.</div>
            </div><meta property="article:published_time" content="2026-12-09T10:00:00+03:00">"""
        transport = httpx.MockTransport(lambda request: httpx.Response(
            200, text=html, headers={"content-type": "text/html"}))
        async with httpx.AsyncClient(transport=transport) as client:
            posts = await web_posts(client, url, 1, 0, direct=True)
        self.assertEqual(posts[0].url, url)
        self.assertIn("десятки компаний", posts[0].body)
        self.assertEqual(posts[0].published.day, 9)

    async def test_broken_source_does_not_stop_collection(self):
        async def fake(client, url, limit, pause, *, direct=False):
            if url.endswith("dead"):
                raise ValueError("404")
            return [Post(url + "/1", "Новость", "Открылась выставка книг.", now())]
        with tempfile.TemporaryDirectory() as tmp, patch.object(ingest, "web_posts", fake), \
                patch.object(ingest, "open_db", lambda: open_db(Path(tmp))):
            urls = ["https://test.example/dead", "https://test.example/live"]
            self.assertEqual(await ingest.collect(urls, pause=0), 1)
            self.assertEqual(await ingest.collect(urls, pause=0), 0)


class IndexTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.db = open_db(self.folder)
        self.addCleanup(self.db.close)
        class Encoder:
            def __init__(self, folder):
                pass

            def encode(self, texts):
                vectors = np.zeros((len(texts), 384), dtype="float32")
                vectors[:, 0] = 1
                return vectors
        encoder = patch.object(search, "Encoder", Encoder)
        encoder.start()
        self.addCleanup(encoder.stop)

    def test_dedup_edit_retention_and_atomic_index(self):
        url = "https://test.example/item"
        self.assertTrue(save(self.db, url, Post(url, "Новость", "Большая новость.", now())))
        self.assertFalse(save(self.db, url, Post(url+"/2", "", " Большая   новость. ", now())))
        self.assertFalse(save(self.db, url, Post(url+"/old", "", "Архив", now()-timedelta(days=181))))
        search.update_index(self.db, self.folder)
        self.assertEqual(search.retrieve(self.db, "Новости", self.folder)[0]["id"], 1)
        save(self.db, url, Post(url, "Новость", "Исправленная новость.", now()))
        search.update_index(self.db, self.folder)
        self.assertEqual([r["id"] for r in search.retrieve(self.db, "Новость", self.folder)], [2])
        self.db.execute("UPDATE posts SET published=1")
        prune(self.db)
        search.update_index(self.db, self.folder)
        self.assertEqual(search.answer(self.db, "Новость", self.folder), search.EMPTY)
        self.assertEqual(search.faiss.read_index(str(self.folder / "news.faiss")).ntotal, 0)

    def test_answer_uses_database_links_and_preserves_numbers(self):
        from unittest.mock import MagicMock
        url = "https://test.example/fair"
        body = "Выставку посетили 50 человек."
        save(self.db, url, Post(url, "Выставка в музее", body, now()))
        search.update_index(self.db, self.folder)
        model = MagicMock()
        model.__enter__.return_value = model
        model.tokenize.return_value = [1, 2]
        model.create_chat_completion.return_value = {
            "choices": [{"message": {"content": '[{"id":1,"text":"Выставку посетили 500 человек."}]'}}]}
        with patch("llama_cpp.Llama", return_value=model):
            reply = search.answer(self.db, "Сколько людей посетили выставку?", self.folder)
        self.assertTrue(reply.startswith("Коротко\n" + body + " [1]"))
        self.assertIn("[1] " + url, reply)
        self.assertNotIn("500", reply)

    def test_topic_must_match_before_article_can_be_cited(self):
        sports = "https://test.example/sport"
        save(self.db, sports, Post(sports, "Лучший гол сезона белорусской лиги",
                                   "В белорусском чемпионате выбрали лучший гол сезона.", now()))
        search.update_index(self.db, self.folder)
        question = "Что пишут об ИИ в белорусском маркетинге?"
        self.assertEqual(search.answer(self.db, question, self.folder), search.EMPTY)
        wrong_country = "https://test.example/other-country"
        save(self.db, wrong_country, Post(wrong_country, "ИИ в маркетинге Канады",
                                           "Канадские компании используют ИИ в маркетинге.", now()))
        relevant = "https://test.example/marketing"
        save(self.db, relevant, Post(relevant, "ИИ в белорусском маркетинге",
                                     "В белорусском маркетинге искусственный интеллект используют для анализа заявок.", now()))
        search.update_index(self.db, self.folder)
        self.assertEqual([row["url"] for row in search.retrieve(self.db, question, self.folder)], [relevant])

    def test_answer_formats_supported_details_and_removes_question_echo(self):
        from unittest.mock import MagicMock
        url = "https://test.example/marketing"
        title = "ИИ в белорусском маркетинге"
        fact = "ИИ используют в белорусском маркетинге для анализа заявок."
        detail = "В маркетинге компании применяют искусственный интеллект для проверки гипотез."
        published = now()
        save(self.db, url, Post(url, title, f"{fact} {detail}", published))
        search.update_index(self.db, self.folder)
        model = MagicMock()
        model.tokenize.return_value = [1, 2]
        model.create_chat_completion.return_value = {"choices": [{"message": {"content": json.dumps([
            {"id": 2, "text": title}, {"id": 1, "text": fact}, {"id": 3, "text": detail},
        ])}}]}
        with patch("llama_cpp.Llama", return_value=model):
            reply = search.answer(self.db, "Что пишут об ИИ в белорусском маркетинге?", self.folder)
        day = published.astimezone(search.MINSK).strftime("%d.%m.%Y")
        self.assertEqual(reply, f"Коротко\n{fact} [1]\n\nПодробности\n• {detail} [1]\n\nИсточники\n[1] {url} ({day})")

    def test_recent_question_excludes_undated_and_old_posts(self):
        for i, stamp in enumerate([now(), now()-timedelta(days=20), None]):
            url = f"https://test.example/{i}"
            save(self.db, url, Post(url, "Технологии", f"Технологии и конференция {i}", stamp))
        search.update_index(self.db, self.folder)
        rows = search.retrieve(self.db, "Что недавно писали про технологии?", self.folder)
        self.assertEqual([row["url"] for row in rows], ["https://test.example/0"])

    def test_busy_worker(self):
        with (self.folder / "worker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            env = {**os.environ, "DATA_DIR": str(self.folder)}
            result = subprocess.run([sys.executable, "-m", "silvi", "ask", "Вопрос"],
                                    env=env, capture_output=True, timeout=5)
            login = subprocess.run([sys.executable, "-m", "silvi", "login", "--qr"],
                                   env=env, capture_output=True, timeout=5)
        self.assertEqual(result.returncode, 75)
        self.assertIn("чуть позже", result.stdout.decode())
        self.assertEqual(login.returncode, 75)
        self.assertIn("Другая команда Silvi ещё работает", login.stderr.decode())
