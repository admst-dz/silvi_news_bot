import hashlib
import os
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

DATA = Path(os.getenv("DATA_DIR", "data"))
MAX_POSTS = 50_000
RETENTION = timedelta(days=180)


def now():
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class Post:
    url: str
    title: str
    body: str
    published: datetime | None


def open_db(folder=DATA):
    folder.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(folder / "news.sqlite3", timeout=5)
    db.row_factory = sqlite3.Row
    db.executescript("""
        PRAGMA max_page_count=524288;
        CREATE TABLE IF NOT EXISTS posts(
            id INTEGER PRIMARY KEY AUTOINCREMENT, url TEXT UNIQUE NOT NULL,
            source TEXT NOT NULL, title TEXT NOT NULL, body TEXT NOT NULL,
            digest TEXT UNIQUE NOT NULL, published INTEGER, seen INTEGER NOT NULL
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS post_words USING fts5(
            title, body, content='posts', content_rowid='id', tokenize='unicode61'
        );
        CREATE TRIGGER IF NOT EXISTS words_added AFTER INSERT ON posts BEGIN
            INSERT INTO post_words(rowid,title,body) VALUES(new.id,new.title,new.body);
        END;
        CREATE TRIGGER IF NOT EXISTS words_removed AFTER DELETE ON posts BEGIN
            INSERT INTO post_words(post_words,rowid,title,body) VALUES('delete',old.id,old.title,old.body);
        END;
        CREATE INDEX IF NOT EXISTS age ON posts(COALESCE(published, seen));
        CREATE TABLE IF NOT EXISTS cursors(source TEXT PRIMARY KEY, last_id INTEGER NOT NULL);
    """)
    return db


def cutoff():
    return int((now() - RETENTION).timestamp())


def recent_titles(folder=DATA):
    path = (folder / "news.sqlite3").resolve()
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
        return [row[0] for row in db.execute("""
            SELECT title FROM posts WHERE COALESCE(published,seen) >= ? AND title != ''
            GROUP BY title ORDER BY MAX(published) DESC, MAX(seen) DESC, MAX(id) DESC LIMIT 3
        """, (cutoff(),))]


def save(db, source, post):
    title = " ".join(post.title.split())[:240]
    body = re.sub(r"\s+", " ", post.body).strip()[:8000]
    published = int(post.published.timestamp()) if post.published else None
    if not body or (published is not None and published < cutoff()) or len(post.url) > 1000:
        return False
    digest = hashlib.sha256(body.casefold().encode()).hexdigest()
    if db.execute("SELECT 1 FROM posts WHERE digest=?", (digest,)).fetchone():
        return False
    # A new ID for edited text invalidates the old vector without touching the index here.
    db.execute("DELETE FROM posts WHERE url=?", (post.url,))
    db.execute("INSERT INTO posts(url,source,title,body,digest,published,seen) VALUES(?,?,?,?,?,?,?)",
               (post.url, source, title, body, digest, published, int(now().timestamp())))
    return True


def prune(db):
    db.execute("DELETE FROM posts WHERE COALESCE(published,seen) < ?", (cutoff(),))
    db.execute("""DELETE FROM posts WHERE id IN (
        SELECT id FROM posts ORDER BY COALESCE(published,seen) DESC, id DESC LIMIT -1 OFFSET ?
    )""", (MAX_POSTS,))
    db.commit()
