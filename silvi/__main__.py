import argparse
import asyncio
import fcntl
import logging
import os
import sys
from contextlib import closing
from logging.handlers import RotatingFileHandler
from pathlib import Path
from urllib.parse import urlsplit

from .sources import catalog
from .store import DATA, open_db, prune


def source_list():
    sources = catalog(Path(os.getenv("DOCS_DIR", "docs")), os.getenv("EXTRA_NEWS", "1") == "1")
    if os.getenv("TG_CHANNELS", "1") == "0":
        return [url for url in sources if not url.startswith("https://t.me/")]
    return sources


def main():
    parser = argparse.ArgumentParser(prog="python -m silvi")
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("sources", "models", "reindex", "bot"):
        commands.add_parser(name)
    login_command = commands.add_parser("login")
    login_command.add_argument("--qr", action="store_true", help="Войти через QR-код в Telegram")
    ingest = commands.add_parser("ingest")
    selection = ingest.add_mutually_exclusive_group()
    selection.add_argument("--source", action="append", help="Точный URL из команды sources")
    selection.add_argument("--article", action="append", help="Полная ссылка на статью сайта из каталога")
    ingest.add_argument("--limit", type=int, default=10, choices=range(1, 101), metavar="1..100")
    ask = commands.add_parser("ask")
    ask.add_argument("question", nargs="?", help="По умолчанию читает вопрос из stdin")
    args = parser.parse_args()
    os.umask(0o077)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    for name in ("faiss", "httpx"):
        logging.getLogger(name).setLevel(logging.WARNING)
    if args.action == "sources":
        print("\n".join(source_list()))
        return 0
    DATA.mkdir(parents=True, exist_ok=True)
    if args.action == "bot":
        from .bot import serve
        asyncio.run(serve())
        return 0
    with (DATA / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if args.action == "ask":
                print("Сейчас идёт обновление базы или обработка другого вопроса. Попробуйте чуть позже.")
                return 75
            if args.action == "login":
                logging.error("Другая команда Silvi ещё работает. Дождитесь её завершения и повторите вход.")
                return 75
            logging.info("Команда %s ждёт завершения другой команды Silvi", args.action)
            fcntl.flock(lock, fcntl.LOCK_EX)
        if args.action == "models":
            from .models import download
            download(DATA / "models")
        elif args.action == "login":
            from .ingest import login
            asyncio.run(login(qr=args.qr))
        elif args.action in ("reindex", "ingest"):
            if args.action == "ingest":
                from .ingest import collect
                urls = source_list()
                if args.source:
                    if set(args.source) - set(urls):
                        parser.error("--source должен быть из каталога sources")
                    urls = list(dict.fromkeys(args.source))
                if args.article:
                    from .web import candidate
                    allowed_domains = {urlsplit(url).hostname.removeprefix("www.") for url in urls
                                       if not url.startswith("https://t.me/")}
                    if any(not url.startswith(("https://", "http://")) or not any(
                        candidate(url, url, domain) for domain in allowed_domains
                    ) for url in args.article):
                        parser.error("--article должен вести на веб-сайт из каталога sources")
                    urls = list(dict.fromkeys(args.article))
                handler = RotatingFileHandler(DATA / "ingest.log", maxBytes=5_000_000,
                                              backupCount=2, encoding="utf-8")
                handler.setFormatter(logging.getLogger().handlers[0].formatter)
                logging.getLogger().addHandler(handler)
                asyncio.run(collect(urls, args.limit, direct=bool(args.article)))
            from .search import update_index
            with closing(open_db()) as db:
                prune(db)
                update_index(db, rebuild=args.action == "reindex")
        elif args.action == "ask":
            question = (args.question if args.question is not None else sys.stdin.read(1501)).strip()
            if not 1 <= len(question) <= 1500:
                parser.error("Длина вопроса должна быть от 1 до 1500 символов")
            from .search import answer
            with closing(open_db()) as db:
                print(answer(db, question))
    return 0


if __name__ == "__main__":
    sys.exit(main())
