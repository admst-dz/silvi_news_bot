"""Read text and external hyperlinks in the supplied Office documents."""
import re
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from xml.etree import ElementTree
from zipfile import ZipFile

SOCIAL = frozenset("vk.com vk.ru vkontakte.ru fb.com facebook.com fb.watch linkedin.com lnkd.in instagram.com threads.net threads.com youtube.com youtu.be ok.ru tiktok.com x.com twitter.com".split())
EXTRA = ("https://www.onliner.by", "https://sputnik.by", "https://belta.by",
         "https://news.by", "https://www.sb.by", "https://www.bbc.com/russian", "https://tochka.by")
FEEDS = {
    "onliner.by": "https://www.onliner.by/feed",
    "bbc.com/russian": "https://feeds.bbci.co.uk/russian/rss.xml",
    "sputnik.by": "https://sputnik.by/export/rss2/archive/index.xml",
    "belta.by": "https://belta.by/rss/",
    "news.by": "https://news.by/feed/rss-yandex.xml",
}
URL = re.compile(r"""https?://[^\s<>"'«»]+""", re.I)


def canonical(raw):
    parts = urlsplit(raw.rstrip(".,;)"))
    host = (parts.hostname or "").lower()
    if (parts.scheme not in ("http", "https") or "." not in host or parts.username
            or parts.password or parts.port not in (None, 80, 443)):
        return None
    if any(host == domain or host.endswith("." + domain) for domain in SOCIAL):
        return None
    if host in ("telegram.me", "t.me", "www.t.me"):
        match = re.fullmatch(r"/(?:s/)?([A-Za-z][A-Za-z0-9_]{2,31})(?:/\d+)?/?", parts.path)
        return "https://t.me/" + match[1].lower() if match else None
    return urlunsplit((parts.scheme, host, parts.path.rstrip("/"), parts.query, ""))


def key(url):
    parts = urlsplit(url)
    return parts.netloc.removeprefix("www.") + parts.path + ("?" + parts.query if parts.query else "")


def document_urls(path):
    with ZipFile(path) as archive:
        for name in archive.namelist():
            if name.endswith(".rels"):
                root = ElementTree.fromstring(archive.read(name))
                for rel in root:
                    if rel.get("Type", "").endswith("/hyperlink"):
                        yield rel.get("Target", "")
            elif (name in ("word/document.xml", "xl/sharedStrings.xml")
                  or re.fullmatch(r"xl/worksheets/sheet\d+\.xml", name)):
                root = ElementTree.fromstring(archive.read(name))
                for text in root.itertext():
                    yield from URL.findall(text)


def catalog(folder: Path, extra=True):
    sources = {}
    documents = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".docx", ".xlsx")
                       and not p.name.startswith("~$"))
    if not documents:
        raise ValueError(f"В {folder} нет документов с источниками")
    for raw in (url for path in documents for url in document_urls(path)):
        url = canonical(raw)
        if url:
            sources.setdefault(key(url), url)
    for url in EXTRA if extra else ():
        sources.setdefault(key(url), url)
    return sorted(sources.values())
