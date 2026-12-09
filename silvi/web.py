import asyncio
import calendar
import json
import logging
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urldefrag, urljoin, urlsplit

import feedparser
import httpx
from bs4 import BeautifulSoup

from .sources import FEEDS, canonical, key
from .store import Post

log = logging.getLogger(__name__)
MAX_BYTES = 2_500_000
MEDIA = re.compile(r"\.(?:jpe?g|png|gif|webp|svg|mp[34]|m4[av]|wav|avi|mov|m3u8|pdf|zip|webm)(?:$|[?#])", re.I)
DOMAIN_GROUPS = (("bbc.com", "bbc.co.uk"), ("dev.by", "devby.io"))


def date(value):
    if value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            try:
                parsed = parsedate_to_datetime(value)
            except (ValueError, TypeError, OverflowError):
                return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    return None


def candidate(base, href, domain):
    if not href or href.startswith("#") or MEDIA.search(href):
        return None
    url = urldefrag(urljoin(base, href)).url
    try:
        allowed = canonical(url)
    except ValueError:
        return None
    if allowed:
        host = urlsplit(allowed).hostname
        domains = next((group for group in DOMAIN_GROUPS if domain in group), (domain,))
        if any(host == d or host.endswith("." + d) for d in domains):
            return url
    return None


async def fetch(client, url, domain):
    for _ in range(6):
        async with client.stream("GET", url) as response:
            if response.is_redirect:
                redirect = candidate(url, response.headers.get("location"), domain)
                if not redirect:
                    raise ValueError("Переход за пределы источника")
                url = redirect
                continue
            response.raise_for_status()
            mime = response.headers.get("content-type", "").split(";")[0].lower()
            if not (mime in ("text/html", "text/plain", "text/xml", "application/xml")
                    or mime.endswith("+xml")):
                raise ValueError(f"Пропущен тип содержимого {mime}")
            body = bytearray()
            async for chunk in response.aiter_bytes(65536):
                body.extend(chunk)
                if len(body) > MAX_BYTES:
                    raise ValueError("Превышен размер страницы")
            return url, bytes(body)
    raise ValueError("Слишком много перенаправлений")


def structured_article(soup):
    for script in soup.select('script[type="application/ld+json"]'):
        try:
            node = json.loads(script.get_text())
        except (ValueError, RecursionError):
            continue
        pending = [node]
        while pending:
            item = pending.pop()
            if isinstance(item, list):
                pending.extend(item)
            elif isinstance(item, dict):
                types = item.get("@type", "")
                if any(t in str(types) for t in ("Article", "BlogPosting", "LiveBlogPosting")):
                    return item
                pending.extend(item.values())
    return {}


def article(soup, url):
    h1 = soup.find("h1")
    if not h1:
        return None
    meta = structured_article(soup)
    published = soup.select_one('meta[property="article:published_time"],meta[itemprop="datePublished"]')
    marked = bool(meta or published or soup.select_one('meta[property="og:type"][content="article"]'))
    container = soup.select_one(".article__body") or soup.select_one(
        '[itemprop="articleBody"],.news-text,.news-entry__text,.article__text')
    if not container:
        articles = soup.find_all("article", limit=2)
        if len(articles) == 1:
            container = articles[0]
        elif marked:
            container = soup.find("main") or soup.body
    body = meta.get("articleBody")
    if not isinstance(body, str) or len(body) < 70:
        paragraphs = container.select("p") if container else []
        if container and not paragraphs:
            paragraphs = container.select(".article__text")
        body = " ".join(p.get_text(" ", strip=True) for p in paragraphs if len(p.get_text(strip=True)) > 25)
    if len(body) < 70:
        return None
    stamp = meta.get("datePublished")
    if not stamp:
        tag = published or (container and container.select_one("time[datetime]")) or soup.select_one("time[datetime]")
        stamp = (tag.get("content") or tag.get("datetime")) if tag else None
    return Post(url, h1.get_text(" ", strip=True), body, date(stamp) if isinstance(stamp, str) else None)


def entries(xml, base, domain, limit):
    feed = feedparser.parse(xml)
    posts = []
    for item in feed.entries:
        if len(posts) == limit:
            break
        url = candidate(base, item.get("link"), domain)
        if not url:
            continue
        content = (item.get("content") or [{}])[0].get("value") or item.get("yandex_full-text") or item.get("summary") or ""
        body = BeautifulSoup(content, "html.parser").get_text(" ", strip=True)
        title = BeautifulSoup(item.get("title", ""), "html.parser").get_text(" ", strip=True)
        stamp = item.get("published_parsed") or item.get("updated_parsed")
        published = datetime.fromtimestamp(calendar.timegm(stamp), timezone.utc) if stamp else None
        posts.append(Post(url, title, body, published))
    return posts


def article_links(soup, base, domain):
    scores = {}
    for link in soup.select("a[href]"):
        href = candidate(base, link["href"], domain)
        label = link.get_text(" ", strip=True)
        if not href or href == base or len(label) < 12:
            continue
        path = urlsplit(href).path.strip("/")
        if not path:
            continue
        weight = min(len(label), 100) / 100
        if link.find_parent(["article", "h2", "h3"]) or link.find(["h2", "h3"]):
            weight += 3
        if re.search(r"(?:article|news|novosti|\d{4}/\d{2})/", path):
            weight += 2
        if path.endswith(".html") or path.count("/") >= 2:
            weight += 1
        if path.startswith(("en/", "eng/")):
            weight -= 2
        scores[href] = max(weight, scores.get(href, -10))
    yield from sorted(scores, key=scores.get, reverse=True)


async def web_posts(client, source, limit, pause, *, direct=False):
    domain = urlsplit(source).hostname.removeprefix("www.")
    if direct:
        final, raw = await fetch(client, source, domain)
        post = article(BeautifulSoup(raw, "html.parser"), final)
        if post is None:
            raise ValueError("Не удалось извлечь текст статьи")
        return [post]
    preferred = FEEDS.get(key(source))
    if preferred:
        try:
            base, raw = await fetch(client, preferred, urlsplit(preferred).hostname.removeprefix("www."))
            posts = entries(raw, base, domain, limit)
            if posts:
                return await fill_feed(client, posts, domain, pause)
        except (ValueError, httpx.HTTPError) as exc:
            log.warning("RSS %s: %s", preferred, exc)
    base, raw = await fetch(client, source, domain)
    if re.search(rb"<(?:rss|feed|rdf:RDF)\b", raw[:1500], re.I):
        return await fill_feed(client, entries(raw, base, domain, limit), domain, pause)
    soup = BeautifulSoup(raw, "html.parser")
    single = article(soup, base) if urlsplit(base).path.strip("/") else None
    if single:
        return [single]
    for alternate in soup.select('link[type*="rss"],link[type*="atom"]')[:2]:
        href = candidate(base, alternate.get("href"), domain)
        if href:
            try:
                feed_url, xml = await fetch(client, href, domain)
                posts = entries(xml, feed_url, domain, limit)
                if posts:
                    return await fill_feed(client, posts, domain, pause)
            except (ValueError, httpx.HTTPError) as exc:
                log.warning("RSS %s: %s", href, exc)
    posts = []
    for i, href in enumerate(article_links(soup, base, domain)):
        if len(posts) >= limit or i >= limit * 2:
            break
        await asyncio.sleep(pause)
        try:
            final, raw = await fetch(client, href, domain)
            post = article(BeautifulSoup(raw, "html.parser"), final)
            if post:
                posts.append(post)
        except (ValueError, httpx.HTTPError) as exc:
            log.warning("Статья %s: %s", href, exc)
    if not posts:
        raise ValueError("На HTML-странице не найдены доступные новости")
    return posts


async def fill_feed(client, posts, domain, pause):
    result = []
    for post in posts:
        if len(post.body) < 400:
            await asyncio.sleep(pause)
            try:
                final, raw = await fetch(client, post.url, domain)
                full = article(BeautifulSoup(raw, "html.parser"), final)
                if full:
                    post = Post(full.url, full.title, full.body, post.published or full.published)
            except (ValueError, httpx.HTTPError) as exc:
                log.warning("Статья %s: %s", post.url, exc)
        if post.body or post.title:
            result.append(post if post.body else Post(post.url, post.title, post.title, post.published))
    return result
