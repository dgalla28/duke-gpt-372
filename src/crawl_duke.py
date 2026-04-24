"""One-level-deep crawl from the seed pages in scrape_duke.SOURCES.

Follows internal duke.edu links, skipping obvious junk (anchors, mailto,
files, login pages). Caps total pages.
"""

import hashlib
import json
import re
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse, urldefrag

import requests
import trafilatura
from bs4 import BeautifulSoup
from tqdm import tqdm

from src.scrape_duke import SOURCES, HEADERS, RAW_DIR, scrape_one


MAX_PAGES = 150
MAX_LINKS_PER_SEED = 12

SKIP_EXT = re.compile(r"\.(pdf|jpg|jpeg|png|gif|svg|mp4|mov|zip|docx?|xlsx?|pptx?|csv|ics)(\?|$)", re.I)
SKIP_PATH = re.compile(
    r"(login|signin|signup|logout|account|search\?|cas/|auth/|\.well-known|"
    r"feed|rss|sitemap|calendar\.ics|assets/|wp-json|cdn-cgi)",
    re.I,
)
SKIP_HOST = re.compile(
    r"(dukehub|oauth|shibboleth|cas\.|accounts\.|id\.|mail\.|calendar\.|"
    r"zoom\.|box\.|sharepoint\.|linkedin\.|twitter\.|facebook\.|instagram\.)",
    re.I,
)


def is_duke(url: str) -> bool:
    host = urlparse(url).netloc.lower()
    return host.endswith("duke.edu") and not SKIP_HOST.search(host)


def canonicalize(url: str) -> str:
    url, _ = urldefrag(url)
    # strip trailing slash for dedup, except for bare host
    p = urlparse(url)
    if p.path and p.path != "/" and url.endswith("/"):
        url = url[:-1]
    return url


def extract_links(url: str, html: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    links = set()
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        full = urljoin(url, href)
        full = canonicalize(full)
        if not full.startswith("http"):
            continue
        if not is_duke(full):
            continue
        if SKIP_EXT.search(full) or SKIP_PATH.search(full):
            continue
        links.add(full)
    return sorted(links)


def main():
    # already scraped this run
    seen = set()
    for f in RAW_DIR.glob("*.json"):
        try:
            seen.add(json.loads(f.read_text())["url"])
        except Exception:
            pass

    # expand: fetch seeds, grab their links, crawl those
    frontier: list[str] = []
    for seed in SOURCES:
        if seed in seen:
            try:
                html = requests.get(seed, headers=HEADERS, timeout=15).text
            except Exception:
                continue
        else:
            try:
                html = requests.get(seed, headers=HEADERS, timeout=15).text
            except Exception:
                continue
            time.sleep(0.3)

        links = extract_links(seed, html)
        # a bit of diversity: prefer links that aren't from the same host as many others
        frontier.extend(links[:MAX_LINKS_PER_SEED])

    # dedupe while preserving order, skip already scraped
    unique = []
    stash = set(seen)
    for u in frontier:
        if u in stash:
            continue
        stash.add(u)
        unique.append(u)

    print(f"queued {len(unique)} new URLs from {len(SOURCES)} seeds; "
          f"already scraped: {len(seen)}")

    added = 0
    failed = 0
    for url in tqdm(unique[:MAX_PAGES], desc="crawling"):
        try:
            doc = scrape_one(url)
            if doc["n_chars"] < 300:
                failed += 1
                continue
            slug = hashlib.md5(url.encode()).hexdigest()[:10]
            (RAW_DIR / f"{slug}.json").write_text(json.dumps(doc, indent=2))
            added += 1
        except Exception:
            failed += 1
        time.sleep(0.6)

    total = list(RAW_DIR.glob("*.json"))
    total_chars = sum(json.loads(f.read_text()).get("n_chars", 0) for f in total)
    print(f"\nadded {added} pages, {failed} failed")
    print(f"total corpus: {len(total)} pages, {total_chars:,} chars (~{total_chars // 4:,} tokens)")


if __name__ == "__main__":
    main()
