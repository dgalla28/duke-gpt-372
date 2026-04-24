"""Scrape a curated set of public Duke pages into data/raw/ as JSON."""

import hashlib
import json
import time
from pathlib import Path

import requests
import trafilatura
from tqdm import tqdm


SOURCES = [
    # Top level + campus life
    "https://duke.edu/about",
    "https://duke.edu/academics",
    "https://students.duke.edu/",
    "https://students.duke.edu/get-involved/",
    "https://studentaffairs.duke.edu/",
    "https://studentaffairs.duke.edu/dean-students",
    "https://studentaffairs.duke.edu/dining",
    "https://studentaffairs.duke.edu/duke-life",
    "https://studentaffairs.duke.edu/housing",
    "https://studentaffairs.duke.edu/dukereach",
    "https://studentaffairs.duke.edu/wellness",
    # Registrar + academic policy
    "https://registrar.duke.edu/",
    "https://registrar.duke.edu/registration",
    "https://academiccouncil.duke.edu/",
    # Undergraduate: Trinity + Pratt
    "https://trinity.duke.edu/",
    "https://trinity.duke.edu/undergraduate",
    "https://trinity.duke.edu/undergraduate/academic-policies",
    "https://pratt.duke.edu/undergrad",
    # Graduate / professional
    "https://gradschool.duke.edu/",
    "https://law.duke.edu/",
    "https://fuqua.duke.edu/programs",
    "https://divinity.duke.edu/programs",
    "https://medschool.duke.edu/education",
    "https://nicholas.duke.edu/",
    # Departments (sample)
    "https://cs.duke.edu/undergraduate",
    "https://cs.duke.edu/graduate",
    # Services
    "https://library.duke.edu/using",
    "https://library.duke.edu/research",
    "https://library.duke.edu/about/hours",
    "https://oit.duke.edu/help",
    "https://dukecard.duke.edu/",
    "https://careerhub.students.duke.edu/resources",
    "https://financialaid.duke.edu/",
    # Student success + support
    "https://sites.duke.edu/studentsuccess/",
]

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
HEADERS = {"User-Agent": UA}

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)


def fetch(url):
    r = requests.get(url, headers=HEADERS, timeout=20, allow_redirects=True)
    r.raise_for_status()
    return r.text


def scrape_one(url):
    html = fetch(url)
    meta = trafilatura.extract_metadata(html)
    title = (meta.title if meta and meta.title else url).strip()
    body = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=True,
        favor_recall=True,
        no_fallback=False,
    ) or ""
    return {
        "url": url,
        "title": title,
        "text": body.strip(),
        "n_chars": len(body.strip()),
    }


def main():
    results = []
    failed = []
    for url in tqdm(SOURCES, desc="scraping"):
        try:
            doc = scrape_one(url)
            if doc["n_chars"] < 300:
                failed.append((url, f"too short: {doc['n_chars']} chars"))
                continue
            results.append(doc)
            slug = hashlib.md5(url.encode()).hexdigest()[:10]
            (RAW_DIR / f"{slug}.json").write_text(json.dumps(doc, indent=2))
        except Exception as e:
            failed.append((url, f"{type(e).__name__}: {e}"))
        time.sleep(0.8)

    print(f"\nscraped {len(results)} pages, {len(failed)} failed")
    if failed:
        print("failures:")
        for url, err in failed:
            print(f"  {url}: {err}")

    total_chars = sum(d["n_chars"] for d in results)
    avg = total_chars // max(1, len(results))
    print(f"total content: {total_chars:,} chars (~{total_chars // 4:,} tokens), avg {avg:,} chars/page")


if __name__ == "__main__":
    main()
