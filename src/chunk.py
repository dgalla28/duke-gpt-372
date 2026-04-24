"""Chunking strategies for the Duke KB.

Two variants so we can compare them:
  - fixed: slide a window of ~800 chars with 150-char overlap
  - paragraph: split on blank lines, pack paragraphs up to a target size
"""

import hashlib
import json
from pathlib import Path
from typing import Iterable


RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def _chunk_id(url: str, pos: int) -> str:
    return hashlib.md5(f"{url}#{pos}".encode()).hexdigest()[:12]


def chunk_fixed(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    if len(text) <= size:
        return [text]
    step = max(1, size - overlap)
    out = []
    for start in range(0, len(text), step):
        chunk = text[start:start + size]
        if len(chunk.strip()) < 100 and out:
            break
        out.append(chunk)
    return out


def chunk_paragraph(text: str, target: int = 800, min_size: int = 200) -> list[str]:
    paras = [p.strip() for p in text.split("\n\n")]
    paras = [p for p in paras if p]

    chunks: list[str] = []
    buf = ""
    for p in paras:
        if len(p) > target * 1.5:
            # really long paragraph - slice it
            if buf:
                chunks.append(buf.strip())
                buf = ""
            for sub in chunk_fixed(p, size=target, overlap=100):
                chunks.append(sub.strip())
            continue
        if len(buf) + len(p) + 2 <= target:
            buf = f"{buf}\n\n{p}" if buf else p
        else:
            if buf:
                chunks.append(buf.strip())
            buf = p
    if buf:
        chunks.append(buf.strip())

    # merge stragglers
    merged: list[str] = []
    for c in chunks:
        if merged and len(c) < min_size:
            merged[-1] = merged[-1] + "\n\n" + c
        else:
            merged.append(c)
    return merged


def load_docs() -> list[dict]:
    docs = []
    for f in sorted(RAW_DIR.glob("*.json")):
        try:
            d = json.loads(f.read_text())
            if d.get("text"):
                docs.append(d)
        except Exception:
            continue
    return docs


def build_chunks(strategy: str = "paragraph") -> list[dict]:
    if strategy == "fixed":
        chunker = chunk_fixed
    elif strategy == "paragraph":
        chunker = chunk_paragraph
    else:
        raise ValueError(f"unknown strategy: {strategy}")

    docs = load_docs()
    out = []
    for d in docs:
        pieces = chunker(d["text"])
        for i, text in enumerate(pieces):
            out.append({
                "chunk_id": _chunk_id(d["url"], i),
                "source_url": d["url"],
                "source_title": d["title"],
                "text": text,
                "position": i,
            })
    return out


def save_chunks(chunks: list[dict], strategy: str) -> Path:
    path = PROCESSED_DIR / f"chunks_{strategy}.jsonl"
    with path.open("w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    return path


def load_chunks(strategy: str) -> list[dict]:
    path = PROCESSED_DIR / f"chunks_{strategy}.jsonl"
    return [json.loads(ln) for ln in path.read_text().splitlines()]


def main():
    for strategy in ("fixed", "paragraph"):
        chunks = build_chunks(strategy)
        path = save_chunks(chunks, strategy)
        sizes = [len(c["text"]) for c in chunks]
        avg = sum(sizes) // max(1, len(sizes))
        print(f"{strategy:>10}: {len(chunks):>4} chunks, "
              f"avg {avg:>4} chars, min {min(sizes)}, max {max(sizes)} -> {path}")


if __name__ == "__main__":
    main()
