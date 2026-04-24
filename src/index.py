"""FAISS + BM25 index build/load for a (chunker, embedder) pair."""

import json
import pickle
import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from tqdm import tqdm

from src.chunk import load_chunks
from src.embed import Embedder, get as get_embedder


MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class Index:
    def __init__(self, chunks: list[dict], faiss_index, bm25: BM25Okapi, embedder_name: str):
        self.chunks = chunks
        self.faiss = faiss_index
        self.bm25 = bm25
        self.embedder_name = embedder_name

    @property
    def texts(self) -> list[str]:
        return [c["text"] for c in self.chunks]

    def search_dense(self, query_vec: np.ndarray, k: int = 10) -> list[tuple[int, float]]:
        q = query_vec.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(q)
        scores, idx = self.faiss.search(q, k)
        return [(int(i), float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]

    def search_bm25(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        toks = tokenize(query)
        scores = self.bm25.get_scores(toks)
        top = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in top]


def build(chunker: str = "paragraph", embedder: str = "bge") -> Index:
    chunks = load_chunks(chunker)
    print(f"building index: chunker={chunker} embedder={embedder} "
          f"({len(chunks)} chunks)")

    emb = get_embedder(embedder)
    vecs = emb.embed([c["text"] for c in chunks])
    idx = faiss.IndexFlatIP(vecs.shape[1])
    idx.add(vecs)

    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    return Index(chunks, idx, bm25, emb.name)


def save(index: Index, tag: str) -> Path:
    d = MODELS_DIR / f"index_{tag}"
    d.mkdir(exist_ok=True)
    faiss.write_index(index.faiss, str(d / "faiss.bin"))
    with (d / "bm25.pkl").open("wb") as f:
        pickle.dump(index.bm25, f)
    (d / "chunks.jsonl").write_text(
        "\n".join(json.dumps(c) for c in index.chunks)
    )
    (d / "meta.json").write_text(json.dumps({"embedder": index.embedder_name}, indent=2))
    return d


def load(tag: str) -> Index:
    d = MODELS_DIR / f"index_{tag}"
    faiss_index = faiss.read_index(str(d / "faiss.bin"))
    with (d / "bm25.pkl").open("rb") as f:
        bm25 = pickle.load(f)
    chunks = [json.loads(ln) for ln in (d / "chunks.jsonl").read_text().splitlines()]
    meta = json.loads((d / "meta.json").read_text())
    return Index(chunks, faiss_index, bm25, meta["embedder"])


def main():
    for chunker in ("paragraph", "fixed"):
        for embedder in ("bge", "openai"):
            tag = f"{chunker}_{embedder}"
            idx = build(chunker=chunker, embedder=embedder)
            save(idx, tag)
            print(f"  saved -> models/index_{tag}")


if __name__ == "__main__":
    main()
