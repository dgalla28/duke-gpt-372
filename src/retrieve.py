"""Hybrid retrieval: dense + BM25 via reciprocal rank fusion, then cross-encoder rerank."""

from dataclasses import dataclass

from src.embed import get as get_embedder
from src.index import Index, load as load_index


@dataclass
class Hit:
    chunk_id: str
    text: str
    source_url: str
    source_title: str
    score: float

    def short(self, n: int = 200) -> str:
        t = self.text.replace("\n", " ")
        return t[:n] + ("…" if len(t) > n else "")


def rrf_fuse(dense: list[tuple[int, float]], sparse: list[tuple[int, float]],
             k_const: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for rank, (idx, _) in enumerate(dense):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k_const + rank)
    for rank, (idx, _) in enumerate(sparse):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k_const + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


class Retriever:
    def __init__(self, index_tag: str = "paragraph_bge", use_reranker: bool = True):
        self.index: Index = load_index(index_tag)
        # the embedder used for queries must match the one indexed under
        embedder_choice = "openai" if "openai" in index_tag else "bge"
        self.query_embedder = get_embedder(embedder_choice)
        self.reranker = None
        if use_reranker:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def search(self, query: str, k: int = 5, candidate_k: int = 20,
               mode: str = "hybrid") -> list[Hit]:
        if mode == "dense":
            qv = self.query_embedder.embed([query])
            raw = self.index.search_dense(qv[0], k=candidate_k)
        elif mode == "bm25":
            raw = self.index.search_bm25(query, k=candidate_k)
        elif mode == "hybrid":
            qv = self.query_embedder.embed([query])
            dense = self.index.search_dense(qv[0], k=candidate_k)
            sparse = self.index.search_bm25(query, k=candidate_k)
            raw = rrf_fuse(dense, sparse)[:candidate_k]
        else:
            raise ValueError(mode)

        hits = []
        for i, score in raw:
            c = self.index.chunks[i]
            hits.append(Hit(
                chunk_id=c["chunk_id"],
                text=c["text"],
                source_url=c["source_url"],
                source_title=c["source_title"],
                score=score,
            ))

        if self.reranker is not None and hits:
            pairs = [(query, h.text) for h in hits]
            rerank_scores = self.reranker.predict(pairs)
            for h, s in zip(hits, rerank_scores):
                h.score = float(s)
            hits.sort(key=lambda h: -h.score)

        return hits[:k]


def main():
    import sys
    r = Retriever()
    queries = sys.argv[1:] or [
        "When is the first day of classes?",
        "What dining halls are on West Campus?",
        "How do I reach the OIT help desk?",
        "What are the graduation requirements for Trinity undergrads?",
    ]
    for q in queries:
        print(f"\n=== {q}")
        for i, h in enumerate(r.search(q, k=3)):
            print(f"  [{i+1}] {h.score:.3f}  {h.source_title}")
            print(f"       {h.short(140)}")
            print(f"       {h.source_url}")


if __name__ == "__main__":
    main()
