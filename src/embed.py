"""Embedding backends: local BGE and OpenAI."""

import os
import time
from abc import ABC, abstractmethod

import numpy as np
from dotenv import load_dotenv

load_dotenv()


class Embedder(ABC):
    name: str
    dim: int

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray: ...


class BGEEmbedder(Embedder):
    name = "bge-small-en-v1.5"
    dim = 384

    def __init__(self, device: str | None = None):
        from sentence_transformers import SentenceTransformer
        import torch

        if device is None:
            if torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        self.device = device
        self.model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device)

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 100,
            convert_to_numpy=True,
        )
        return vecs.astype(np.float32)


class OpenAIEmbedder(Embedder):
    name = "text-embedding-3-small"
    dim = 1536

    def __init__(self):
        from openai import OpenAI
        key = os.environ["OPENAI_API_KEY"]
        base = os.environ.get("OPENAI_BASE_URL")
        self.client = OpenAI(api_key=key, base_url=base) if base else OpenAI(api_key=key)

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for i in range(0, len(texts), 64):
            batch = texts[i:i + 64]
            for attempt in range(3):
                try:
                    resp = self.client.embeddings.create(
                        model="text-embedding-3-small",
                        input=batch,
                    )
                    break
                except Exception as e:
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
            vecs.extend([d.embedding for d in resp.data])
        arr = np.array(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return arr / norms


def get(name: str) -> Embedder:
    if name == "bge":
        return BGEEmbedder()
    if name == "openai":
        return OpenAIEmbedder()
    raise ValueError(f"unknown embedder: {name}")
