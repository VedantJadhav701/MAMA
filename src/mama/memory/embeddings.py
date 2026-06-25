"""
Production SentenceTransformer Embedding Wrapper

Provides deterministic, cached embeddings using ``all-MiniLM-L6-v2``
(384-dimensional).  Designed for CPU-only inference to preserve GPU
VRAM for LLM workloads.

Features:
    - Deterministic execution via fixed random seeds (torch, numpy, random).
    - Transparent disk cache keyed by SHA-256 content hash (pickle format).
    - Batch embedding support for efficient bulk encoding.

Phase 2 component — replaces the ``MockEmbeddingModel`` used in Phase 1
benchmarks with real SentenceTransformer vectors.
"""
from __future__ import annotations

import hashlib
import logging
import os
import pickle
import random
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class SentenceTransformerEmbedder:
    """
    Cached, deterministic SentenceTransformer embedding wrapper.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier (default ``all-MiniLM-L6-v2``).
    device : str
        PyTorch device string (default ``cpu``).
    cache_dir : Path | None
        Directory for the on-disk embedding cache.  When ``None``,
        caching is disabled and every call hits the model.
    seed : int
        Random seed applied to ``torch``, ``numpy``, and ``random``
        for reproducible embeddings.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: str = "cpu",
        cache_dir: Path | None = None,
        seed: int = 42,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._seed = seed

        # ── Determinism ────────────────────────────────────
        self._set_seeds(seed)

        # ── Model ──────────────────────────────────────────
        logger.info(
            "Loading SentenceTransformer '%s' on device='%s'",
            model_name,
            device,
        )
        self._model = SentenceTransformer(model_name, device=device)

        # ── Cache ──────────────────────────────────────────
        self._cache_dir = cache_dir
        self._cache: dict[str, list[float]] = {}
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            self._load_cache()

    # ── Public API ─────────────────────────────────────────

    @property
    def dimension(self) -> int:
        """Embedding dimensionality (384 for all-MiniLM-L6-v2)."""
        return 384

    def embed(self, text: str) -> list[float]:
        """
        Embed a single text string.

        Checks the in-memory / disk cache first; computes only on
        cache miss.
        """
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a batch of texts, leveraging the cache for hits.

        Returns a list of embedding vectors in the same order as
        *texts*.
        """
        results: list[list[float] | None] = [None] * len(texts)
        to_compute: list[tuple[int, str]] = []

        # 1. Check cache
        for idx, text in enumerate(texts):
            key = self._cache_key(text)
            cached = self._cache.get(key)
            if cached is not None:
                results[idx] = cached
            else:
                to_compute.append((idx, text))

        # 2. Compute misses in a single batch
        if to_compute:
            miss_texts = [t for _, t in to_compute]
            self._set_seeds(self._seed)  # ensure determinism per batch
            embeddings = self._model.encode(
                miss_texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            for (idx, text), vec in zip(to_compute, embeddings):
                vec_list = vec.tolist()
                key = self._cache_key(text)
                self._cache[key] = vec_list
                results[idx] = vec_list

            # 3. Persist new entries to disk
            if self._cache_dir is not None:
                self._save_cache()

            logger.debug(
                "Embedded %d texts (%d cache hits, %d computed)",
                len(texts),
                len(texts) - len(to_compute),
                len(to_compute),
            )

        return results  # type: ignore[return-value]

    # ── Internals ──────────────────────────────────────────

    @staticmethod
    def _cache_key(text: str) -> str:
        """SHA-256 hex digest of the text content."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _set_seeds(self, seed: int) -> None:
        """Pin all sources of non-determinism."""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # ── Disk cache (pickle) ────────────────────────────────

    @property
    def _cache_path(self) -> Path | None:
        if self._cache_dir is None:
            return None
        return self._cache_dir / "embedding_cache.pkl"

    def _load_cache(self) -> None:
        path = self._cache_path
        if path is not None and path.exists():
            try:
                with open(path, "rb") as fh:
                    self._cache = pickle.load(fh)
                logger.info(
                    "Loaded embedding cache (%d entries) from %s",
                    len(self._cache),
                    path,
                )
            except Exception:
                logger.warning("Corrupt embedding cache at %s — starting fresh", path)
                self._cache = {}

    def _save_cache(self) -> None:
        path = self._cache_path
        if path is None:
            return
        try:
            with open(path, "wb") as fh:
                pickle.dump(self._cache, fh, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:
            logger.warning("Failed to persist embedding cache to %s", path, exc_info=True)
