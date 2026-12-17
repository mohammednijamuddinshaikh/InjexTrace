"""Text embedding management using Sentence Transformers for InjexTrace."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from config import CONFIG


class EmbeddingManager:
    """Generates L2-normalized dense embeddings for chunks and queries."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        local_files_only: bool = False,
    ) -> None:
        self.model_name = model_name or CONFIG.embedding_model_name
        self.local_files_only = local_files_only
        self._model: Optional[SentenceTransformer] = None
        self._dimension: Optional[int] = None

    def _load_model(self) -> SentenceTransformer:
        """Lazy-load the SentenceTransformer model (cache-first, then download)."""
        if self._model is None:
            try:
                self._model = SentenceTransformer(
                    self.model_name,
                    local_files_only=True,
                )
            except Exception:
                if self.local_files_only:
                    raise
                self._model = SentenceTransformer(
                    self.model_name,
                    local_files_only=False,
                )
            if hasattr(self._model, "get_embedding_dimension"):
                self._dimension = self._model.get_embedding_dimension()
            else:
                self._dimension = self._model.get_sentence_embedding_dimension()
        return self._model

    @property
    def dimension(self) -> int:
        """Return the embedding vector dimensionality."""
        if self._dimension is None:
            self._load_model()
        assert self._dimension is not None
        return self._dimension

    def encode_texts(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        normalize: bool = True,
    ) -> np.ndarray:
        """Encode a sequence of passages into a 2D float32 numpy array."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        model = self._load_model()
        embeddings = model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def encode_query(self, query: str, normalize: bool = True) -> np.ndarray:
        """Encode a single query string into a 1D float32 numpy array."""
        if not query or not query.strip():
            raise ValueError("Query string must not be empty.")
        vectors = self.encode_texts([query.strip()], normalize=normalize)
        return vectors[0]
