"""FAISS vector store preserving full passage-level provenance metadata."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import faiss
import numpy as np

from core.chunk_manager import DocumentChunk


@dataclass(frozen=True)
class RetrievedChunk:
    """Search result pairing a DocumentChunk with its similarity score."""

    chunk: DocumentChunk
    score: float
    rank: int


class VectorStore:
    """In-memory and disk-serializable FAISS cosine-similarity index."""

    INDEX_FILENAME = "index.faiss"
    METADATA_FILENAME = "chunks.json"

    def __init__(self, dimension: int) -> None:
        if dimension <= 0:
            raise ValueError("Embedding dimension must be greater than 0.")
        self.dimension = dimension
        # IndexFlatIP over L2-normalized embeddings computes exact cosine similarity
        self._index: faiss.IndexFlatIP = faiss.IndexFlatIP(dimension)
        self._chunks: List[DocumentChunk] = []

    @property
    def total_chunks(self) -> int:
        return len(self._chunks)

    @property
    def document_ids(self) -> List[str]:
        return sorted({chunk.doc_id for chunk in self._chunks})

    @property
    def total_documents(self) -> int:
        return len(self.document_ids)

    def add_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        embeddings: np.ndarray,
    ) -> int:
        """Add chunks and their corresponding normalized embeddings to the index."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatch between chunks ({len(chunks)}) and embeddings ({len(embeddings)})."
            )
        if not chunks:
            return 0

        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Expected embeddings of shape (N, {self.dimension}), got {vectors.shape}."
            )

        faiss.normalize_L2(vectors)
        self._index.add(vectors)
        self._chunks.extend(chunks)
        return len(chunks)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        doc_id_filter: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Retrieve the top-k most similar chunks with provenance metadata."""
        if self.total_chunks == 0 or top_k <= 0:
            return []

        query_vec = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        if query_vec.shape[1] != self.dimension:
            raise ValueError(
                f"Query embedding dimension {query_vec.shape[1]} != index dimension {self.dimension}."
            )
        faiss.normalize_L2(query_vec)

        search_k = self.total_chunks if doc_id_filter else min(top_k, self.total_chunks)
        scores, indices = self._index.search(query_vec, search_k)

        results: List[RetrievedChunk] = []
        rank = 1
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            chunk = self._chunks[idx]
            if doc_id_filter and chunk.doc_id != doc_id_filter:
                continue
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=float(score),
                    rank=rank,
                )
            )
            rank += 1
            if len(results) >= top_k:
                break

        return results

    def get_all_chunks(self) -> List[DocumentChunk]:
        """Return a copy of all stored chunks."""
        return list(self._chunks)

    def clear(self) -> None:
        """Reset the vector index and stored chunk metadata."""
        self._index = faiss.IndexFlatIP(self.dimension)
        self._chunks.clear()

    def save(self, directory: Path | str) -> None:
        """Persist FAISS index and JSON chunk metadata safely (no pickle)."""
        target_dir = Path(directory)
        target_dir.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self._index, str(target_dir / self.INDEX_FILENAME))
        payload: Dict[str, object] = {
            "dimension": self.dimension,
            "chunks": [chunk.to_dict() for chunk in self._chunks],
        }
        (target_dir / self.METADATA_FILENAME).write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path | str) -> "VectorStore":
        """Load a saved VectorStore from disk."""
        source_dir = Path(directory)
        index_path = source_dir / cls.INDEX_FILENAME
        meta_path = source_dir / cls.METADATA_FILENAME

        if not index_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"VectorStore files not found in '{source_dir}'."
            )

        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        store = cls(dimension=int(payload["dimension"]))
        store._index = faiss.read_index(str(index_path))
        store._chunks = [DocumentChunk(**item) for item in payload["chunks"]]
        return store
