import numpy as np


class VectorIndex:
    def __init__(self):
        self.documents = []
        self.vectors = None

    def add(self, documents, embeddings):
        vectors = np.asarray(embeddings, dtype=np.float32)

        if vectors.ndim != 2 or len(documents) != len(vectors):
            raise ValueError("Invalid embedding dimensions")

        if not len(documents) or not vectors.shape[1]:
            raise ValueError("Empty index input")

        if not np.isfinite(vectors).all():
            raise ValueError("Invalid vector values")

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)

        if np.any(norms == 0):
            raise ValueError("Zero vectors are not supported")

        vectors = vectors / norms

        if self.vectors is None:
            self.vectors = vectors
        else:
            if self.vectors.shape[1] != vectors.shape[1]:
                raise ValueError("Dimension mismatch")

            self.vectors = np.vstack([self.vectors, vectors])

        self.documents.extend(documents)

    def search(self, embedding, top_k=3):
        if top_k < 1:
            raise ValueError("top_k must be positive")

        if self.vectors is None:
            return []

        query = np.asarray(embedding, dtype=np.float32)

        if query.shape != (self.vectors.shape[1],):
            raise ValueError("Query dimension mismatch")

        norm = np.linalg.norm(query)

        if not np.isfinite(query).all() or norm == 0:
            raise ValueError("Invalid query vector")

        scores = self.vectors @ (query / norm)

        indices = np.argsort(-scores)[:top_k]

        return [
            {
                "document": self.documents[i],
                "score": float(scores[i])
            }
            for i in indices
        ]

    def save(self, path):
        if self.vectors is None:
            raise ValueError("Index is empty")

        np.savez_compressed(
            path,
            documents=np.asarray(self.documents, dtype=str),
            vectors=self.vectors
        )

    @classmethod
    def load(cls, path):
        index = cls()

        with np.load(path, allow_pickle=False) as data:
            index.add(
                data["documents"].tolist(),
                data["vectors"]
            )

        return index
