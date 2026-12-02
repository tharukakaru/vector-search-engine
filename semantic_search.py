from vector_index import VectorIndex


class SemanticSearchEngine:
    def __init__(self, model=None):
        if model is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer("all-MiniLM-L6-v2")

        self.model = model
        self.index = VectorIndex()

    def add(self, documents):
        self.index.add(
            documents,
            self.model.encode(documents)
        )

    def search(self, query, top_k=3):
        if not query.strip():
            raise ValueError("Query cannot be empty")

        embedding = self.model.encode([query])[0]

        return self.index.search(embedding, top_k)
