from semantic_search import SemanticSearchEngine

documents = [
    "Artificial intelligence improves medical diagnosis.",
    "Python is a popular programming language.",
    "Vector databases support semantic search.",
    "Doctors use machine learning in healthcare.",
    "Financial markets respond to economic changes."
]

engine = SemanticSearchEngine()
engine.add(documents)

for result in engine.search("AI applications in medicine"):
    print(result)

engine.index.save("vector_index.npz")
print("Persistent index saved.")
