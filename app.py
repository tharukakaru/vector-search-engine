import streamlit as st
from semantic_search import SemanticSearchEngine

st.set_page_config(
    page_title="Vector Search Engine",
    layout="wide"
)

st.title("Vector Search Engine")
st.caption("Transformer-powered semantic similarity search")

@st.cache_resource
def load_engine(documents):
    engine = SemanticSearchEngine()
    engine.add(list(documents))
    return engine

text = st.text_area(
    "Documents (one per line)",
    "AI improves healthcare.\nPython is a programming language.\nVector databases enable semantic search.\nMachine learning supports medical diagnosis.",
    height=200
)

documents = tuple(
    line.strip()
    for line in text.splitlines()
    if line.strip()
)

query = st.text_input("Search query")

top_k = st.slider("Top results", 1, 10, 3)

st.metric("Documents", len(documents))

if st.button("Semantic Search", type="primary"):
    if not documents or not query.strip():
        st.warning("Enter documents and a query.")
    else:
        try:
            with st.spinner("Searching vectors..."):
                results = load_engine(documents).search(
                    query, top_k
                )

            st.dataframe(results)
        except Exception as exc:
            st.error(str(exc))
