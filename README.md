# Vector Search Engine

![Python](https://img.shields.io/badge/Python-3.12-blue)
![NumPy](https://img.shields.io/badge/NumPy-Vector_Search-blue)
![CI](https://github.com/tharukakaru/vector-search-engine/actions/workflows/ci.yml/badge.svg)

A local semantic vector search prototype using transformer embeddings
and exact cosine similarity retrieval.

## Features

- Transformer-based document embeddings
- Normalized vector indexing
- Cosine similarity ranking
- Incremental document indexing
- Persistent NPZ vector storage
- Interactive Streamlit dashboard
- Automated unit tests
- GitHub Actions CI

## Installation

```bash
pip install -r requirements.txt
```

## Run

```bash
python demo.py
python -m streamlit run app.py
```

## Testing

```bash
python -m unittest discover -v
```

## Limitations

This prototype uses exact NumPy vector search rather than
approximate nearest-neighbor indexing. Large-scale performance,
concurrent indexing and model-specific persistence metadata
require further development.

## Roadmap

- FAISS integration
- Metadata filtering
- Large-scale vector benchmarks
- REST API
- Approximate nearest-neighbor search
