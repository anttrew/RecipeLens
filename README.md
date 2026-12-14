# RecipeLens

A hybrid recipe search engine built for the Deep Learning for Search course at HSE University.

The system retrieves recipes from a corpus of 500,000 documents using lexical and semantic search, rank fusion, and neural reranking.

## Search pipeline

BM25 + MiniLM (INT8) → FAISS IVF-Flat → RRF → Cross-encoder → Top 10

## Results

| Method | nDCG@10 |
|---|---:|
| TF-IDF | 0.5055 |
| BM25 | 0.5525 |
| Dense retrieval | 0.7382 |
| Hybrid + Cross-encoder | 0.7939 |
| Final optimized pipeline | 0.7877 |

The final pipeline achieves a mean search latency of 1.09 seconds on a CPU.

## Installation

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt \
    --index-strategy unsafe-best-match
```

## Usage

```bash
streamlit run app.py
```

The application requires a prepared corpus, BM25 index and FAISS index in `data/processed/`.

## Repository structure

- `preprocessing/`: dataset preparation and exploration
- `retrieval/`: search algorithms and optimization
- `evaluation/`: relevance judgments, metrics and statistical analysis
- `notebooks/`: document embedding generation
- `results/`: experimental results
- `app.py`: interactive search application

Dataset: [ReciFine](https://huggingface.co/datasets/nuhuibrahim/recifine)

Experimental details and limitations are described in [EXPERIMENTS.md](EXPERIMENTS.md).