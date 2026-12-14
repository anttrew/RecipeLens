
# Experiments

## Experiment 1: BM25 baseline

### Configuration

- Corpus: 500,000 recipes
- Queries: 30
- Implementation: bm25s 0.3.17
- BM25 variant: Lucene
- k1: 1.5
- b: 0.75
- Top-k: 10
- English stopword removal

### Hardware

- CPU: AMD Ryzen 5 7535HS
- RAM: approximately 7 GiB
- OS: Fedora Linux
- Python: 3.12.16

### Performance

- Index build time (run 1): 32.84 s
- Index build time (run 2): 31.68 s
- Peak process RAM: 2.73 GiB
- Total execution time: 33.69 s

### Preliminary observations

- Lexical matching does not always capture query intent.
- Recipes mentioning the requested dish may outrank
  recipes for the dish itself.
- French onion soup and chocolate chip cookies
  illustrate this limitation.
- Both runs produced identical rankings.

### Quality evaluation

Pending relevance annotation.

## Experiment 2: Dense retrieval

- Model: all-MiniLM-L6-v2
- Hardware: NVIDIA Tesla T4
- Corpus size: 500,000 documents
- Embedding dimension: 384
- Maximum sequence length: 256
- Inference precision: FP16
- Storage precision: FP32
- Similarity: cosine
- Search: exhaustive
- Evaluation queries: 30
- Retrieved documents per query: 10

### Observations

Dense retrieval produces more relevant-looking
results for several title-based queries than BM25.

The document token length distribution is
right-skewed. Some documents exceed the model's
maximum sequence length.

Formal relevance evaluation is pending.

## Relevance annotation

- Queries: 30
- Query categories: 6
- Pooling depth: 10
- Query-document pairs: 577
- Unique documents: 572
- Relevance scale: 0, 1, 2
- Annotation: AI-assisted heuristic labeling
- Human verification: pending
- Retrieval method and rank hidden during annotation
- Annotation order randomized with seed 42

## Experiment 3: Retrieval quality comparison

Corpus: 500,000 recipes.
Evaluation: 30 queries across 6 categories.
Relevance judgments: 577 query-document pairs.
Annotation: AI-assisted, preliminary.

| Method | nDCG@10 | MAP@10 | MRR@10 | P@10 |
|--------|---------|--------|--------|------|
| BM25   | 0.5895  | 0.5855 | 0.7972 | 0.6500 |
| Dense  | 0.7781  | 0.7863 | 0.8819 | 0.8067 |
| Hybrid | 0.7179  | 0.6975 | 0.8344 | 0.7500 |

Observations:

- Dense retrieval improves nDCG@10 by 32.0%
  relative to BM25.
- Dense retrieval performs particularly well
  on title and semantic queries.
- Hybrid retrieval performs best on ingredient
  and cooking method queries.
- All methods struggle with constraint-based queries.
- RRF does not outperform dense retrieval overall.
- All retrieved documents have relevance judgments.

Limitations:

- Preliminary AI-assisted relevance judgments.
- Only five queries per category.
- Shallow pooling depth.
- Human verification is pending.

Next experiment:

Analyze embedding structure and investigate
dimensionality reduction using PCA.