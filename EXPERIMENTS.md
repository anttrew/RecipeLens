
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

## Experiment 4: PCA dimensionality reduction

PCA was fitted on 50,000 randomly sampled embeddings.
Exact search was evaluated over all 500,000 documents.

| Dimensions | Variance | Recall@10 | Latency, ms | Memory, MiB |
|------------|----------|-----------|-------------|-------------|
| 384 | 1.0000 | 1.0000 | 31.1145 | 732.42 |
| 256 | 0.9884 | 0.7900 | 19.3247 | 488.28 |
| 128 | 0.8985 | 0.6300 | 12.8816 | 244.14 |
| 64  | 0.7380 | 0.4433 | 5.1821  | 122.07 |
| 32  | 0.5627 | 0.2867 | 2.0603  | 61.04  |

High explained variance does not necessarily preserve
nearest-neighbor rankings.

## Experiment 5: ANN index comparison

Dataset: 500,000 embeddings, 384 dimensions.
Hardware: AMD Ryzen 5 7535HS, 6 CPU threads.

| Index | Recall@10 | Latency, ms | Size, MiB |
|-------|-----------|-------------|-----------|
| FlatIP   | 1.0000 | 30.8703 | 732.42 |
| IVF-8    | 0.8300 | 0.8352  | 736.99 |
| IVF-32   | 0.9533 | 20.8400 | 736.99 |
| IVF-64   | 0.9800 | 6.4918  | 736.99 |
| HNSW-32  | 0.7833 | 0.1270  | 801.22 |
| HNSW-64  | 0.8533 | 5.3522  | 801.22 |
| HNSW-128 | 0.8833 | 7.6360  | 801.22 |

IVF-64 is the preliminary preferred configuration
due to its high nearest-neighbor recall.

Latency measurements require repeated runs.

## Experiment 6: Dynamic INT8 quantization

Model: all-MiniLM-L6-v2.
Hardware: AMD Ryzen 5 7535HS, CPU, 6 threads.
Sample: 1,000 randomly selected recipes.
Evaluation: 30 search queries.

| Metric | FP32 | INT8 |
|--------|------|------|
| Model size, MiB | 86.6832 | 55.9143 |
| Encoding time, s | 14.4757 | 10.4893 |
| Documents per second | 69.0812 | 95.3348 |
| Query batch time, s | 0.0245 | 0.0186 |
| Mean cosine similarity | 1.0000 | 0.9171 |
| Recall@10 | 1.0000 | 0.7000 |

Observations:

- Model size decreased by 35.5%.
- Document encoding throughput increased by 38.0%.
- Quantization changes embedding geometry.
- Only 70% of the original top-10 neighbors
  are preserved.

Limitations:

- Only linear layers were quantized.
- Encoding was evaluated on 1,000 documents.
- Corpus embeddings remained unchanged.
- Retrieval evaluates query-side quantization.
- Nearest-neighbor recall does not directly
  measure document relevance.
- The quantization API is deprecated.