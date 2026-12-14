# Experiments

## 1. Dataset

The ReciFine dataset contains approximately 2.23 million recipes. After validation and exact deduplication, 500,000 documents were sampled for the experiments.

The sample preserves the source distribution, average document length and ingredient count of the original dataset.

Each document contains a title, ingredients and cooking directions.

## 2. Evaluation

The evaluation set contains 30 English queries divided into six categories:

- Recipe titles
- Ingredients
- Cooking methods
- Equipment
- Semantic queries
- Negative constraints

Relevance was assessed on a three-level scale: 0 (irrelevant), 1 (partially relevant), and 2 (highly relevant).

The final pooled evaluation set contains 1,868 query-document judgments.

Metrics: nDCG@10, MAP@10, MRR@10 and Precision@10.

## 3. Retrieval methods

The following methods were evaluated:

- TF-IDF with cosine similarity
- BM25
- Dense retrieval with all-MiniLM-L6-v2
- Reciprocal Rank Fusion
- Cross-encoder reranking

Dense retrieval uses normalized 384-dimensional embeddings. Hybrid retrieval combines lexical and dense top-100 candidates using RRF with k=60.

## 4. Embedding analysis and dimensionality reduction

PCA was fitted on 50,000 document embeddings.

| Dimensions | Explained variance | Index size, MiB | Recall@10 |
|---:|---:|---:|---:|
| 384 | 100% | 732.4 | 1.000 |
| 256 | 98.84% | 488.3 | 0.790 |
| 128 | 89.85% | 244.1 | 0.630 |
| 64 | 73.80% | 122.1 | 0.443 |
| 32 | 56.27% | 61.0 | 0.287 |

Dimensionality reduction decreases memory consumption but changes nearest-neighbor rankings. PCA was not selected for the final pipeline.

## 5. Vector index optimization

Flat, IVF-Flat, HNSW, PQ and IVF-PQ indexes were evaluated.

| Index | Recall@10 | Search time, ms | Size, MiB |
|---|---:|---:|---:|
| Flat | 1.000 | 29.49 | 732.4 |
| IVF-32 | 0.953 | 2.80 | 737.0 |
| IVF-64 | 0.980 | 4.99 | 737.0 |
| HNSW-128 | 0.893 | 0.31 | 801.2 |
| IVF-PQ-32 | 0.547 | 0.57 | 27.8 |

Recall measures overlap with exact dense retrieval rather than human relevance.

IVF-Flat provides a favorable speed-quality trade-off. IVF-PQ substantially reduces index size but has lower nearest-neighbor recall.

## 6. Model quantization

Dynamic INT8 quantization was applied to the linear layers of the MiniLM query encoder.

| Metric | FP32 | INT8 |
|---|---:|---:|
| Model size, MiB | 86.68 | 55.91 |
| Encoding throughput, docs/s | 69.08 | 95.33 |
| Single-query encoding, ms | 7.94 | 3.36 |

The existing document embeddings were retained. Therefore, the retrieval experiments evaluate query-side quantization rather than full-corpus INT8 encoding.

## 7. Retrieval quality

| Method | nDCG@10 | MAP@10 | MRR@10 |
|---|---:|---:|---:|
| TF-IDF | 0.5055 | 0.5759 | 0.9037 |
| BM25 | 0.5525 | 0.5651 | 0.7972 |
| Dense | 0.7382 | 0.7702 | 0.8819 |
| Hybrid RRF | 0.7083 | 0.7374 | 0.8722 |
| Hybrid + CE-20 | 0.7478 | 0.7730 | 0.9167 |
| Hybrid + CE-50 | 0.7917 | 0.8065 | 0.9000 |
| Hybrid + CE-100 | 0.7939 | 0.8110 | 0.9000 |
| Final pipeline | 0.7877 | 0.8086 | 0.9000 |

Cross-encoder reranking improves average ranking quality. Reranking 50 candidates provides nearly the same observed nDCG as reranking 100 candidates.

## 8. Statistical analysis

Paired permutation tests and bootstrap confidence intervals were computed using 10,000 iterations. Holm correction was applied to multiple comparisons.

Statistically significant improvements after correction include:

- Dense retrieval over BM25: p = 0.0187
- BM25 with cross-encoder over BM25: p = 0.0012
- CE-50 over CE-20: p = 0.0320

The difference between CE-50 and CE-100 was not statistically significant. This does not establish statistical equivalence.

## 9. Error analysis

Negative constraints remain the most challenging query category.

For example, the query "Pasta with cheese but without tomatoes" retrieves recipes containing tomatoes.

Cross-encoder reranking substantially improves the query "No-bake chocolate dessert", increasing nDCG@10 from 0 to 0.9368.

Broad semantic queries sometimes perform better with dense retrieval alone.

## 10. Final pipeline

The final application combines:

- BM25 top-100 retrieval
- INT8 MiniLM query encoding
- IVF-Flat with nprobe=32
- RRF fusion
- Cross-encoder reranking of 50 candidates
- Top-10 output

End-to-end latency was measured on 30 queries using a Ryzen 5 7535HS CPU.

| Component | Mean latency, ms |
|---|---:|
| BM25 | 54.71 |
| Dense retrieval | 26.28 |
| RRF | 0.21 |
| Cross-encoder | 1008.56 |
| Total | 1089.77 |

P95 latency: 1696.93 ms.

The final pipeline achieves nDCG@10 of 0.7877, representing a 42.6% relative improvement over BM25.

## 11. Limitations

- The evaluation contains only 30 queries.
- Relevance judgments are predominantly AI-assisted and have not undergone a completed independent human audit.
- Relevance is evaluated using pooled judgments.
- Configuration selection and evaluation use the same query set.
- Negative ingredient and cooking constraints are not explicitly enforced.
- Quantization was evaluated primarily on the query encoder.

Detailed experimental outputs are available in the `results/` directory.