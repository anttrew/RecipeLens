
import json
import time
import numpy as np
import pandas as pd
import faiss
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from utils import load_queries


embeddings = np.load(
    "data/processed/embeddings.npy",
    mmap_mode="r"
)

query_embeddings = np.load(
    "data/processed/query_embeddings.npy"
)

corpus = pd.read_parquet(
    "data/processed/corpus.parquet",
    columns=["_id", "title"]
)

queries = load_queries()

assert len(corpus) == len(embeddings)
assert len(queries) == len(query_embeddings)

faiss.omp_set_num_threads(6)

# Fit PCA on a random subset

rng = np.random.default_rng(42)

sample_ids = rng.choice(
    len(embeddings),
    size=50000,
    replace=False
)

sample = embeddings[sample_ids]

pca = PCA(n_components=384, svd_solver="full")

start = time.perf_counter()

with threadpool_limits(limits=6):
    pca.fit(sample)

print(f"PCA fitting: {time.perf_counter() - start:.2f} s")

del sample

# Explained variance

variance = np.cumsum(
    pca.explained_variance_ratio_
)

plt.figure(figsize=(9, 5))
plt.plot(np.arange(1, 385), variance)

for threshold in [0.90, 0.95, 0.99]:
    dim = np.searchsorted(variance, threshold) + 1

    print(f"{threshold:.0%} variance: {dim} dimensions")

    plt.axhline(
        threshold,
        linestyle="--",
        alpha=0.4
    )

plt.xlabel("Number of components")
plt.ylabel("Cumulative explained variance")
plt.title("PCA explained variance")
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("results/pca_variance.png", dpi=180)
plt.close()

# Search at different dimensionalities

results = []
baseline = None

for dim in [384, 256, 128, 64, 32]:
    print(f"\nDimension: {dim}")

    index = faiss.IndexFlatIP(dim)

    start = time.perf_counter()

    with threadpool_limits(limits=6):
        for offset in range(0, len(embeddings), 20000):
            batch = np.array(
                embeddings[offset:offset + 20000],
                dtype=np.float32
            )

            if dim != 384:
                batch = (
                    batch - pca.mean_
                ) @ pca.components_[:dim].T

            batch = np.ascontiguousarray(
                batch,
                dtype=np.float32
            )

            faiss.normalize_L2(batch)
            index.add(batch)

        q = query_embeddings.copy()

        if dim != 384:
            q = (
                q - pca.mean_
            ) @ pca.components_[:dim].T

        q = np.ascontiguousarray(q, dtype=np.float32)
        faiss.normalize_L2(q)

    build_time = time.perf_counter() - start

    # Warm-up
    index.search(q[:1], 10)

    latencies = []
    neighbors = []
    rankings = {}

    for i, query in enumerate(queries):
        start = time.perf_counter()

        scores, ids = index.search(q[i:i + 1], 10)

        latencies.append(
            (time.perf_counter() - start) * 1000
        )

        neighbors.append(ids[0].tolist())

        rankings[query["_id"]] = [
            {
                "id": corpus.iloc[idx]["_id"],
                "title": corpus.iloc[idx]["title"],
                "score": float(score)
            }
            for idx, score in zip(ids[0], scores[0])
        ]

    if baseline is None:
        baseline = neighbors

    recall = np.mean([
        len(set(a) & set(b)) / 10
        for a, b in zip(baseline, neighbors)
    ])

    memory = index.ntotal * dim * 4 / 1024**2

    row = {
        "dimension": dim,
        "explained_variance": float(variance[dim - 1]),
        "recall@10": recall,
        "mean_latency_ms": np.mean(latencies),
        "p95_latency_ms": np.percentile(latencies, 95),
        "vector_memory_mib": memory,
        "build_time_s": build_time
    }

    results.append(row)

    print(pd.Series(row).round(4).to_string())

    with open(f"results/pca_{dim}_rankings.json", "w") as f:
        json.dump(rankings, f, indent=2)

    del index

results = pd.DataFrame(results)

results.to_csv("results/pca_metrics.csv", index=False)

print("\nFinal results:")
print(results.round(4).to_string(index=False))
