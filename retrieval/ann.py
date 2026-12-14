
import json
import time
import numpy as np
import pandas as pd
import faiss

from utils import load_queries


embeddings = np.load(
    "data/processed/embeddings.npy"
)

query_embeddings = np.load(
    "data/processed/query_embeddings.npy"
)

corpus = pd.read_parquet(
    "data/processed/corpus.parquet",
    columns=["_id", "title"]
)

queries = load_queries()

faiss.normalize_L2(embeddings)
faiss.normalize_L2(query_embeddings)

faiss.omp_set_num_threads(6)

dim = embeddings.shape[1]

results = []
baseline = None


def benchmark(index, name, build_time):
    global baseline

    index.search(query_embeddings[:1], 10)

    latencies = []
    neighbors = []
    rankings = {}

    for i, query in enumerate(queries):
        start = time.perf_counter()

        scores, ids = index.search(
            query_embeddings[i:i + 1], 10
        )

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
            if idx >= 0
        ]

    if baseline is None:
        baseline = neighbors

    recall = np.mean([
        len(set(a) & set(b)) / 10
        for a, b in zip(baseline, neighbors)
    ])

    index_size = faiss.serialize_index(index).nbytes / 1024**2

    row = {
        "index": name,
        "recall@10": recall,
        "mean_latency_ms": np.mean(latencies),
        "p95_latency_ms": np.percentile(latencies, 95),
        "index_size_mib": index_size,
        "build_time_s": build_time
    }

    results.append(row)

    print(pd.Series(row).to_string())

    with open(f"results/{name}_rankings.json", "w") as f:
        json.dump(rankings, f, indent=2)


# Exact search

print("\nBuilding FlatIP...", flush=True)

start = time.perf_counter()

index = faiss.IndexFlatIP(dim)
index.add(embeddings)

build_time = time.perf_counter() - start

benchmark(index, "flat", build_time)

del index


# IVF

print("\nBuilding IVF...", flush=True)

start = time.perf_counter()

quantizer = faiss.IndexFlatIP(dim)

index = faiss.IndexIVFFlat(
    quantizer,
    dim,
    512,
    faiss.METRIC_INNER_PRODUCT
)

index.cp.seed = 42

rng = np.random.default_rng(42)

sample_ids = rng.choice(
    len(embeddings),
    size=50000,
    replace=False
)

index.train(embeddings[sample_ids])
index.add(embeddings)

build_time = time.perf_counter() - start

for nprobe in [8, 32, 64]:
    index.nprobe = nprobe

    print(f"\nIVF nprobe={nprobe}")

    benchmark(
        index,
        f"ivf_{nprobe}",
        build_time
    )

del index


# HNSW

print("\nBuilding HNSW...", flush=True)

start = time.perf_counter()

index = faiss.IndexHNSWFlat(
    dim,
    16,
    faiss.METRIC_INNER_PRODUCT
)

index.hnsw.efConstruction = 80

for offset in range(0, len(embeddings), 50000):
    index.add(embeddings[offset:offset + 50000])

    print(
        f"Indexed: {index.ntotal}/{len(embeddings)}",
        flush=True
    )

build_time = time.perf_counter() - start

for ef in [32, 64, 128]:
    index.hnsw.efSearch = ef

    print(f"\nHNSW efSearch={ef}")

    benchmark(
        index,
        f"hnsw_{ef}",
        build_time
    )

del index


# Save results

results = pd.DataFrame(results)

results.to_csv(
    "results/ann_metrics.csv",
    index=False
)

print("\nFinal results:")
print(results.round(4).to_string(index=False))
