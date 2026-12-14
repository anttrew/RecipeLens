import json
import faiss
import numpy as np
import pandas as pd

from time import perf_counter
from pathlib import Path
from utils import load_queries


if __name__ == "__main__":
    faiss.omp_set_num_threads(6)

    embeddings = np.load(
        "data/processed/embeddings.npy",
        mmap_mode="r"
    )

    query_embeddings = np.load(
        "data/processed/query_embeddings.npy"
    ).astype(np.float32)

    faiss.normalize_L2(query_embeddings)

    corpus = pd.read_parquet(
        "data/processed/corpus.parquet",
        columns=["_id", "title"]
    )

    queries = load_queries()

    with open("results/flat_rankings.json") as f:
        flat_rankings = json.load(f)

    reference = {
        qid: {doc["id"] for doc in ranking[:10]}
        for qid, ranking in flat_rankings.items()
    }

    dimension = embeddings.shape[1]

    rng = np.random.default_rng(42)

    train_ids = rng.choice(
        len(embeddings),
        size=50000,
        replace=False
    )

    train = np.array(
        embeddings[train_ids],
        dtype=np.float32,
        copy=True
    )

    faiss.normalize_L2(train)

    rows = []

    def build(index):
        start = perf_counter()

        index.train(train)

        training_time = perf_counter() - start

        for offset in range(0, len(embeddings), 20000):
            batch = np.array(
                embeddings[offset:offset + 20000],
                dtype=np.float32,
                copy=True
            )

            faiss.normalize_L2(batch)
            index.add(batch)

        build_time = perf_counter() - start

        return training_time, build_time

    def benchmark(index, name, training_time, build_time):
        # Measure actual serialized index size
        path = Path("data/processed/temp_pq.faiss")

        faiss.write_index(index, str(path))

        size_mib = path.stat().st_size / 1024**2

        path.unlink()

        # Warm-up
        for vector in query_embeddings:
            index.search(vector.reshape(1, -1), 10)

        timings = []
        rankings = {}

        # Five repetitions
        for repeat in range(5):
            for i, query in enumerate(queries):
                vector = query_embeddings[i:i + 1]

                start = perf_counter()

                scores, indices = index.search(vector, 10)

                timings.append(
                    (perf_counter() - start) * 1000
                )

                if repeat == 0:
                    rankings[query["_id"]] = [
                        {
                            "id": corpus.iloc[idx]["_id"],
                            "title": corpus.iloc[idx]["title"],
                            "score": float(score)
                        }
                        for idx, score in zip(
                            indices[0], scores[0]
                        )
                        if idx >= 0
                    ]

        recalls = []

        for qid, ranking in rankings.items():
            retrieved = {doc["id"] for doc in ranking}

            recalls.append(
                len(retrieved & reference[qid]) / 10
            )

        row = {
            "index": name,
            "recall@10": np.mean(recalls),
            "mean_latency_ms": np.mean(timings),
            "median_latency_ms": np.median(timings),
            "p95_latency_ms": np.percentile(timings, 95),
            "index_size_mib": size_mib,
            "training_time_s": training_time,
            "build_time_s": build_time
        }

        rows.append(row)

        with open(f"results/{name}_rankings.json", "w") as f:
            json.dump(rankings, f, indent=2)

        print(
            f"{name}: "
            f"recall={row['recall@10']:.4f}, "
            f"latency={row['mean_latency_ms']:.4f} ms, "
            f"size={size_mib:.2f} MiB",
            flush=True
        )

    # Product Quantization
    for m in [24, 48, 96]:
        print(f"\nBuilding PQ, M={m}", flush=True)

        index = faiss.IndexPQ(
            dimension,
            m,
            8,
            faiss.METRIC_INNER_PRODUCT
        )

        index.pq.cp.seed = 42

        training_time, build_time = build(index)

        benchmark(
            index,
            f"pq_{m}",
            training_time,
            build_time
        )

        del index

    # IVF + Product Quantization
    print("\nBuilding IVF-PQ", flush=True)

    quantizer = faiss.IndexFlatIP(dimension)

    index = faiss.IndexIVFPQ(
        quantizer,
        dimension,
        512,
        48,
        8,
        faiss.METRIC_INNER_PRODUCT
    )

    index.cp.seed = 42
    index.pq.cp.seed = 42

    training_time, build_time = build(index)

    for nprobe in [8, 32, 64]:
        index.nprobe = nprobe

        benchmark(
            index,
            f"ivfpq_{nprobe}",
            training_time,
            build_time
        )

    results = pd.DataFrame(rows)

    results.to_csv(
        "results/pq_metrics.csv",
        index=False
    )

    print("\nFinal results:")
    print(results.round(4).to_string(index=False))