import json
import gc
import faiss
import torch
import numpy as np
import pandas as pd

from pathlib import Path
from time import perf_counter
from sentence_transformers import SentenceTransformer
from torch.ao.quantization import quantize_dynamic
from utils import load_queries


def save_rankings(name, rankings):
    with open(f"results/{name}_rankings.json", "w") as f:
        json.dump(rankings, f, indent=2)


def index_size(index):
    path = Path("data/processed/temp_index.faiss")

    faiss.write_index(index, str(path))

    size = path.stat().st_size / 1024**2

    path.unlink()

    return size


if __name__ == "__main__":
    torch.set_num_threads(6)
    torch.backends.quantized.engine = "x86"
    faiss.omp_set_num_threads(6)

    queries = load_queries()
    query_texts = [q["text"] for q in queries]

    corpus = pd.read_parquet(
        "data/processed/corpus.parquet",
        columns=["_id", "title"]
    )

    embeddings = np.load(
        "data/processed/embeddings.npy",
        mmap_mode="r"
    )

    dim = embeddings.shape[1]

    rng = np.random.default_rng(42)

    # Query encoders

    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device="cpu"
    )

    model.eval()

    quantized = quantize_dynamic(
        model,
        {torch.nn.Linear},
        dtype=torch.qint8,
        inplace=False
    )

    quantized.eval()

    encoders = {
        "fp32": model,
        "int8": quantized
    }

    query_vectors = {}
    encoding_times = {}

    for name, encoder in encoders.items():
        print(f"\nEncoding with {name}", flush=True)

        # Warm-up
        for text in query_texts:
            encoder.encode(
                [text],
                normalize_embeddings=True,
                show_progress_bar=False
            )

        vectors = []
        timings = []

        for repeat in range(5):
            for text in query_texts:
                start = perf_counter()

                vector = encoder.encode(
                    [text],
                    normalize_embeddings=True,
                    show_progress_bar=False
                )

                timings.append(
                    (perf_counter() - start) * 1000
                )

                if repeat == 0:
                    vectors.append(vector[0])

        query_vectors[name] = np.ascontiguousarray(
            vectors,
            dtype=np.float32
        )

        faiss.normalize_L2(query_vectors[name])

        encoding_times[name] = np.array(
            timings
        ).reshape(5, len(queries))

        print(
            f"Mean encoding latency: "
            f"{np.mean(timings):.4f} ms"
        )

    del encoders, model, quantized
    del encoder

    gc.collect()

    # Index training sample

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
    baseline = {}

    def add_embeddings(index):
        for offset in range(0, len(embeddings), 20000):
            batch = np.array(
                embeddings[offset:offset + 20000],
                dtype=np.float32,
                copy=True
            )

            faiss.normalize_L2(batch)
            index.add(batch)

    def benchmark(
        index,
        index_name,
        encoder_name,
        size,
        build_time
    ):
        name = f"{encoder_name}_{index_name}"

        vectors = query_vectors[encoder_name]

        # Warm-up all queries
        for vector in vectors:
            index.search(
                vector.reshape(1, -1), 10
            )

        rankings = {}
        timings = []
        total_timings = []

        for repeat in range(5):
            order = rng.permutation(len(queries))

            for i in order:
                query = queries[i]
                qid = query["_id"]

                start = perf_counter()

                scores, ids = index.search(
                    vectors[i:i + 1], 10
                )

                elapsed = (
                    perf_counter() - start
                ) * 1000

                timings.append(elapsed)

                total_timings.append(
                    elapsed
                    + encoding_times[encoder_name][repeat, i]
                )

                if repeat == 0:
                    rankings[qid] = [
                        {
                            "id": corpus.iloc[idx]["_id"],
                            "title": corpus.iloc[idx]["title"],
                            "score": float(score)
                        }
                        for idx, score in zip(
                            ids[0], scores[0]
                        )
                        if idx >= 0
                    ]

        neighbors = {
            qid: {doc["id"] for doc in ranking}
            for qid, ranking in rankings.items()
        }

        if index_name == "flat":
            baseline[encoder_name] = neighbors

        recall = np.mean([
            len(neighbors[qid] & baseline["fp32"][qid]) / 10
            for qid in neighbors
        ])

        index_recall = np.mean([
            len(
                neighbors[qid]
                & baseline[encoder_name][qid]
            ) / 10
            for qid in neighbors
        ])

        row = {
            "configuration": name,
            "encoder": encoder_name,
            "index": index_name,
            "recall@10": recall,
            "index_recall@10": index_recall,
            "encoding_ms": np.mean(
                encoding_times[encoder_name]
            ),
            "search_mean_ms": np.mean(timings),
            "search_median_ms": np.median(timings),
            "search_p95_ms": np.percentile(timings, 95),
            "estimated_total_mean_ms": np.mean(total_timings),
            "estimated_total_p95_ms": np.percentile(
                total_timings, 95
            ),
            "index_size_mib": size,
            "build_time_s": build_time
        }

        rows.append(row)

        save_rankings(
            f"optimized_{name}",
            rankings
        )

        print(
            f"{name}: "
            f"recall={recall:.4f}, "
            f"index recall={index_recall:.4f}, "
            f"search={row['search_mean_ms']:.4f} ms, "
            f"estimated total="
            f"{row['estimated_total_mean_ms']:.4f} ms",
            flush=True
        )

    # Flat

    print("\nBuilding FlatIP", flush=True)

    start = perf_counter()

    index = faiss.IndexFlatIP(dim)
    add_embeddings(index)

    build_time = perf_counter() - start
    size = index_size(index)

    for encoder_name in ["fp32", "int8"]:
        benchmark(
            index,
            "flat",
            encoder_name,
            size,
            build_time
        )

    del index
    gc.collect()

    # IVF

    print("\nBuilding IVF", flush=True)

    start = perf_counter()

    index = faiss.IndexIVFFlat(
        faiss.IndexFlatIP(dim),
        dim,
        512,
        faiss.METRIC_INNER_PRODUCT
    )

    index.cp.seed = 42

    index.train(train)
    add_embeddings(index)

    build_time = perf_counter() - start
    size = index_size(index)

    for nprobe in [8, 32, 64]:
        index.nprobe = nprobe

        for encoder_name in ["fp32", "int8"]:
            benchmark(
                index,
                f"ivf_{nprobe}",
                encoder_name,
                size,
                build_time
            )

    # Save the index for the future demo
    index.nprobe = 64

    faiss.write_index(
        index,
        "data/processed/ivf_index.faiss"
    )

    del index
    gc.collect()

    # HNSW

    print("\nBuilding HNSW", flush=True)

    start = perf_counter()

    index = faiss.IndexHNSWFlat(
        dim,
        16,
        faiss.METRIC_INNER_PRODUCT
    )

    index.hnsw.efConstruction = 80

    add_embeddings(index)

    build_time = perf_counter() - start
    size = index_size(index)

    for ef in [32, 64, 128]:
        index.hnsw.efSearch = ef

        benchmark(
            index,
            f"hnsw_{ef}",
            "fp32",
            size,
            build_time
        )

    del index

    results = pd.DataFrame(rows)

    results.to_csv(
        "results/optimized_metrics.csv",
        index=False
    )

    print("\nFinal results:")
    print(results.round(4).to_string(index=False))