import json
import numpy as np
import pandas as pd

from time import perf_counter
from sklearn.feature_extraction.text import TfidfVectorizer
from utils import load_queries


if __name__ == "__main__":
    corpus = pd.read_parquet(
        "data/processed/corpus.parquet",
        columns=["_id", "title", "text"]
    )

    queries = load_queries()

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        dtype=np.float32,
        norm="l2"
    )

    start = perf_counter()

    matrix = vectorizer.fit_transform(corpus["text"])

    build_time = perf_counter() - start

    print(f"Matrix shape: {matrix.shape}")
    print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")
    print(f"Non-zero elements: {matrix.nnz}")
    print(f"Build time: {build_time:.2f} s")

    memory = (
        matrix.data.nbytes
        + matrix.indices.nbytes
        + matrix.indptr.nbytes
    ) / 1024**2

    print(f"Sparse matrix memory: {memory:.2f} MiB")

    # Release document texts
    corpus = corpus[["_id", "title"]].copy()

    query_vectors = vectorizer.transform(
        [q["text"] for q in queries]
    )

    rankings = {}
    timings = []

    for i, query in enumerate(queries):
        start = perf_counter()

        scores = (
            matrix @ query_vectors[i].T
        ).toarray().ravel()

        indices = np.argpartition(
            scores, -100
        )[-100:]

        indices = indices[
            np.argsort(-scores[indices])
        ]

        timings.append(
            (perf_counter() - start) * 1000
        )

        rankings[query["_id"]] = [
            {
                "id": corpus.iloc[idx]["_id"],
                "title": corpus.iloc[idx]["title"],
                "score": float(scores[idx])
            }
            for idx in indices
        ]

    with open("results/tfidf_100_rankings.json", "w") as f:
        json.dump(rankings, f, indent=2)

    top10 = {
        qid: ranking[:10]
        for qid, ranking in rankings.items()
    }

    with open("results/tfidf_rankings.json", "w") as f:
        json.dump(top10, f, indent=2)

    metrics = {
        "vocabulary_size": len(vectorizer.vocabulary_),
        "nonzero_elements": matrix.nnz,
        "matrix_memory_mib": memory,
        "build_time_s": build_time,
        "mean_latency_ms": np.mean(timings),
        "p95_latency_ms": np.percentile(timings, 95)
    }

    pd.DataFrame([metrics]).to_csv(
        "results/tfidf_metrics.csv",
        index=False
    )

    print("\nPerformance:")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    for query in queries[:3]:
        print(f"\nQuery: {query['text']}")

        for rank, doc in enumerate(
            rankings[query["_id"]][:5], 1
        ):
            print(
                f"{rank}. {doc['title']} "
                f"({doc['score']:.4f})"
            )