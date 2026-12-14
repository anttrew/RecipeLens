import json
import bm25s
import numpy as np
import faiss

from time import perf_counter
from utils import load_corpus, load_queries
from retrieval.bm25 import search
from retrieval.hybrid import rrf


def save_rankings(name, rankings):
    with open(f"results/{name}_rankings.json", "w") as f:
        json.dump(rankings, f, indent=2)


if __name__ == "__main__":
    corpus = load_corpus()
    queries = load_queries()

    k = 100

    # BM25 candidates
    retriever = bm25s.BM25.load(
        "data/processed/bm25_index",
        mmap=True
    )

    bm25_rankings = {}

    start = perf_counter()

    for query in queries:
        bm25_rankings[query["_id"]] = search(
            retriever,
            corpus,
            query["text"],
            k=k
        )

    print(f"BM25 search: {perf_counter() - start:.2f} s")

    save_rankings("bm25_100", bm25_rankings)

    del retriever

    # Dense candidates
    faiss.omp_set_num_threads(6)

    embeddings = np.load(
        "data/processed/embeddings.npy",
        mmap_mode="r"
    )

    query_embeddings = np.load(
        "data/processed/query_embeddings.npy"
    ).astype(np.float32)

    faiss.normalize_L2(query_embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])

    start = perf_counter()

    for offset in range(0, len(embeddings), 20000):
        batch = np.array(
            embeddings[offset:offset + 20000],
            dtype=np.float32,
            copy=True
        )

        faiss.normalize_L2(batch)
        index.add(batch)

    print(f"Flat index build: {perf_counter() - start:.2f} s")

    dense_rankings = {}

    start = perf_counter()

    for i, query in enumerate(queries):
        scores, indices = index.search(
            query_embeddings[i:i + 1],
            k
        )

        dense_rankings[query["_id"]] = [
            {
                "id": corpus.iloc[idx]["_id"],
                "title": corpus.iloc[idx]["title"],
                "score": float(score)
            }
            for idx, score in zip(indices[0], scores[0])
        ]

    print(f"Dense search: {perf_counter() - start:.2f} s")

    save_rankings("dense_100", dense_rankings)

    del index

    # Hybrid candidates
    hybrid_rankings = {
        qid: rrf(
            [bm25_rankings[qid], dense_rankings[qid]],
            top_k=k
        )
        for qid in bm25_rankings
    }

    save_rankings("hybrid_100", hybrid_rankings)

    # Candidate overlap
    overlaps = []

    for qid in bm25_rankings:
        bm25_ids = {d["id"] for d in bm25_rankings[qid]}
        dense_ids = {d["id"] for d in dense_rankings[qid]}

        overlaps.append(
            len(bm25_ids & dense_ids) / k
        )

    print(f"Mean overlap@100: {np.mean(overlaps):.4f}")

    for query in queries[:3]:
        qid = query["_id"]

        print(f"\nQuery: {query['text']}")

        for rank, doc in enumerate(
            hybrid_rankings[qid][:5], 1
        ):
            print(f"{rank}. {doc['title']}")