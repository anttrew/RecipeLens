import json
import numpy as np
import pandas as pd
import torch

from time import perf_counter
from sentence_transformers import CrossEncoder
from utils import load_queries


def load_rankings(name):
    with open(f"results/{name}_rankings.json") as f:
        return json.load(f)


def save_rankings(name, rankings):
    with open(f"results/{name}_rankings.json", "w") as f:
        json.dump(rankings, f, indent=2)


def rerank(candidates, scores):
    ranking = [
        {
            "id": doc["id"],
            "title": doc["title"],
            "score": scores[doc["id"]]
        }
        for doc in candidates
    ]

    return sorted(
        ranking,
        key=lambda doc: (-doc["score"], doc["id"])
    )[:10]


if __name__ == "__main__":
    torch.set_num_threads(6)

    queries = load_queries()

    bm25 = load_rankings("bm25_100")
    dense = load_rankings("dense_100")
    hybrid = load_rankings("hybrid_100")

    # Collect unique candidate documents
    candidate_ids = {
        doc["id"]
        for rankings in [bm25, dense]
        for ranking in rankings.values()
        for doc in ranking
    }

    corpus = pd.read_parquet(
        "data/processed/corpus.parquet",
        columns=["_id", "text"]
    )

    documents = (
        corpus[corpus["_id"].isin(candidate_ids)]
        .set_index("_id")["text"]
        .to_dict()
    )

    del corpus

    print(f"Unique documents: {len(documents)}")

    model = CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        max_length=256,
        device="cpu"
    )

    methods = [
        "bm25_ce_100",
        "dense_ce_100",
        "hybrid_ce_20",
        "hybrid_ce_50",
        "hybrid_ce_100"
    ]

    results = {method: {} for method in methods}

    all_scores = {}
    timings = []

    # Warm-up
    model.predict(
        [("Chocolate chip cookies", "Chocolate cookie recipe")],
        show_progress_bar=False
    )

    total_start = perf_counter()

    for i, query in enumerate(queries, 1):
        qid = query["_id"]

        candidates = {
            doc["id"]: doc
            for doc in bm25[qid] + dense[qid]
        }

        ids = list(candidates)

        pairs = [
            (query["text"], documents[doc_id])
            for doc_id in ids
        ]

        start = perf_counter()

        predictions = model.predict(
            pairs,
            batch_size=16,
            show_progress_bar=False
        )

        elapsed = perf_counter() - start

        scores = {
            doc_id: float(score)
            for doc_id, score in zip(ids, predictions)
        }

        all_scores[qid] = scores

        timings.append({
            "query_id": qid,
            "pairs": len(pairs),
            "time_s": elapsed
        })

        results["bm25_ce_100"][qid] = rerank(
            bm25[qid], scores
        )

        results["dense_ce_100"][qid] = rerank(
            dense[qid], scores
        )

        for depth in [20, 50, 100]:
            results[f"hybrid_ce_{depth}"][qid] = rerank(
                hybrid[qid][:depth],
                scores
            )

        print(
            f"[{i}/{len(queries)}] "
            f"{qid}: {len(pairs)} pairs, "
            f"{elapsed:.2f} s",
            flush=True
        )

    for method, rankings in results.items():
        save_rankings(method, rankings)

    with open("results/cross_encoder_scores.json", "w") as f:
        json.dump(all_scores, f, indent=2)

    timings = pd.DataFrame(timings)

    timings.to_csv(
        "results/cross_encoder_timings.csv",
        index=False
    )

    print("\nCross-encoder results:")
    print(f"Total time: {perf_counter() - total_start:.2f} s")
    print(f"Total pairs: {timings['pairs'].sum()}")
    print(f"Mean query time: {timings['time_s'].mean():.4f} s")
    print(f"P95 query time: {np.percentile(timings['time_s'], 95):.4f} s")

    for query in queries[:3]:
        qid = query["_id"]

        print(f"\nQuery: {query['text']}")

        for rank, doc in enumerate(
            results["hybrid_ce_100"][qid][:5], 1
        ):
            print(f"{rank}. {doc['title']} ({doc['score']:.4f})")